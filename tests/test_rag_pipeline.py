import unittest
from unittest.mock import Mock

from rag.pipeline import RAGPipeline
from rag.schemas import GroundedAnswer
from rag.language import detect_language, AMBIGUOUS_NUMBER_REASON
from rag_evaluation import CASES, check_result


class RAGPipelineTests(unittest.TestCase):
    def setUp(self):
        self.embedding = Mock()
        self.embedding.embed_query.return_value = [1.0]
        self.store = Mock()
        self.llm = Mock()
        self.llm.context_window = 4096
        self.pipeline = RAGPipeline(self.embedding, self.store, self.llm)
        self.doc = {"id": 2, "title": "Vacation", "text": "Employees receive 25 paid vacation days."}

    def test_empty_retrieval_skips_llm(self):
        self.store.search.return_value = []
        result = self.pipeline.ask("Ramen?")
        self.assertIsNone(result.answer)
        self.llm.chat_structured.assert_not_called()

    def test_valid_citation(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer="25 paid vacation days.", source_ids=[2])
        result = self.pipeline.ask("How many days?")
        self.assertEqual(result.sources, [self.doc])
        self.assertEqual(result.context_documents, [self.doc])
        self.assertLessEqual(result.prompt_bytes, result.prompt_budget)

    def test_oversized_chunk_is_not_sent(self):
        large = {"id": 3, "title": "Large", "text": "x" * 20_000}
        self.store.search.return_value = [large, self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer="25 days.", source_ids=[2])
        result = self.pipeline.ask("How many days?")
        self.assertEqual(result.context_documents, [self.doc])
        self.assertEqual(len(result.retrieved_documents), 2)
        self.assertNotIn("x" * 100, self.llm.chat_structured.call_args.kwargs["messages"][1]["content"])

    def test_no_chunk_fits_skips_llm(self):
        self.store.search.return_value = [{"id": 3, "title": "Large", "text": "x" * 20_000}]
        result = self.pipeline.ask("How many days?")
        self.assertIsNone(result.answer)
        self.assertIn("budget", result.rejection_reason)
        self.llm.chat_structured.assert_not_called()

    def test_cannot_cite_omitted_document(self):
        self.store.search.return_value = [self.doc, {"id": 3, "title": "Large", "text": "x" * 20_000}]
        self.llm.chat_structured.return_value = GroundedAnswer(answer="25 days.", source_ids=[3])
        with self.assertRaisesRegex(RuntimeError, "Invalid source ID"):
            self.pipeline.ask("How many days?")

    def test_abstention_with_context(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer=None, source_ids=[])
        result = self.pipeline.ask("Salary?")
        self.assertIsNone(result.answer)
        self.assertEqual(result.context_documents, [self.doc])

    def test_invalid_abstention_sources(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer=None, source_ids=[2])
        with self.assertRaises(RuntimeError):
            self.pipeline.ask("Salary?")

    def test_numeric_query_requests_clarification(self):
        result = self.pipeline.ask("25")
        self.assertIsNone(result.answer)
        self.assertEqual(result.rejection_reason, AMBIGUOUS_NUMBER_REASON)
        self.embedding.embed_query.assert_not_called()
        self.store.search.assert_not_called()
        self.llm.chat_structured.assert_not_called()
        case = next(c for c in CASES if c.name == "ambiguous")
        self.assertTrue(check_result(case, result)["passed"])

    def test_numeric_question_is_not_rejected(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer="25 paid vacation days.", source_ids=[2])
        self.assertIsNotNone(self.pipeline.ask("What does 25 refer to?").answer)

    def test_language_detection(self):
        self.assertEqual(detect_language("Can I do my job from home?"), "en")
        self.assertEqual(detect_language("Wie viele Ferientage stehen mir zu?"), "de")
        self.assertIsNone(detect_language("25"))

    def test_prompt_language_follows_question(self):
        german_doc = {"id": 6, "title": "Datenschutz", "text": "Daten müssen geschützt werden."}
        messages = self.pipeline.build_messages("How do we protect confidential information?", [german_doc])
        self.assertIn("natural English only", messages[0]["content"])
        messages = self.pipeline.build_messages("Wie viele Ferientage stehen mir zu?", [self.doc])
        self.assertIn("ausschliesslich in natürlichem Deutsch", messages[0]["content"])

    def test_language_retry(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.side_effect = [
            GroundedAnswer(answer="Sie haben 25 bezahlte Ferientage pro Jahr.", source_ids=[2]),
            GroundedAnswer(answer="You receive 25 paid vacation days per year.", source_ids=[2])
        ]
        result = self.pipeline.ask("How many paid vacation days do I get?")
        self.assertEqual(result.language_retries, 1)
        self.assertEqual(result.answer_language, "en")
        self.assertEqual(result.sources, [self.doc])
        self.assertEqual(self.embedding.embed_query.call_count, 1)
        self.assertEqual(self.llm.chat_structured.call_count, 2)
        self.assertLessEqual(result.prompt_bytes, result.prompt_budget)

    def test_persistent_language_mismatch_fails(self):
        self.store.search.return_value = [self.doc]
        self.llm.chat_structured.return_value = GroundedAnswer(answer="Sie haben 25 bezahlte Ferientage pro Jahr.", source_ids=[2])
        with self.assertRaisesRegex(RuntimeError, "language still mismatches"):
            self.pipeline.ask("How many days do I get?")
        self.assertEqual(self.llm.chat_structured.call_count, 2)

    def test_language_override(self):
        pipeline = RAGPipeline(self.embedding, self.store, self.llm, answer_language="de")
        self.assertEqual(pipeline.resolve_language("How many days?"), "de")


if __name__ == "__main__":
    unittest.main()
