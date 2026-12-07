import unittest
from unittest.mock import Mock

from rag.pipeline import RAGPipeline
from rag.schemas import GroundedAnswer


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


if __name__ == "__main__":
    unittest.main()
