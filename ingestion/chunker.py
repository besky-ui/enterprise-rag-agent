
from dataclasses import dataclass

from ingestion.document_loader import LoadedDocument


@dataclass
class DocumentChunk:

    text: str
    chunk_index: int
    page_number: int | None
    word_count: int
    start_word: int
    end_word: int


class DocumentChunker:

    def __init__(
        self,
        chunk_size: int = 160,
        overlap: int = 32
    ):

        if chunk_size < 1:
            raise ValueError(
                "chunk_size must be at least 1."
            )

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.step_size = chunk_size - overlap

    def chunk_document(
        self,
        document: LoadedDocument
    ) -> list[DocumentChunk]:

        chunks = []
        chunk_index = 0

        for page in document.pages:

            words = page.text.split()

            if not words:
                continue

            start = 0

            while start < len(words):

                end = min(
                    start + self.chunk_size,
                    len(words)
                )

                chunk_words = words[start:end]

                chunks.append(
                    DocumentChunk(
                        text=" ".join(chunk_words),
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        word_count=len(chunk_words),
                        start_word=start,
                        end_word=end
                    )
                )

                chunk_index += 1

                if end == len(words):
                    break

                start += self.step_size

        return chunks
