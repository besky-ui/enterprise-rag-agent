
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown"
}


@dataclass
class DocumentPage:

    text: str
    page_number: int | None


@dataclass
class LoadedDocument:

    source: str
    title: str
    file_type: str
    content_hash: str
    pages: list[DocumentPage]


def discover_documents(
    directory: Path
) -> list[Path]:

    directory = directory.resolve()

    if not directory.is_dir():
        raise ValueError(
            f"Directory does not exist: {directory}"
        )

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(directory)
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def calculate_hash(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


def load_document(
    path: Path,
    root_directory: Path,
    raw_data: bytes | None = None
) -> LoadedDocument:

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    if raw_data is None:
        raw_data = path.read_bytes()

    content_hash = calculate_hash(raw_data)

    pages = []

    if extension == ".pdf":

        reader = PdfReader(BytesIO(raw_data))

        if reader.is_encrypted:
            raise ValueError(
                f"Encrypted PDF is not supported: {path.name}"
            )

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = (page.extract_text() or "").strip()

            if not text:

                print(
                    f"Warning: No extractable text on "
                    f"page {page_number} of {path.name}"
                )

                continue

            pages.append(
                DocumentPage(
                    text=text,
                    page_number=page_number
                )
            )

    else:

        text = raw_data.decode("utf-8-sig").strip()

        if text:
            pages.append(
                DocumentPage(
                    text=text,
                    page_number=None
                )
            )

    if not pages:
        raise ValueError(
            f"No extractable text found in {path.name}"
        )

    return LoadedDocument(
        source=path.relative_to(
            root_directory
        ).as_posix(),

        title=path.stem.replace("_", " "),
        file_type=extension.lstrip("."),
        content_hash=content_hash,
        pages=pages
    )
