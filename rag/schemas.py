
from pydantic import BaseModel, ConfigDict, Field


class GroundedAnswer(BaseModel):

    model_config = ConfigDict(extra="forbid")

    answer: str | None = Field(
        description=(
            "Answer based exclusively on the provided "
            "documents, or null if the question cannot "
            "be answered from the documents."
        )
    )

    source_ids: list[int] = Field(
        description=(
            "IDs of the documents that directly support "
            "the answer. Empty if the question cannot "
            "be answered."
        )
    )
