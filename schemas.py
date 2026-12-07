
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Task(BaseModel):

    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        min_length=1,
        description="A short title describing the task."
    )

    description: str = Field(
        min_length=1,
        description="A detailed description of the task."
    )

    assignee: str | None = Field(
        description="Responsible person, or null if unspecified."
    )

    priority: Literal["low", "medium", "high"]

    due_date: date | None = Field(
        description="Due date in YYYY-MM-DD format, or null."
    )

    category: Literal[
        "development",
        "security",
        "documentation",
        "management",
        "other"
    ]
