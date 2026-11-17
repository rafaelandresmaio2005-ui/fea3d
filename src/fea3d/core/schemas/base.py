"""Common base and field types shared by every FEA3D schema."""

from collections.abc import Iterable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_]*$")]
FaceIds = Annotated[tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=1)]


class Schema(BaseModel):
    """Immutable, strict base: unknown keys (usually typos in a file) are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def require_unique(names: Iterable[str], what: str) -> None:
    """Raise ``ValueError`` if ``names`` has duplicates."""
    seen: set[str] = set()
    duplicates = sorted({n for n in names if n in seen or seen.add(n)})
    if duplicates:
        raise ValueError(f"duplicate {what} names: {', '.join(duplicates)}")
