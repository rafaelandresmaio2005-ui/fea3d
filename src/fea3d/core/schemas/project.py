"""Project: everything needed to repeat an analysis, saved as one YAML file."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from fea3d.core.schemas.analysis import AnalysisSettings
from fea3d.core.schemas.base import Name, Schema, require_unique
from fea3d.core.schemas.loads import LoadCase
from fea3d.core.schemas.material import Material
from fea3d.core.schemas.printing import Orientation, PrintSettings
from fea3d.core.schemas.results import Results

SCHEMA_VERSION = 1


class Project(Schema):
    schema_version: Literal[1] = SCHEMA_VERSION
    name: Name
    model_file: str | None = Field(
        default=None, description="3MF or .gcode.3mf file, relative to the project file"
    )
    material: Material
    print_settings: PrintSettings
    orientation: Orientation = Orientation()
    load_cases: Annotated[tuple[LoadCase, ...], Field(min_length=1)]
    analysis: AnalysisSettings
    results: Results | None = None

    @model_validator(mode="after")
    def _check_load_cases(self) -> Self:
        names = [case.name for case in self.load_cases]
        require_unique(names, "load case")
        if self.results is not None:
            unknown = sorted({r.load_case for r in self.results.load_cases} - set(names))
            if unknown:
                raise ValueError(f"results for unknown load cases: {', '.join(unknown)}")
        return self
