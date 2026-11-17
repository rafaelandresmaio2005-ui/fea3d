"""Read and write schemas as YAML.

Files may use any unit of the right kind ("3.5 GPa", "20 %", "220 °C"), but every
dimensional value must carry one: a bare number is refused when reading. Files are
written in internal units, with the shortest text that reads back to the same float,
so ``load -> save -> load`` gives an equal object and an identical file.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel

from fea3d.core.units import REQUIRE_UNITS


class _Dumper(yaml.SafeDumper):
    """Block style, except short lists of plain values ("[0 N, 0 N, -200 N]")."""


def _represent_list(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    flow = all(not isinstance(item, dict | list) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _represent_list)


def to_yaml(model: BaseModel) -> str:
    data = model.model_dump(mode="json")
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=1000)


def from_yaml[M: BaseModel](cls: type[M], text: str) -> M:
    """Parse YAML text into ``cls``. Raises ``yaml.YAMLError`` or ``pydantic.ValidationError``."""
    return cls.model_validate(yaml.safe_load(text), context={REQUIRE_UNITS: True})


def save_yaml(model: BaseModel, path: str | Path) -> None:
    Path(path).write_text(to_yaml(model), encoding="utf-8")


def load_yaml[M: BaseModel](cls: type[M], path: str | Path) -> M:
    return from_yaml(cls, Path(path).read_text(encoding="utf-8"))
