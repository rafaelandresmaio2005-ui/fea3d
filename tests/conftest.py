"""Shared fixtures."""

from pathlib import Path

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def example_project_path() -> Path:
    return EXAMPLES / "bracket_project.yaml"


@pytest.fixture
def example_project_data(example_project_path) -> dict:
    """The example project as plain YAML data, for tests that break it on purpose."""
    return yaml.safe_load(example_project_path.read_text(encoding="utf-8"))
