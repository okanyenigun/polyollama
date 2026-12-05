import tomllib
from pathlib import Path

import polyollama


def test_public_api():
    assert sorted(polyollama.__all__) == ["MPSContext", "OllamaPool", "OllamaServer"]
    assert all(hasattr(polyollama, name) for name in polyollama.__all__)


def test_version_matches_pyproject():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text())["project"]

    assert polyollama.__version__ == project["version"]
