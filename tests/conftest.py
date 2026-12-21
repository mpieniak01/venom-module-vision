import pytest


@pytest.fixture(autouse=True)
def isolate_robot_references(tmp_path, monkeypatch):
    """Keep local camera references out of test results."""
    monkeypatch.setenv("VISION_ROBOT_DIR", str(tmp_path / "robots"))
