import pytest

from app import config


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    config.get_config.cache_clear()
    yield
    config.get_config.cache_clear()
