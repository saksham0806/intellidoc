import importlib.util
import json
from pathlib import Path

import pytest

from app.config import ConfigError, Settings, load_config


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("intellidoc_launcher", ROOT / "run.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_config_defaults_and_overrides(tmp_path):
    path = tmp_path / "config.json"
    assert load_config(path) == Settings()
    path.write_text(json.dumps({
        "_comments": {"embeddings_device": "Choose cpu or cuda."},
        "embeddings_device": "cuda",
        "max_upload_bytes": 1024,
    }))
    settings = load_config(path)
    assert settings.embeddings_device == "cuda"
    assert settings.max_upload_bytes == 1024
    assert settings.reranker_device == "auto"


@pytest.mark.parametrize(
    "data",
    [[], {"extra": 1}, {"embeddings_device": "gpu"}, {"reranker_device": 1},
     {"chat_provider": "unknown"}, {"max_upload_bytes": True},
     {"max_upload_bytes": 0}, {"ollama_host": None}, {"ollama_model": ""}],
)
def test_invalid_config_is_rejected(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError):
        load_config(path)


def test_malformed_config_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"chat_provider": ')
    with pytest.raises(ConfigError, match="JSON"):
        load_config(path)


def test_unknown_config_key_is_identified(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"unknown_setting": "private value"}')
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert "'unknown_setting'" in str(error.value)
    assert "private value" not in str(error.value)


def test_launcher_selects_service_override(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    cpu, cwd, env = launcher.build_command("services", Settings())
    assert cpu == ["docker", "compose", "-f", "compose.yaml", "up", "-d"]
    assert cwd == tmp_path
    assert env == {}
    cuda, _, _ = launcher.build_command("services", Settings(embeddings_device="cuda"))
    assert cuda == ["docker", "compose", "-f", "compose.yaml", "-f", "compose.cuda.yaml", "up", "-d"]


def test_launcher_selects_backend_device_and_optional_env(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Linux")
    monkeypatch.setattr(launcher.platform, "machine", lambda: "x86_64")
    backend = tmp_path / "backend"
    backend.mkdir()
    cpu, cwd, env = launcher.build_command("backend", Settings(reranker_device="cpu"))
    assert cwd == backend
    assert env["UV_PROJECT_ENVIRONMENT"] == str(backend / ".venv")
    assert "--extra" not in cpu
    assert ".env" not in cpu
    (backend / ".env").touch()
    cuda, _, env = launcher.build_command("backend", Settings(reranker_device="cuda"))
    assert cuda[:7] == ["uv", "run", "--locked", "--no-group", "cpu", "--extra", "cuda"]
    assert cuda[cuda.index("--env-file") + 1] == "cache.env"
    assert cuda[cuda.index("cache.env") + 2] == ".env"
    assert env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "local_cache" / "backend-cuda")
    auto, _, _ = launcher.build_command("backend", Settings())
    assert "--extra" not in auto
    cuda_env = tmp_path / "local_cache" / "backend-cuda"
    cuda_env.mkdir(parents=True)
    (cuda_env / "pyvenv.cfg").touch()
    auto, _, _ = launcher.build_command("backend", Settings())
    assert "cuda" in auto


def test_launcher_rejects_cuda_backend_on_unsupported_host(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Darwin")
    with pytest.raises(ConfigError, match="Linux x86-64"):
        launcher.build_command("backend", Settings(reranker_device="cuda"))


def test_launcher_reports_missing_executable(monkeypatch, capsys):
    monkeypatch.setattr(launcher.sys, "argv", ["run.py", "services"])
    monkeypatch.setattr(launcher, "load_config", Settings)

    def unavailable(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(launcher.subprocess, "run", unavailable)
    assert launcher.main() == 127
    assert "docker" in capsys.readouterr().err


def test_launcher_handles_keyboard_interrupt(monkeypatch):
    monkeypatch.setattr(launcher.sys, "argv", ["run.py", "services"])
    monkeypatch.setattr(launcher, "load_config", Settings)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(launcher.subprocess, "run", interrupted)
    assert launcher.main() == 130
