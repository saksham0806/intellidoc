import argparse
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import ConfigError, Settings, load_config


def build_command(target: str, settings: Settings) -> tuple[list[str], Path, dict[str, str]]:
    if target == "services":
        command = ["docker", "compose", "-f", "compose.yaml"]
        if settings.embeddings_device == "cuda":
            command.extend(["-f", "compose.cuda.yaml"])
        return command + ["up", "-d"], ROOT, {}

    backend = ROOT / "backend"
    cuda_env = ROOT / "local_cache" / "backend-cuda"
    supported = platform.system() == "Linux" and platform.machine() == "x86_64"
    if settings.reranker_device == "cuda" and not supported:
        raise ConfigError("The CUDA reranker requires Linux x86-64.")
    use_cuda = settings.reranker_device == "cuda" or (
        settings.reranker_device == "auto" and supported and (cuda_env / "pyvenv.cfg").is_file()
    )
    command = ["uv", "run", "--locked"]
    if use_cuda:
        command.extend(["--no-group", "cpu", "--extra", "cuda"])
    command.extend(["--env-file", "cache.env"])
    if (backend / ".env").is_file():
        command.extend(["--env-file", ".env"])
    command.extend(["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"])
    environment = {"UV_PROJECT_ENVIRONMENT": str(cuda_env if use_cuda else backend / ".venv")}
    return command, backend, environment


def main() -> int:
    parser = argparse.ArgumentParser(description="Start IntelliDoc using config.json.")
    parser.add_argument("target", choices=("services", "backend"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        command, cwd, overrides = build_command(args.target, load_config())
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        for name, value in overrides.items():
            print(f"{name}={value}")
        print(f"Working directory: {cwd}")
        print(shlex.join(command))
        return 0
    try:
        return subprocess.run(command, cwd=cwd, env={**os.environ, **overrides}).returncode
    except FileNotFoundError:
        print(f"Could not find {command[0]}. Install it and try again.", file=sys.stderr)
        return 127
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
