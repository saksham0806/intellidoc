import json
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    embeddings_device: str = "cpu"
    reranker_device: str = "auto"
    chat_provider: str = "auto"
    ollama_host: str = ""
    ollama_model: str = "lc32-3.5-9b:latest"
    openai_model: str = ""
    max_upload_bytes: int = 64 * 1024 * 1024


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.json"


def load_config(path: Path = CONFIG_PATH) -> Settings:
    try:
        with path.open(encoding="utf-8") as config_file:
            values = json.load(config_file)
    except FileNotFoundError:
        return Settings()
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError("Cannot read config.json as valid JSON.") from exc

    if not isinstance(values, dict):
        raise ConfigError("config.json must contain a JSON object.")
    values.pop("_comments", None)
    allowed = {field.name for field in fields(Settings)}
    unknown = values.keys() - allowed
    if unknown:
        names = ", ".join(repr(name) for name in sorted(unknown))
        raise ConfigError(f"config.json contains unknown settings: {names}.")
    choices = {
        "embeddings_device": {"cpu", "cuda"},
        "reranker_device": {"auto", "cpu", "cuda"},
        "chat_provider": {"auto", "ollama", "openai"},
    }
    for name, choices_for_setting in choices.items():
        if name in values and (
            not isinstance(values[name], str) or values[name] not in choices_for_setting
        ):
            raise ConfigError(f"{name} must be one of {', '.join(sorted(choices_for_setting))}.")
    for name in ("ollama_host", "ollama_model", "openai_model"):
        if name in values and not isinstance(values[name], str):
            raise ConfigError(f"{name} must be a string.")
    if "ollama_model" in values and not values["ollama_model"].strip():
        raise ConfigError("ollama_model must not be empty.")
    if "max_upload_bytes" in values and (
        type(values["max_upload_bytes"]) is not int or values["max_upload_bytes"] <= 0
    ):
        raise ConfigError("max_upload_bytes must be a positive integer.")
    return Settings(**values)


@lru_cache(maxsize=1)
def get_config() -> Settings:
    return load_config(CONFIG_PATH)
