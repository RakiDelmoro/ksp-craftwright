"""What the page asks for once and the program remembers.

Two files in one folder, beside the program:

* ``settings.json`` holds what is not secret: the model, the KSP folder and the save.
* ``ppq-key.txt`` holds the PPQ API key and nothing else. The program reads it; the page can
  replace it but never sees it; and it is never written to ``settings.json``, a log or an error.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .llm import Client, LlmError, Provider

__all__ = [
    "DEFAULT_MODEL",
    "KEY_FILE",
    "PPQ_BASE_URL",
    "SETTINGS_FILE",
    "Settings",
    "SettingsError",
    "Store",
    "default_home",
]

PPQ_BASE_URL = "https://api.ppq.ai/v1"
SETTINGS_FILE = "settings.json"
KEY_FILE = "ppq-key.txt"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
_FIELDS = ("model", "ksp", "save", "krpc")
_FLAGS = ("pause",)  # booleans in the same file


class SettingsError(ValueError):
    """A settings file could not be read or written."""


@dataclass(frozen=True, slots=True)
class Settings:
    """What ``settings.json`` holds."""

    model: str = DEFAULT_MODEL
    ksp: str = ""  # the KSP folder; empty until the page is told
    save: str = "default"
    krpc: str = ""  # the kRPC server (address or address:port); empty is kRPC's own default
    pause: bool = False  # whether the game pauses while the LLM thinks; False is real time


def default_home() -> Path:
    """The folder the two files live in: beside the executable, or the current folder from source."""
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()


def _write(path: Path, text: str, *, private: bool = False) -> None:
    """Replace ``path`` with ``text`` in one step, so a crash never leaves half a file behind."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if private:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        else:
            handle = open(tmp, "w", encoding="utf-8", newline="\n")
        with handle:
            handle.write(text)
        if private:
            os.chmod(tmp, 0o600)  # no effect on Windows, where the folder's permissions rule
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise SettingsError(f"{path} could not be written: {exc}") from exc


class Store:
    """The two files in one folder."""

    def __init__(self, home: Path) -> None:
        self.home = home

    @property
    def settings_path(self) -> Path:
        return self.home / SETTINGS_FILE

    @property
    def key_path(self) -> Path:
        return self.home / KEY_FILE

    def load(self) -> Settings:
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Settings()
        except (OSError, ValueError) as exc:
            raise SettingsError(f"{self.settings_path} could not be read ({exc}); fix it or delete it") from exc
        if (not isinstance(data, dict) or any(not isinstance(data.get(name, ""), str) for name in _FIELDS)
                or any(not isinstance(data.get(name, False), bool) for name in _FLAGS)):
            raise SettingsError(
                f"{self.settings_path} must hold a JSON object with text for {', '.join(_FIELDS)}"
                f"{' and true/false for ' + ', '.join(_FLAGS) if _FLAGS else ''}"
            )
        return Settings(**{name: data[name] for name in (*_FIELDS, *_FLAGS) if name in data})

    def save(self, settings: Settings) -> None:
        _write(self.settings_path, json.dumps(
            {name: getattr(settings, name) for name in (*_FIELDS, *_FLAGS)}, indent=2) + "\n")

    def api_key(self) -> str:
        try:
            return self.key_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""
        except (OSError, ValueError) as exc:
            raise SettingsError(f"{self.key_path} could not be read ({exc})") from exc

    def set_api_key(self, key: str) -> None:
        _write(self.key_path, key.strip() + "\n", private=True)

    def client(self, *, opener: Callable[..., Any] = urllib.request.urlopen) -> Client:
        """An LLM client for the saved model, or an :class:`LlmError` when no key is saved."""
        key = self.api_key()
        if not key:
            raise LlmError(
                f"no API key: paste your PPQ API key into {self.key_path} "
                "(the LLM section of the page does this)"
            )
        return Client(Provider(PPQ_BASE_URL, self.load().model, key), opener=opener)
