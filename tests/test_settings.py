"""The settings folder: ``settings.json``, the key file, and the client they build."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from craftwright import settings
from craftwright.llm import LlmError, Provider


def test_a_fresh_folder_has_the_defaults_and_no_key(tmp_path: Path) -> None:
    store = settings.Store(tmp_path / "home")

    assert store.load() == settings.Settings(model=settings.DEFAULT_MODEL, ksp="", save="default")
    assert store.api_key() == ""
    with pytest.raises(LlmError) as caught:
        store.client()
    assert "no API key" in str(caught.value)
    assert str(store.key_path) in str(caught.value)
    assert not store.home.exists()  # reading settings creates nothing


def test_settings_round_trip_and_the_key_stays_out_of_them(tmp_path: Path) -> None:
    store = settings.Store(tmp_path / "home")
    store.save(settings.Settings(model="deepseek/deepseek-v4.1-flash", ksp="C:\\KSP", save="career",
                                  krpc="host.docker.internal:50000", pause=True))
    store.set_api_key("  sk-secret\n")

    assert store.load() == settings.Settings(model="deepseek/deepseek-v4.1-flash", ksp="C:\\KSP", save="career",
                                             krpc="host.docker.internal:50000", pause=True)
    assert store.api_key() == "sk-secret"
    assert json.loads(store.settings_path.read_text(encoding="utf-8")) == {
        "model": "deepseek/deepseek-v4.1-flash", "ksp": "C:\\KSP", "save": "career",
        "krpc": "host.docker.internal:50000", "pause": True,
    }
    assert "sk-secret" not in store.settings_path.read_text(encoding="utf-8")
    assert sorted(p.name for p in store.home.iterdir()) == ["ppq-key.txt", "settings.json"]  # no leftover .tmp
    if os.name != "nt":
        assert store.key_path.stat().st_mode & 0o077 == 0  # nobody else on this machine can read the key


def test_the_client_carries_the_saved_model_and_key(tmp_path: Path) -> None:
    store = settings.Store(tmp_path)
    store.save(settings.Settings(model="deepseek/deepseek-v4.1-flash"))
    store.set_api_key("sk-secret")

    assert store.client().provider == Provider(
        base_url=settings.PPQ_BASE_URL, model="deepseek/deepseek-v4.1-flash", api_key="sk-secret"
    )


def test_a_settings_file_that_is_not_settings_is_reported(tmp_path: Path) -> None:
    store = settings.Store(tmp_path)
    store.settings_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(settings.SettingsError, match="could not be read"):
        store.load()

    store.settings_path.write_text('["model"]', encoding="utf-8")
    with pytest.raises(settings.SettingsError, match="must hold a JSON object"):
        store.load()

    store.settings_path.write_text('{"model": 5}', encoding="utf-8")
    with pytest.raises(settings.SettingsError, match="must hold a JSON object"):
        store.load()
