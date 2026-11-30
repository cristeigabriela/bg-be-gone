"""settings.json is shared, so a write must keep the keys it wasn't given."""

import json
import shutil
import threading
import time

import pytest

import settings
from engines.selection import Engine, Source, resolve
from workerpipe import TESTDATA

FIXTURES = TESTDATA / "settings"


def test_an_update_keeps_the_engine_choice_the_worker_reads(tmp_path):
    """The engine choice lives in the same file; remembering a folder must not drop it."""
    path = tmp_path / "settings.json"
    shutil.copyfile(FIXTURES / "with-engine.json", path)
    settings.update(str(path), open_folder="/photos", subject="isnet-anime")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["subject"] == "isnet-anime", "a named key is replaced"
    assert saved["open_folder"] == "/photos", "a new key is added"
    choice = resolve(settings_path=str(path), environ={}, profile_path=str(tmp_path / "none"))
    assert (choice.engine, choice.source) == (Engine.TORCH, Source.SETTING), (
        "engine selection still finds the engine key the update didn't name"
    )


def test_an_unreadable_file_is_left_alone(tmp_path):
    """It may hold keys this code doesn't know, so it must not be replaced by {}."""
    path = tmp_path / "settings.json"
    shutil.copyfile(FIXTURES / "broken.json", path)
    with pytest.raises(settings.UnreadableSettingsError):
        settings.update(str(path), open_folder="/photos")
    assert path.read_bytes() == (FIXTURES / "broken.json").read_bytes(), "the file is untouched"


def test_no_file_yet_reads_as_no_settings(tmp_path):
    assert settings.load(str(tmp_path / "settings.json")) == {}, "a first launch has no settings"


def test_concurrent_updates_keep_every_key(tmp_path):
    """Writers shared one .tmp file and didn't serialize read-modify-replace."""
    path = str(tmp_path / "settings.json")
    errors = []

    def writer(key):
        for i in range(40):
            try:
                settings.update(path, **{key: i})
            except settings.SettingsError as e:
                errors.append(e)

    threads = [threading.Thread(target=writer, args=(k,)) for k in ("width", "height")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [], "no write fails"
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved == {"width": 39, "height": 39}, "neither writer undoes the other's key"


@pytest.fixture
def writes(monkeypatch):
    """Every settings.update the Writer makes: the thread it ran on and its values."""
    made = []
    real = settings.update

    def spy(path=None, **values):
        made.append((threading.current_thread(), values))
        real(path, **values)

    monkeypatch.setattr(settings, "update", spy)
    return made


def test_quick_changes_are_written_once_and_off_the_calling_thread(tmp_path, writes):
    """A drag remembered dozens of values, each a file write on the GTK thread."""
    path = tmp_path / "settings.json"
    writer = settings.Writer(str(path), delay_s=1.0)
    for i in range(50):
        writer.set(segment_tips=i, open_folder="/photos")
    deadline = time.monotonic() + 10
    while not path.exists():
        assert time.monotonic() < deadline, "the settled changes were never written"
        time.sleep(0.01)
    writer.close()
    assert len(writes) == 1, "fifty changes inside the delay make one write"
    thread, values = writes[0]
    assert thread is not threading.current_thread(), "the write runs on the writer's thread"
    assert values == {"segment_tips": 49, "open_folder": "/photos"}, "the newest value wins"
    assert json.loads(path.read_text(encoding="utf-8")) == values


def test_close_writes_the_changes_still_waiting(tmp_path):
    """Quitting right after a change must not lose it to the delay."""
    path = tmp_path / "settings.json"
    shutil.copyfile(FIXTURES / "with-engine.json", path)
    writer = settings.Writer(str(path), delay_s=60.0)
    writer.set(window_width=900)
    writer.close()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["window_width"] == 900, "close writes what waited, without the 60 s delay"
    assert "engine" in saved, "the keys the change didn't name stay"
    with pytest.raises(settings.ClosedWriterError):
        writer.set(window_width=901)


def test_a_failed_write_reaches_on_error_and_leaves_the_file_alone(tmp_path):
    """The window shows a failed save; off its thread, the writer must hand it over."""
    path = tmp_path / "settings.json"
    shutil.copyfile(FIXTURES / "broken.json", path)
    errors = []
    writer = settings.Writer(str(path), delay_s=0.0, on_error=errors.append)
    writer.set(open_folder="/photos")
    writer.flush()
    writer.close()
    assert len(errors) == 1 and isinstance(errors[0], settings.UnreadableSettingsError), (
        "the unreadable file's error is handed to on_error"
    )
    assert path.read_bytes() == (FIXTURES / "broken.json").read_bytes(), "the file is untouched"
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"], "no temp file is left"
