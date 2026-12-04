"""Result's renders: a revision per change, each in its own file, and only the newest shown."""
from __future__ import annotations

from pathlib import Path

import pytest

from segment_controller import (
    Output,
    Purpose,
    Rendered,
    Renders,
    SegmentSession,
    SetEye,
)
from segment_document import Eye
from segment_history import FindAll, Scan
from segment_recipe import AssetStore
from segscene import PERSON, SHIRT, person_scene, piece

DONE = {"type": "seg_rendered"}


@pytest.fixture
def renders(tmp_path):
    return Renders(tmp_path, "photo.png", AssetStore(tmp_path))


def written(change):
    """The worker's part: the attempt's own file, created."""
    path = Path(change.send.ticket.output)
    path.write_bytes(b"render %d" % change.send.ticket.revision)
    return change.send.ticket


def test_a_superseded_attempts_late_reply_is_stale_and_its_file_goes(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    first = renders.result(document)
    document.set_eye(SHIRT, Eye.ON)
    second = renders.result(document)
    assert second.cancel == first.send.ticket, "the newer change cancels the attempt in flight"
    old, new = written(first), written(second)
    assert old.output != new.output, "each attempt has a file of its own"
    assert renders.finish(new, DONE) is Rendered.SHOWN
    assert renders.finish(old, DONE) is Rendered.STALE, "it lost its race with the cancel"
    assert not Path(old.output).exists() and Path(new.output).exists(), (
        "the stale file goes; the shown one stays")


def test_a_newer_render_replaces_the_shown_file(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    first = written(renders.result(document))
    renders.finish(first, DONE)
    document.set_eye(PERSON, Eye.OFF)
    second = written(renders.result(document))
    assert renders.current(first) is False, "a texture loaded from it must not be shown"
    assert renders.finish(second, DONE) is Rendered.SHOWN
    assert not Path(first.output).exists() and renders.shown(Purpose.RESULT) == second


def test_toggling_an_eye_back_keeps_what_shows_and_cancels_the_attempt_in_flight(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    shown = written(renders.result(document))
    renders.finish(shown, DONE)
    document.set_eye(SHIRT, Eye.ON)
    toggled = renders.result(document)
    document.set_eye(SHIRT, Eye.OFF)
    back = renders.result(document)
    assert back.send is None and back.cancel == toggled.send.ticket, (
        "the shown render is this Result again: nothing to render")
    assert renders.current(shown)


def test_a_rename_asks_for_no_render_but_a_new_background_does(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    renders.finish(written(renders.result(document)), DONE)
    document.rename(SHIRT, "Top")
    assert renders.result(document).send is None, "a rename changes nothing Result shows"
    assert renders.result(document, Output("#ffffff")).send is not None, (
        "a new background is a new render")


def test_a_failed_render_is_asked_for_again(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    failed = written(renders.result(document))
    assert renders.finish(failed, {"type": "error", "message": "disk full"}) is Rendered.FAILED
    assert not Path(failed.output).exists()
    retry = renders.result(document)
    assert retry.send is not None and retry.send.ticket.revision > failed.revision


def test_a_withdrawn_attempt_keeps_its_file_and_the_same_ask_sends_again(renders):
    """Compare's render, taken back while the worker may still write it: deleting its
    file then failed on Windows (WinError 32), and the refine that took it back never went."""
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    taken = written(renders.result(document))
    renders.withdraw(taken)
    assert Path(taken.output).exists(), "the worker may still be writing it: its reply deletes it"
    again = renders.result(document)
    assert again.send is not None and again.send.ticket.output != taken.output, (
        "unsent as far as the lane knows: the same ask sends a new attempt")


def test_an_eye_toggle_during_a_held_scan_redraws_and_the_scans_suggestions_dont(renders):
    """Find all holds SAM; a keep made meanwhile must still reach Result."""
    session = SegmentSession(person_scene())
    renders.finish(written(renders.result(session.pointer.doc)), DONE)
    scan = session.scan("find all")
    assert isinstance(scan.intent, FindAll)
    session.dispatch(SetEye(PERSON, Eye.ON))
    toggled = renders.result(session.pointer.doc)
    assert toggled.send is not None, "the keep is a new Result while the scan runs"
    renders.finish(written(toggled), DONE)
    suggestion = piece(session.history.allocate_id(), 25, 3)
    session.history.finish(session.history.ticket(scan), Scan((suggestion,)))
    session.publish()
    assert suggestion.id in session.pointer.doc.rows
    assert renders.result(session.pointer.doc).send is None, (
        "the scan's untouched suggestions are not in Result")


def test_closing_the_image_deletes_its_renders_and_names_those_in_flight(renders):
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    shown = written(renders.result(document))
    renders.finish(shown, DONE)
    document.set_eye(SHIRT, Eye.ON)
    pending = renders.result(document).send.ticket
    assert renders.close() == (pending,), "the window cancels these"
    assert not Path(shown.output).exists()
    Path(pending.output).write_bytes(b"late")
    assert renders.finish(pending, DONE) is Rendered.STALE
    assert not Path(pending.output).exists()
