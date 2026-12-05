"""Keys drawn as keycaps (keycaps.py): the caps a hint gets, what screen readers hear,
and a line that stays as tall as it was.

These need GTK 4, libadwaita and a display; without them they skip.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import keycaps  # noqa: E402
import segment_page  # noqa: E402
import style  # noqa: E402
from keycaps import KEYCAP, KeyLabel  # noqa: E402

WAIT_S = 10.0


@pytest.fixture(scope="module", autouse=True)
def _window_css() -> None:
    """The window's CSS and the Segment page's, as the app loads them: the footer's and
    the badge's font sizes are theirs."""
    display = Gdk.Display.get_default()
    assert display is not None, "the module skips without a display"
    provider = Gtk.CssProvider()
    provider.load_from_string(style.CSS + segment_page.CSS)
    Gtk.StyleContext.add_provider_for_display(
        display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )


def caps(label: KeyLabel) -> list[str]:
    """The keys a label shows on caps, in order."""
    out = []
    child = label.get_first_child()
    while child is not None:
        if isinstance(child, Gtk.Label) and child.has_css_class(KEYCAP):
            out.append(child.get_label())
        child = child.get_next_sibling()
    return out


def spin_until(ready: Callable[[], object], what: str) -> None:
    context = GLib.MainContext.default()
    deadline = time.monotonic() + WAIT_S
    while not ready():
        assert time.monotonic() < deadline, f"{what}: not within {WAIT_S:.0f} s"
        if not context.iteration(False):
            time.sleep(0.01)


def test_a_hint_shows_each_key_on_a_cap_of_its_own() -> None:
    label = KeyLabel("Click adds ＋ · {Ctrl+Z} steps back · {Enter} keeps it")
    assert caps(label) == ["Ctrl", "Z", "Enter"], "a combination is a cap a key"
    assert label.get_text() == "Click adds ＋ · Ctrl+Z steps back · Enter keeps it"


def test_a_new_hint_keeps_only_its_own_caps() -> None:
    label = KeyLabel("{Ctrl+Z} steps back")
    label.set_hint("{Esc} cancels Split")
    assert caps(label) == ["Esc"], "the last hint's caps go with it"
    label.set_hint("Click an object to keep it")
    assert caps(label) == [], "a hint with no keys has no caps"


def test_screen_readers_hear_the_plain_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    heard: list[dict] = []
    monkeypatch.setattr(
        KeyLabel,
        "update_property",
        lambda _self, props, values: heard.append(dict(zip(props, values, strict=True))),
    )
    KeyLabel("{Esc} cancels Split")
    assert heard[-1] == {Gtk.AccessibleProperty.LABEL: "Esc cancels Split"}, (
        "a screen reader reads the key by its name, without braces"
    )


def test_a_tooltip_with_keys_keeps_the_plain_sentence_as_its_text() -> None:
    button = Gtk.Button()
    keycaps.set_tooltip(button, "Leave Split · {Esc}")
    assert button.get_tooltip_text() == "Leave Split · Esc", (
        "screen readers, uidrive and tests read a tooltip's text: the plain sentence"
    )


def test_a_help_row_with_keys_tells_screen_readers_its_plain_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heard: list[dict] = []
    monkeypatch.setattr(
        Adw.PreferencesRow,
        "update_property",
        lambda _self, props, values: heard.append(dict(zip(props, values, strict=True))),
    )
    row = keycaps.action_row("{Ctrl+S}", "Save the result.", Gtk.Label(label="⌘"))
    assert heard[-1] == {
        Gtk.AccessibleProperty.LABEL: "Ctrl+S",
        Gtk.AccessibleProperty.DESCRIPTION: "Save the result.",
    }, "its title and subtitle, read as words"
    assert row.get_title() == "Ctrl+S", "Help's search finds it by the key's name"


def _line(parent_classes: list[str], classes: list[str], widget: Gtk.Widget) -> Gtk.Widget:
    """``widget`` with ``classes``, in a box with ``parent_classes``, so its CSS is the
    app's. The line itself is measured: the footer's 26 px least height would hide a jump."""
    for name in classes:
        widget.add_css_class(name)
    box = Gtk.Box(css_classes=parent_classes)
    box.append(widget)
    return widget


@pytest.mark.parametrize(
    ("parent_classes", "classes"),
    [
        # The footer's hint (app.py's status bar).
        (["statusbar"], ["status-label"]),
        # The badge's first line, by the pointer.
        (["seg-badge"], []),
        # The badge's hint line under it, smaller still.
        (["seg-badge"], ["hint"]),
    ],
    ids=["footer", "badge", "badge hint"],
)
def test_a_line_with_a_keycap_is_as_tall_as_the_plain_line(
    parent_classes: list[str], classes: list[str]
) -> None:
    plain = _line(parent_classes, classes, Gtk.Label(label="Esc cancels Split"))
    with_caps = _line(parent_classes, classes, KeyLabel("{Esc} cancels Split"))
    _, plain_height, _, plain_baseline = plain.measure(Gtk.Orientation.VERTICAL, -1)
    _, caps_height, _, caps_baseline = with_caps.measure(Gtk.Orientation.VERTICAL, -1)
    assert caps_height == plain_height, "a cap never makes its line taller: the line would jump"
    assert caps_baseline == plain_baseline, "the words sit where they sat"


def test_a_line_keeps_its_height_as_its_hint_gains_and_loses_keys() -> None:
    label = KeyLabel("Click an object to keep it")
    line = _line(["statusbar"], ["status-label"], label)
    heights = []
    for hint in ("Click an object to keep it", "{Esc} cancels Split", "{Ctrl+Shift+Z}"):
        label.set_hint(hint)
        heights.append(line.measure(Gtk.Orientation.VERTICAL, -1)[1])
    assert len(set(heights)) == 1, f"the footer jumped as its hint changed: {heights}"


def test_an_ellipsized_line_shows_no_cap_past_its_ellipsis() -> None:
    label = KeyLabel("{Ctrl}-click adds −, drag for a box · {Ctrl+Z} steps back · {Enter} keeps it")
    natural = label.measure(Gtk.Orientation.HORIZONTAL, -1)[1]
    # A third of its width: the first cap fits, "Enter" is long gone.
    window = Gtk.Window(child=label, default_width=natural // 3)
    window.present()
    try:
        spin_until(lambda: 0 < label.get_width() < natural // 2, "the label laid out narrow")
        shown = [cap.get_child_visible() for cap in _cap_widgets(label)]
        assert shown[0], "a cap before the ellipsis shows"
        assert not shown[-1], "a cap past the ellipsis would float over nothing"
    finally:
        window.destroy()


def _cap_widgets(label: KeyLabel) -> list[Gtk.Widget]:
    out = []
    child = label.get_first_child()
    while child is not None:
        out.append(child)
        child = child.get_next_sibling()
    return out
