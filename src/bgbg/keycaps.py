"""Keys drawn as keycaps wherever the window names one: the badge, the footer, tooltips, Help.

A hint names its keys in braces (keys.py): "{Esc} cancels Split". KeyLabel shows
it as a label would, with each key on a small cap: a rounded key seen from
above, lighter at its top, with a thin outline and a deeper bottom edge. A
combination gets a cap for each key, with a thin "+" between them.

Every surface goes through this module, so they all match: KeyLabel for a line
or a paragraph, set_tooltip for a tooltip, toast for a toast, action_row for a
Help row, alert for a dialog whose body names a key. Screen readers and the
tooltip's text get the plain sentence, "Esc cancels Split".

How a cap keeps the line still:
- **The text is one Pango layout.** Each key is a blank in it (a shape), as wide
  as its cap and exactly as tall as the font's line. So the line wraps,
  ellipsizes and sits on its baseline as a plain label's does.
- **The cap is a Gtk.Label with the keycap class,** drawn over its blank. It
  may reach a pixel past the line above and below, but never makes it taller.
"""

from __future__ import annotations

import functools
import math
from enum import Enum

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Graphene", "1.0")
from gi.repository import Adw, Gdk, GLib, GObject, Graphene, Gtk, Pango  # noqa: E402

import keys  # noqa: E402

KEYCAP = "keycap"
"""A cap's CSS class."""

CSS = """
/* A key seen from above (keycaps.py): lighter at its top, a thin outline, and a
   deeper bottom edge, so it reads as a raised key. Smaller and bolder than the
   line around it; its height stays inside the line's. Colors are the theme's:
   the card color libadwaita raises things with, and the text's own color. */
label.keycap {
  font-size: 0.86em;
  font-weight: 700;
  min-width: 0.9em;
  padding: 0 0.3em;
  border-radius: 0.36em;
  border: 1px solid alpha(currentColor, 0.2);
  border-bottom-color: alpha(currentColor, 0.36);
  background-color: var(--card-bg-color);
  background-image: linear-gradient(to bottom, alpha(white, 0.12), alpha(black, 0.05));
  box-shadow: inset 0 -1px alpha(black, 0.08), 0 1px 1px alpha(black, 0.06);
}
/* The surfaces that stay dark in both schemes (tooltips, toasts, and Segment's badge
   and chips over the photo): the card color is white there in the light scheme, so
   the cap is made of the text's own light color instead. */
tooltip label.keycap, toast label.keycap, .osd label.keycap,
.seg-badge label.keycap, .seg-chip label.keycap {
  background-color: alpha(currentColor, 0.12);
  background-image: linear-gradient(to bottom, alpha(currentColor, 0.14),
                                    alpha(currentColor, 0.02));
  border-color: alpha(currentColor, 0.3);
  border-bottom-color: alpha(black, 0.55);
  box-shadow: inset 0 1px alpha(currentColor, 0.1), 0 1px 1px alpha(black, 0.3);
}
"""

_BLANK = "\N{OBJECT REPLACEMENT CHARACTER}"
"""U+FFFC: the layout's blank where a cap goes."""

_BLANK_BYTES = len(_BLANK.encode())

BEARING_PX = 1
"""Room either side of a cap, so it never touches the letters beside it."""

JOIN_ALPHA = 0.55
"""How strongly the "+" between a combination's caps shows: thinner than the words."""

JOIN_SCALE = 0.85
"""The "+" a touch smaller than the words, so the caps carry the combination."""

_PANGO_OPAQUE = 0xFFFF
"""Pango's alpha for fully opaque: its alpha attributes run from 0 to 65535."""

ROW_ICON_GAP_PX = 6
"""The header's spacing that an action row's empty icon adds before its title (libadwaita 1.10):
a Help row with keys keeps its title where every other row has it."""


class Fit(Enum):
    """How a KeyLabel fits its width, as a Gtk.Label's ellipsize and wrap do."""

    LINE = "line"  # one line, ellipsized at its end when there's no room
    WRAP = "wrap"  # a paragraph, wrapped between words


@functools.cache
def _style(display: Gdk.Display) -> None:
    """The caps' CSS, once per display."""
    provider = Gtk.CssProvider()
    provider.load_from_string(CSS)
    Gtk.StyleContext.add_provider_for_display(
        display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )


def _alignment(xalign: float) -> Pango.Alignment:
    if xalign >= 0.75:
        return Pango.Alignment.RIGHT
    if xalign >= 0.25:
        return Pango.Alignment.CENTER
    return Pango.Alignment.LEFT


class KeyLabel(Gtk.Widget):
    """A hint as a label, its keys on caps; a screen reader reads the plain sentence."""

    __gtype_name__ = "BgbgKeyLabel"

    def __init__(self, hint: str = "", fit: Fit = Fit.LINE, xalign: float = 0.0, **props):
        super().__init__(accessible_role=Gtk.AccessibleRole.LABEL, **props)
        _style(self.get_display())
        self._fit = fit
        self._xalign = xalign
        self._hint: str | None = None
        self._caps: list[Gtk.Label] = []
        # What the last allocation laid out, for drawing: the layout and where it starts.
        self._drawn: Pango.Layout | None = None
        self._origin = (0, 0)
        self.set_hint(hint)

    # ---------- what it says ----------
    @GObject.Property(type=str, default="", flags=GObject.ParamFlags.READABLE)
    def label(self) -> str:
        """The plain sentence: what screen readers read, and what tests and uidrive match."""
        return keys.plain(self._hint or "")

    def set_hint(self, hint: str) -> None:
        if hint == self._hint:
            return
        self._hint = hint
        names = [part.names for part in keys.parse(hint) if isinstance(part, keys.Keys)]
        wanted = [name for combination in names for name in combination]
        while len(self._caps) > len(wanted):
            self._caps.pop().unparent()
        while len(self._caps) < len(wanted):
            cap = Gtk.Label(css_classes=[KEYCAP], accessible_role=Gtk.AccessibleRole.PRESENTATION)
            cap.set_parent(self)
            self._caps.append(cap)
        for cap, name in zip(self._caps, wanted, strict=True):
            cap.set_label(name)
        self.update_property([Gtk.AccessibleProperty.LABEL], [keys.plain(hint)])
        self.notify("label")
        self.queue_resize()

    def get_text(self) -> str:
        """The plain sentence, as Gtk.Label.get_text gives a label's."""
        return keys.plain(self._hint or "")

    # ---------- layout ----------
    def _layout(self) -> tuple[Pango.Layout, list[int], int]:
        """The text with a blank where each cap goes; the blanks' byte offsets; the line's
        ascent, in Pango units."""
        text = []
        at = 0
        blanks: list[int] = []
        joins: list[int] = []
        for part in keys.parse(self._hint or ""):
            if isinstance(part, keys.Text):
                text.append(part.text)
                at += len(part.text.encode())
                continue
            for i, _name in enumerate(part.names):
                if i:
                    joins.append(at)
                    text.append(keys.JOIN)
                    at += len(keys.JOIN.encode())
                blanks.append(at)
                text.append(_BLANK)
                at += _BLANK_BYTES
        layout = self.create_pango_layout("".join(text))
        metrics = layout.get_context().get_metrics(None, None)
        ascent, descent = metrics.get_ascent(), metrics.get_descent()
        attrs = Pango.AttrList()
        for index, cap in zip(blanks, self._caps, strict=True):
            width = (cap.measure(Gtk.Orientation.HORIZONTAL, -1)[1] + 2 * BEARING_PX) * Pango.SCALE
            rect = Pango.Rectangle()
            rect.x, rect.y, rect.width, rect.height = 0, -ascent, width, ascent + descent
            shape = Pango.attr_shape_new(rect, rect)
            shape.start_index, shape.end_index = index, index + _BLANK_BYTES
            attrs.insert(shape)
        for index in joins:
            for attr in (
                Pango.attr_foreground_alpha_new(int(JOIN_ALPHA * _PANGO_OPAQUE)),
                Pango.attr_scale_new(JOIN_SCALE),
            ):
                attr.start_index, attr.end_index = index, index + len(keys.JOIN.encode())
                attrs.insert(attr)
        layout.set_attributes(attrs)
        layout.set_alignment(_alignment(self._xalign))
        if self._fit is Fit.WRAP:
            layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        return layout, blanks, ascent

    def _fit_to(self, layout: Pango.Layout, width: int) -> None:
        """Wrap or ellipsize ``layout`` to ``width`` pixels, as a label would."""
        if self._fit is Fit.WRAP:
            layout.set_width(width * Pango.SCALE)
        elif layout.get_pixel_size()[0] > width:
            layout.set_ellipsize(Pango.EllipsizeMode.END)
            layout.set_width(width * Pango.SCALE)

    def do_get_request_mode(self) -> Gtk.SizeRequestMode:
        if self._fit is Fit.WRAP:
            return Gtk.SizeRequestMode.HEIGHT_FOR_WIDTH
        return Gtk.SizeRequestMode.CONSTANT_SIZE

    def do_measure(self, orientation: Gtk.Orientation, for_size: int) -> tuple[int, int, int, int]:
        layout, _blanks, _ascent = self._layout()
        if orientation == Gtk.Orientation.HORIZONTAL:
            natural = layout.get_pixel_size()[0]
            # The least it can take: an ellipsis, or the widest word of a paragraph.
            if self._fit is Fit.WRAP:
                layout.set_width(0)
            else:
                layout.set_ellipsize(Pango.EllipsizeMode.END)
                layout.set_width(0)
            return min(layout.get_pixel_size()[0], natural), natural, -1, -1
        if for_size >= 0:
            self._fit_to(layout, for_size)
        height = layout.get_pixel_size()[1]
        baseline = layout.get_baseline() // Pango.SCALE
        return height, height, baseline, baseline

    def do_size_allocate(self, width: int, height: int, baseline: int) -> None:
        layout, blanks, ascent = self._layout()
        self._fit_to(layout, width)
        text_width, text_height = layout.get_pixel_size()
        x = 0 if self._fit is Fit.WRAP else math.floor(max(0, width - text_width) * self._xalign)
        if baseline >= 0:
            y = baseline - layout.get_baseline() // Pango.SCALE
        else:
            y = math.floor((height - text_height) / 2)
        self._drawn = layout
        self._origin = (x, y)
        shown = _shown_blanks(layout, blanks)
        for index, cap in zip(blanks, self._caps, strict=True):
            visible = index in shown
            if cap.get_child_visible() != visible:
                cap.set_child_visible(visible)
            if not visible:
                continue
            _min_w, cap_width, _min_b, _nat_b = cap.measure(Gtk.Orientation.HORIZONTAL, -1)
            _min_h, cap_height, _min_b, cap_baseline = cap.measure(
                Gtk.Orientation.VERTICAL, cap_width
            )
            blank = layout.index_to_pos(index)
            line_baseline = y + round((blank.y + ascent) / Pango.SCALE)
            if cap_baseline < 0:
                cap_baseline = cap_height // 2
            rect = Gdk.Rectangle()
            rect.x = x + round(blank.x / Pango.SCALE) + BEARING_PX
            rect.y = line_baseline - cap_baseline
            rect.width, rect.height = cap_width, cap_height
            cap.size_allocate(rect, cap_baseline)

    def do_snapshot(self, snapshot: Gtk.Snapshot) -> None:
        if self._drawn is not None:
            snapshot.save()
            snapshot.translate(Graphene.Point().init(*self._origin))
            snapshot.append_layout(self._drawn, self.get_color())
            snapshot.restore()
        for cap in self._caps:
            self.snapshot_child(cap, snapshot)

    def do_dispose(self) -> None:
        # GTK wants a widget's own children let go of by the time it's disposed.
        for cap in self._caps:
            cap.unparent()
        self._caps = []
        Gtk.Widget.do_dispose(self)


# A label to CSS, so what styles a label (a row's subtitle, dim-label, a toast's heading)
# styles this the same.
KeyLabel.set_css_name("label")


def _shown_blanks(layout: Pango.Layout, blanks: list[int]) -> set[int]:
    """The blanks an ellipsis left. Each blank is a run of its own, and the ellipsis is
    one run standing for all it hid: the line's last."""
    if not layout.is_ellipsized():
        return set(blanks)
    starts = []
    line = layout.get_iter()
    while True:
        run = line.get_run_readonly()
        if run is not None:
            starts.append(run.item.offset)
        if not line.next_run():
            break
    return set(blanks) & set(starts[:-1])


# ---------- the surfaces ----------
class _Tooltip:
    """A widget's tooltip with caps: the hint, and the label the tooltip shows."""

    def __init__(self, hint: str) -> None:
        self.hint = hint
        self.label = KeyLabel(hint)


def set_tooltip(widget: Gtk.Widget, hint: str) -> None:
    """``widget``'s tooltip, its keys on caps. Its tooltip text is the plain sentence, so
    screen readers, uidrive and tests read it as before."""
    widget.set_tooltip_text(keys.plain(hint))
    shown: _Tooltip | None = getattr(widget, "_keycaps_tooltip", None)
    if shown is None:
        if not keys.has_keys(hint):
            return
        shown = _Tooltip(hint)
        # TRICK: PyGObject keeps a wrapper's attributes with its GObject, so a later
        # wrapper for the same widget still finds this.
        widget._keycaps_tooltip = shown  # pyright: ignore[reportAttributeAccessIssue]
        widget.connect("query-tooltip", _query_tooltip)
    shown.hint = hint
    shown.label.set_hint(hint)


def _query_tooltip(
    widget: Gtk.Widget, _x: int, _y: int, _keyboard: object, tooltip: Gtk.Tooltip
) -> bool:
    shown: _Tooltip | None = getattr(widget, "_keycaps_tooltip", None)
    # A tooltip set since without this module (plain text, no keys) shows as GTK shows it.
    if shown is None or not keys.has_keys(shown.hint):
        return False
    if widget.get_tooltip_text() != keys.plain(shown.hint):
        return False
    tooltip.set_custom(shown.label)
    return True


def set_toggle_tooltips(group: Adw.ToggleGroup, hints: list[str]) -> None:
    """Each toggle's tooltip in ``group``, in order, its keys on caps.

    An Adw.Toggle isn't a widget, so the caps go on the buttons the group makes
    for its toggles. Where those can't be found, the toggles keep the plain sentence.
    """
    for index, hint in enumerate(hints):
        toggle = group.get_toggle(index)
        if toggle is not None:
            toggle.set_tooltip(GLib.markup_escape_text(keys.plain(hint)))
    buttons = []
    child = group.get_first_child()
    while child is not None:
        if isinstance(child, Gtk.ToggleButton):
            buttons.append(child)
        child = child.get_next_sibling()
    if len(buttons) != len(hints):
        return
    for button, hint in zip(buttons, hints, strict=True):
        set_tooltip(button, hint)


def toast(hint: str, **props) -> Adw.Toast:
    """A toast saying ``hint``, its keys on caps."""
    if not keys.has_keys(hint):
        return Adw.Toast(title=GLib.markup_escape_text(hint), **props)
    # The heading class, as the toast's own title has.
    return Adw.Toast(custom_title=KeyLabel(hint, css_classes=["heading"]), **props)


def action_row(title: str, subtitle: str, prefix: Gtk.Widget) -> Adw.PreferencesRow:
    """A Help row: ``prefix``, then its title and subtitle, their keys on caps.

    An action row's title and subtitle are text only, so a row that names a key
    is built as one is, from its parts, and tells screen readers the plain words.
    """
    if not (keys.has_keys(title) or keys.has_keys(subtitle)):
        row = Adw.ActionRow(
            title=GLib.markup_escape_text(title), subtitle=GLib.markup_escape_text(subtitle)
        )
        row.add_prefix(prefix)
        return row
    # An action row's own parts, by the CSS names libadwaita styles them by: a header
    # box, then a title box holding the title and the subtitle.
    words = Gtk.Box(
        orientation=Gtk.Orientation.VERTICAL,
        hexpand=True,
        valign=Gtk.Align.CENTER,
        css_classes=["title"],
    )
    words.append(KeyLabel(title, Fit.WRAP, css_classes=["title"]))
    if subtitle:
        words.append(KeyLabel(subtitle, Fit.WRAP, css_classes=["subtitle"]))
    # An action row has an empty icon between its prefixes and its title box: one gap more.
    words.set_margin_start(ROW_ICON_GAP_PX)
    header = Gtk.Box(css_classes=["header"])
    header.append(prefix)
    header.append(words)
    row = Adw.PreferencesRow(title=keys.plain(title), child=header, activatable=False)
    row.update_property(
        [Gtk.AccessibleProperty.LABEL, Gtk.AccessibleProperty.DESCRIPTION],
        [keys.plain(title), keys.plain(subtitle)],
    )
    return row


def alert(heading: str, body: str) -> Adw.AlertDialog:
    """A question whose body may name a key: the body on caps, under the heading."""
    if not keys.has_keys(body):
        return Adw.AlertDialog(heading=heading, body=body)
    dialog = Adw.AlertDialog(heading=heading)
    dialog.set_extra_child(KeyLabel(body, Fit.WRAP, xalign=0.5, css_classes=["body"]))
    dialog.update_property([Gtk.AccessibleProperty.DESCRIPTION], [keys.plain(body)])
    return dialog
