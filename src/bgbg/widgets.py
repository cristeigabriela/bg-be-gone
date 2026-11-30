"""The widgets the pages share, so the pages look and lay out alike.

Each page builds its own with these, wherever its module lives. The
buttons' look is in style.py's CSS (`.pill`, `.action-bar`).
"""

import enum

from gi.repository import Adw, Gdk, Gio, GLib, Graphene, Gsk, Gtk, Pango


class AspectBin(Gtk.Widget):
    """Lays its child out at one shape: as tall as its width over `ratio`.

    It asks for that height at whatever width it gets, so its parent can't
    make it shorter. Gtk.AspectFrame doesn't ask: a grid row in one is only
    as tall as its picture's natural height, and a box short of room shrinks
    it to fit, so its size would follow whatever else shares the box.
    """

    def __init__(self, child, *, ratio, min_width, natural_width):
        super().__init__()
        self.child = child
        self._ratio = ratio
        self._widths = (min_width, natural_width)
        child.set_parent(self)

    def do_get_request_mode(self):
        return Gtk.SizeRequestMode.HEIGHT_FOR_WIDTH

    def do_measure(self, orientation, for_size):
        if orientation == Gtk.Orientation.HORIZONTAL:
            return self._widths[0], self._widths[1], -1, -1
        width = for_size if for_size >= 0 else self._widths[1]
        height = round(width / self._ratio)
        return height, height, -1, -1

    def do_size_allocate(self, width, height, baseline):
        self.child.allocate(width, height, baseline, None)

    def do_dispose(self):
        if self.child is not None:
            self.child.unparent()
            self.child = None
        Gtk.Widget.do_dispose(self)


def primary_button(label, icon=None):
    """The one bold, rounded call-to-action button (Generate / Segment / Run)."""
    b = Gtk.Button()
    if icon:
        b.set_child(Adw.ButtonContent(icon_name=icon, label=label))
    else:
        b.set_label(label)
    b.add_css_class("suggested-action")
    b.add_css_class("pill")
    return b


def pill_button(label):
    b = Gtk.Button(label=label)
    b.add_css_class("pill")
    return b


def save_button(label="Save…"):
    """Consistent Save button (icon + label), disabled until there's something."""
    b = Gtk.Button()
    b.set_child(Adw.ButtonContent(icon_name="document-save-symbolic", label=label))
    b.add_css_class("pill")
    b.set_sensitive(False)
    return b


class BusySpinner(Gtk.Box):
    """An action bar's busy indicator: an Adw.Spinner in a slot of fixed size.

    Not Gtk.Spinner: since GTK 4.24 it pauses its animation when its page is
    hidden, and doesn't resume it when the page is shown again. After a visit
    to another page, it draws a still, full ring for as long as it runs.

    An Adw.Spinner animates whenever it's on screen, so start shows it and
    stop hides it. The slot keeps its size, so the bar never reflows.
    """

    SIZE = 18

    def __init__(self):
        super().__init__()
        self.set_size_request(self.SIZE, self.SIZE)
        self.set_valign(Gtk.Align.CENTER)
        # Sized, not expanded: an expanding child makes the whole bar expand.
        self._spinner = Adw.Spinner(visible=False)
        self._spinner.set_size_request(self.SIZE, self.SIZE)
        self.append(self._spinner)

    def start(self):
        self._spinner.set_visible(True)

    def stop(self):
        self._spinner.set_visible(False)


def action_bar(primary=None, secondary=(), cancel=None, save=None, status_text=""):
    """Standard action row with fixed slots so Save is always far-right and the
    layout is identical on every page. Returns (bar, status_label, spinner).

    The status label is intentionally NOT shown here — status text lives only in
    the window footer (statusbar) to avoid showing the same message twice. The
    label object is still returned so callers `set_text` on it and the footer
    mirror picks it up."""
    bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    bar.add_css_class("action-bar")
    if primary is not None:
        bar.append(primary)
    for b in secondary:
        bar.append(b)
    spinner = BusySpinner()
    bar.append(spinner)
    status = Gtk.Label(xalign=0, label=status_text)  # detached: footer shows it
    spacer = Gtk.Box()
    spacer.set_hexpand(True)  # keep Save pinned far-right
    bar.append(spacer)
    if cancel is not None:
        bar.append(cancel)
    if save is not None:
        bar.append(save)
    return bar, status, spinner


class Motion(enum.Enum):
    """What a progress bar's motion says; each is a CSS class with its own animation."""

    RUNNING = "running"  # a known fraction: a sheen sweeps the filled part, on the GPU
    UNKNOWN = "unknown"  # no fraction yet: a pulse sweeps the whole bar


class ProgressMotion:
    """How a progress bar moves: eased steps, a sheen on the GPU while work runs, a fade-out.

    Every motion runs on the frame clock, as CSS or libadwaita animations,
    never as an idle or timeout per frame: idle callbacks once starved the
    worker's replies. Both kinds follow gtk-enable-animations, so with
    animations off the bar jumps and nothing moves. A hidden bar runs nothing.
    """

    EASE_MS = 250
    FADE_MS = 300
    SHEEN = "sheen"  # the CSS class that adds the sweep to RUNNING

    def __init__(self, bar):
        self._bar = bar
        self._mode = None  # the Motion shown, or None while hidden
        self._target = 0.0  # the fraction the bar shows or eases to
        self._last_step_us = 0  # when move_to last ran, monotonic microseconds
        self._ease = Adw.TimedAnimation.new(
            bar,
            0.0,
            0.0,
            self.EASE_MS,
            Adw.CallbackAnimationTarget.new(lambda value: bar.set_fraction(value)),
        )
        self._ease.set_easing(Adw.Easing.EASE_OUT_CUBIC)
        self._fade = Adw.TimedAnimation.new(
            bar, 1.0, 0.0, self.FADE_MS, Adw.PropertyAnimationTarget.new(bar, "opacity")
        )
        self._fade.connect("done", self._on_faded)

    def move_to(self, fraction):
        """Show the bar heading to `fraction`; it never eases backwards."""
        # A new run, one after the pulse, or one that started over: jump there.
        restart = self._mode is not Motion.RUNNING or fraction < self._target
        # Steps closer together than an ease already look smooth, and easing
        # each of them would redraw every frame for as long as they keep coming.
        now = GLib.get_monotonic_time()
        frequent = now - self._last_step_us < self.EASE_MS * 1000
        self._last_step_us = now
        self._show(Motion.RUNNING)
        if restart or frequent:
            self._ease.reset()
            self._bar.set_fraction(fraction)
        else:
            self._ease.set_value_from(self._bar.get_fraction())
            self._ease.set_value_to(fraction)
            self._ease.play()
        self._target = fraction

    def unknown(self):
        """Show work with no fraction yet: a soft pulse across the whole bar."""
        self._show(Motion.UNKNOWN)
        self._ease.reset()
        self._bar.set_fraction(1.0)

    def fade_out(self):
        if self._mode is None:
            return
        self._mode = None
        for motion in Motion:
            self._bar.remove_css_class(motion.value)
        self._fade.play()

    def _show(self, mode):
        self._fade.reset()  # a run that starts while the last one fades out
        self._bar.set_opacity(1.0)
        for motion in Motion:
            self._bar.remove_css_class(motion.value)
        self._bar.add_css_class(mode.value)
        # Cairo paints the whole window in software for every frame of the
        # sweep (a quarter of a core on Windows), so it only runs on the GPU.
        if self._drawn_on_gpu():
            self._bar.add_css_class(self.SHEEN)
        else:
            self._bar.remove_css_class(self.SHEEN)
        self._bar.set_visible(True)
        self._mode = mode

    def _drawn_on_gpu(self):
        native = self._bar.get_native()
        renderer = native.get_renderer() if native is not None else None
        return renderer is not None and not isinstance(renderer, Gsk.CairoRenderer)

    def _on_faded(self, *_):
        self._bar.set_visible(False)
        self._bar.set_opacity(1.0)
        self._ease.reset()
        self._target = 0.0


def model_picker(title, sections, describe):
    """An Adw.ComboRow of models, in titled sections, two lines per model.

    The row shows a model's short name. The open list shows its full name and
    a dim line under it, and never ellipsizes, so it grows as wide as its
    longest line instead of cutting names off.

    Args:
        title: the row's title.
        sections: ``[(header or None, [key, ...]), ...]`` in picker order.
        describe: ``key -> (short, name, subtitle)``, read each time a model is shown.

    Returns:
        ``(row, refresh)``: the row, whose selected item is a Gtk.StringObject
        holding the key, and a function that redraws every entry, for when
        what ``describe`` says has changed (the engine, and so the VRAM).
    """
    stores = Gio.ListStore(item_type=Gio.ListModel)
    headers = {}  # first key of a section -> that section's header
    for header, keys in sections:
        stores.append(Gtk.StringList.new(keys))
        if header and keys:
            headers[keys[0]] = header
    # A flattened list of lists is a section model: one section per list.
    model = Gtk.FlattenListModel.new(stores)

    def setup_value(_factory, item):
        # The row may ellipsize; the open list shows the whole name.
        item.set_child(Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END))

    def bind_value(_factory, item):
        item.get_child().set_label(describe(item.get_item().get_string())[0])

    def setup_entry(_factory, item):
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        text.append(Gtk.Label(xalign=0))
        sub = Gtk.Label(xalign=0)
        sub.add_css_class("dim-label")
        sub.add_css_class("caption")
        text.append(sub)
        # A custom list factory drops libadwaita's checkmark, so draw our own.
        check = Gtk.Image(icon_name="object-select-symbolic")
        entry = Gtk.Box(spacing=12)
        entry.append(text)
        entry.append(check)
        item.set_child(entry)

    # The check marks the row's choice. Not the list item's own selected
    # state: the open list selects whatever the pointer is over.
    checks = {}  # each bound entry's check -> the key it shows

    def show_check(check):
        chosen = row.get_selected_item()
        mark = chosen is not None and checks.get(check) == chosen.get_string()
        check.set_opacity(1 if mark else 0)

    def bind_entry(_factory, item):
        key = item.get_item().get_string()
        _short, name, subtitle = describe(key)
        text = item.get_child().get_first_child()
        text.get_first_child().set_label(name)
        text.get_last_child().set_label(subtitle)
        check = text.get_next_sibling()
        checks[check] = key
        show_check(check)

    def unbind_entry(_factory, item):
        checks.pop(item.get_child().get_last_child(), None)

    def setup_header(_factory, header):
        # Indented to line up with the entries' text: list headers get no row padding.
        label = Gtk.Label(xalign=0, margin_start=16, margin_top=6, margin_bottom=2)
        label.add_css_class("caption-heading")
        label.add_css_class("dim-label")
        header.set_child(label)

    header_labels = set()  # every header label made, to find a section's on screen

    def bind_header(_factory, header):
        label = header.get_child()
        label.set_label(headers.get(header.get_item().get_string(), ""))
        header_labels.add(label)

    def factory(setup, bind, unbind=None):
        f = Gtk.SignalListItemFactory()
        f.connect("setup", setup)
        f.connect("bind", bind)
        if unbind is not None:
            f.connect("unbind", unbind)
        return f

    row = Adw.ComboRow(title=title, model=model)

    def refresh():
        # New factories rebind every entry, and the row's own value.
        row.set_factory(factory(setup_value, bind_value))
        row.set_list_factory(factory(setup_entry, bind_entry, unbind_entry))

    refresh()
    row.connect("notify::selected", lambda *_: [show_check(c) for c in list(checks)])
    # Section headers need libadwaita 1.6; older ones list the same models unheaded.
    if not headers or not hasattr(row, "set_header_factory"):
        return row, refresh
    row.set_header_factory(factory(setup_header, bind_header))

    # The section each position is in: (its first position, its header).
    section_of, at = [], 0
    for header, keys in sections:
        section_of += [(at, header)] * len(keys)
        at += len(keys)

    # The list opens on the selected model with its section's header above it.
    # libadwaita keeps the list where it was, and GTK, scrolling to a row,
    # stops with the row at the edge and its header out of sight.
    def scroll_to_selected(listview, scrolled):
        selected = max(row.get_selected(), 0)
        listview.scroll_to(selected, Gtk.ListScrollFlags.NONE, None)
        _after_next_frame(scrolled, show_header, listview, scrolled, selected, 1)

    def show_header(listview, scrolled, selected, retries):
        start, header = section_of[selected]
        label = next((w for w in header_labels if w.get_mapped() and w.get_label() == header), None)
        if label is None:
            # Too far up to have a widget: bring the section's first row in, then look again.
            if retries:
                listview.scroll_to(start, Gtk.ListScrollFlags.NONE, None)
                _after_next_frame(scrolled, show_header, listview, scrolled, selected, retries - 1)
            return
        ok, at = label.get_parent().compute_point(scrolled, Graphene.Point())
        if ok and at.y < 0:
            # Sections are shorter than the list, so the selection stays in view.
            adj = scrolled.get_vadjustment()
            adj.set_value(0.0 if start == 0 else max(0.0, adj.get_value() + at.y))

    popover = next((w for w in _descendants(row) if isinstance(w, Gtk.Popover)), None)
    inside = list(_descendants(popover)) if popover is not None else []
    listview = next((w for w in inside if isinstance(w, Gtk.ListView)), None)
    scrolled = next((w for w in inside if isinstance(w, Gtk.ScrolledWindow)), None)
    if listview is not None and scrolled is not None:
        popover.connect(
            "map", lambda *_: _after_next_frame(scrolled, scroll_to_selected, listview, scrolled)
        )
    return row, refresh


def _after_next_frame(widget, callback, *args):
    """Call `callback(*args)` once, after `widget`'s next frame is laid out and drawn.

    An idle callback can run before the frame it waits for: the frame clock
    paces frames to the display, and idles run whenever the loop is free.
    """
    clock = widget.get_frame_clock()
    if clock is None:
        return
    handler = None

    def run(_clock):
        clock.disconnect(handler)
        callback(*args)

    handler = clock.connect("after-paint", run)
    clock.request_phase(Gdk.FrameClockPhase.AFTER_PAINT)


def _descendants(widget):
    """Every widget under `widget`, depth first."""
    child = widget.get_first_child()
    while child is not None:
        yield child
        yield from _descendants(child)
        child = child.get_next_sibling()
