"""The widgets the pages share, so the pages look and lay out alike.

Each page builds its own with these, wherever its module lives. The
buttons' look is in app.py's CSS (`.pill`, `.action-bar`).
"""
import enum

from gi.repository import Adw, GLib, Gsk, Gtk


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
    status = Gtk.Label(xalign=0, label=status_text)   # detached: footer shows it
    spacer = Gtk.Box()
    spacer.set_hexpand(True)           # keep Save pinned far-right
    bar.append(spacer)
    if cancel is not None:
        bar.append(cancel)
    if save is not None:
        bar.append(save)
    return bar, status, spinner


class Motion(enum.Enum):
    """What a progress bar's motion says; each is a CSS class with its own animation."""

    RUNNING = "running"        # a known fraction: a sheen sweeps the filled part, on the GPU
    UNKNOWN = "unknown"        # no fraction yet: a pulse sweeps the whole bar


class ProgressMotion:
    """How a progress bar moves: eased steps, a sheen on the GPU while work runs, a fade-out.

    Every motion runs on the frame clock, as CSS or libadwaita animations,
    never as an idle or timeout per frame: idle callbacks once starved the
    worker's replies. Both kinds follow gtk-enable-animations, so with
    animations off the bar jumps and nothing moves. A hidden bar runs nothing.
    """

    EASE_MS = 250
    FADE_MS = 300
    SHEEN = "sheen"                 # the CSS class that adds the sweep to RUNNING

    def __init__(self, bar):
        self._bar = bar
        self._mode = None               # the Motion shown, or None while hidden
        self._target = 0.0              # the fraction the bar shows or eases to
        self._last_step_us = 0          # when move_to last ran, monotonic microseconds
        self._ease = Adw.TimedAnimation.new(
            bar, 0.0, 0.0, self.EASE_MS,
            Adw.CallbackAnimationTarget.new(lambda value: bar.set_fraction(value)))
        self._ease.set_easing(Adw.Easing.EASE_OUT_CUBIC)
        self._fade = Adw.TimedAnimation.new(
            bar, 1.0, 0.0, self.FADE_MS, Adw.PropertyAnimationTarget.new(bar, "opacity"))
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
        self._fade.reset()              # a run that starts while the last one fades out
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
