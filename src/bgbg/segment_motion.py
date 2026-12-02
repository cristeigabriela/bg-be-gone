"""Segment's animations, shared by the old viewer.ImageView and the new SegmentCanvas.

One home for their look and timing, so both pages move the same way:
  - the scan shimmer: a soft diagonal band sweeping Source while Find all runs
  - marching ants: a dashed stroke whose dashes travel along an outline
  - the glow and tint: a blurred halo and a soft fill over a mask
  - the outline morph: one outline tweening into the next when the target changes
  - the reveal (fade and scale-in), the keep "pop", and the breathing pulse

Every animation runs on the frame clock and honours gtk-enable-animations;
the widgets decide when to start and stop their tick.
"""
from __future__ import annotations

import colorsys
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import gi

gi.require_version("Gdk", "4.0")
gi.require_version("Gsk", "4.0")
gi.require_version("Graphene", "1.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, Graphene, Gsk, Gtk  # noqa: E402

Ring = list[tuple[float, float]]
"""A closed outline, as (x, y) source pixels."""

REVEAL_MS = 300.0
"""Overlays fade and scale in this long when Find all's masks arrive."""
POP_MS = 300.0
"""A kept object swells and settles this long."""
MORPH_MS = 240.0
"""An outline tweens into the next target this long."""
MORPH_N = 64
"""Points each outline is resampled to, so two outlines tween point by point."""
ANT_SPEED_PX = 24.0
"""How fast marching ants travel, in screen pixels a second."""
ANT_DASH_PX = (6.0, 4.5)
"""An ant and the gap after it, in screen pixels."""
ANT_WIDTH_PX = 1.6
PULSE_HZ = 1.1
"""The glow breathes this many times a second."""
SCAN_LOOP_S = 1.2
"""One sweep of the scan shimmer, from before the top-left to past the bottom-right."""
# Press and hold, the "swizzle": a wave spawns every SPAWN ms while held and lives
# WAVE ms; on release the object springs back and its glow decays.
PRESS_WAVE_MS = 720.0
PRESS_SPAWN_MS = 450.0
PRESS_DECAY_MS = 460.0
PRESS_SPRING_MS = 360.0
PRESS_SCALE = 0.97
"""A pressed object dips to this scale, and springs back on release."""
_WAVE_ALPHA = 0.5
_WAVE_START_PX = 8.0
"""A wave's radius as it spawns, in source pixels."""
_WAVE_WIDTH_PX = 3.0
REVEAL_SCALE = 0.97
"""Overlays scale in from this as they fade in."""
_POP_SWELL = 0.09
_SHIMMER_BAND = 0.13
_SHIMMER_PEAK = 0.18
_SHIMMER_OPACITY = 0.9


def animations_on() -> bool:
    """Whether the user lets things move: GTK's animations on, and no ask for reduced motion.

    GTK 4.24 maps Windows' "Animation effects" switch to gtk-interface-reduced-motion,
    not gtk-enable-animations, so both are read. With either off, nothing loops
    or tweens: states change at once.
    """
    settings = Gtk.Settings.get_default()
    if settings is None:
        return True
    if not settings.get_property("gtk-enable-animations"):
        return False
    # Older GTKs have no reduced-motion setting.
    if settings.find_property("gtk-interface-reduced-motion") is None:
        return True
    return settings.get_property("gtk-interface-reduced-motion") != Gtk.ReducedMotion.REDUCE


def ease_out(p: float) -> float:
    return 1.0 - (1.0 - p) ** 3


def ease_out_back(p: float) -> float:
    """Ease-out with a slight overshoot past 1.0 near the end (iOS spring feel)."""
    c = 1.70158
    p -= 1.0
    return 1.0 + (c + 1.0) * p ** 3 + c * p ** 2


def pulse(elapsed_s: float) -> float:
    """The breathing glow's level, 0..1, ``elapsed_s`` into the animation."""
    return 0.5 * (1.0 + math.sin(elapsed_s * 2.0 * math.pi * PULSE_HZ))


def pop_scale(elapsed_ms: float) -> float:
    """A kept object's scale ``elapsed_ms`` after it was kept: a small swell, then 1."""
    p = elapsed_ms / POP_MS
    if p <= 0.0 or p >= 1.0:
        return 1.0
    return 1.0 + _POP_SWELL * math.sin(p * math.pi) * (1.0 - p)


def reveal_level(elapsed_ms: float) -> float:
    """How far in the reveal is, 0..1 (eased), ``elapsed_ms`` after the masks arrived."""
    p = elapsed_ms / REVEAL_MS
    return 1.0 if p >= 1.0 else ease_out(max(0.0, p))


@dataclass(frozen=True)
class RippleFrame:
    """One frame of the press-and-hold ripple."""

    scale: float                  # the pressed object's: PRESS_SCALE held, springing back to 1
    fade: float                   # 1 while held, down to 0 after the release
    waves: tuple[tuple[float, float], ...]   # each wave's reach (0..1, eased) and alpha


def ripple(age_ms: float, held_ms: float | None) -> RippleFrame:
    """The ripple ``age_ms`` after the press; ``held_ms`` is how long it was held, None while held.

    A quick tap still plays one full wave that outlives the click.
    """
    held = held_ms is None
    released_ms = 0.0 if held_ms is None else age_ms - held_ms
    fade = 1.0 if held else max(0.0, 1.0 - released_ms / PRESS_DECAY_MS)
    spring = ease_out_back(min(1.0, released_ms / PRESS_SPRING_MS))
    scale = PRESS_SCALE if held else PRESS_SCALE + (1.0 - PRESS_SCALE) * spring
    last_spawn = age_ms if held_ms is None else held_ms
    count = int(last_spawn / PRESS_SPAWN_MS) + 1
    first = max(0, int((age_ms - PRESS_WAVE_MS) / PRESS_SPAWN_MS))
    waves = []
    for index in range(first, count):
        age = age_ms - index * PRESS_SPAWN_MS
        if 0.0 <= age < PRESS_WAVE_MS:
            phase = age / PRESS_WAVE_MS
            waves.append((ease_out(phase), (1.0 - phase) * _WAVE_ALPHA * fade))
    return RippleFrame(scale, fade, tuple(waves))


def ripple_over(age_ms: float, held_ms: float | None) -> bool:
    """Whether the ripple has fully decayed after its release."""
    return held_ms is not None and age_ms - held_ms > PRESS_WAVE_MS


def reveal_scale(level: float) -> float:
    """The overlays' scale at a reveal ``level`` (0..1): from REVEAL_SCALE to 1."""
    return REVEAL_SCALE + (1.0 - REVEAL_SCALE) * level


def scan_phase(elapsed_s: float) -> float:
    """Where the scan shimmer's band is in its loop, 0..1."""
    return (elapsed_s / SCAN_LOOP_S) % 1.0


# ---------- outlines as rings ----------
def polygon_area_abs(poly: Sequence[tuple[float, float]]) -> float:
    """Absolute shoelace area of a closed polygon."""
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def resample_closed(poly: Sequence[tuple[float, float]], n: int) -> Ring:
    """Resample a closed polygon to ``n`` points spaced uniformly by arc length."""
    m = len(poly)
    if m == 0:
        return [(0.0, 0.0)] * n
    pts = [(float(x), float(y)) for x, y in poly]
    if m < 2:
        return [pts[0]] * n
    seglen = []
    total = 0.0
    for i in range(m):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        d = math.hypot(x1 - x0, y1 - y0)
        seglen.append(d)
        total += d
    if total <= 0.0:
        return [pts[0]] * n
    out = []
    step = total / n
    i = 0
    acc = 0.0
    for k in range(n):
        target = k * step
        while i < m and acc + seglen[i] < target:
            acc += seglen[i]
            i += 1
        if i >= m:
            out.append(pts[0])
            continue
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        f = (target - acc) / seglen[i] if seglen[i] > 0 else 0.0
        out.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    return out


def align_ring(ring: Ring) -> Ring:
    """Rotate the ring so index 0 is the topmost-then-leftmost point: a stable
    starting correspondence, so two rings tween without gratuitous twisting."""
    if not ring:
        return ring
    best = min(range(len(ring)), key=lambda i: (ring[i][1], ring[i][0]))
    return ring[best:] + ring[:best]


def ring_of(contour: Sequence[Sequence[tuple[float, float]]] | None) -> Ring | None:
    """An outline's largest polygon as the morph's ring, or None without one."""
    if not contour:
        return None
    largest = max(contour, key=polygon_area_abs)
    return align_ring(resample_closed(largest, MORPH_N))


def centre_of(ring: Ring) -> tuple[float, float]:
    n = float(len(ring))
    return (sum(p[0] for p in ring) / n, sum(p[1] for p in ring) / n)


def path_from_contours(contours: Sequence[Sequence[tuple[float, float]]] | None) -> Gsk.Path | None:
    """Every polygon of an outline as one closed path, or None without any."""
    if not contours:
        return None
    builder = Gsk.PathBuilder.new()
    added = False
    for poly in contours:
        if len(poly) < 2:
            continue
        builder.move_to(poly[0][0], poly[0][1])
        for x, y in poly[1:]:
            builder.line_to(x, y)
        builder.close()
        added = True
    return builder.to_path() if added else None


def ring_path(ring: Ring) -> Gsk.Path:
    builder = Gsk.PathBuilder.new()
    builder.move_to(ring[0][0], ring[0][1])
    for x, y in ring[1:]:
        builder.line_to(x, y)
    builder.close()
    return builder.to_path()


# ---------- colours ----------
def object_colour(cx: float, cy: float) -> Gdk.RGBA:
    """An object's own tint, hashed from where it is, as the old page's worker picked it.

    The same place always gets the same colour, whatever order objects were found in.
    """
    key = f"{int(cx) // 8}:{int(cy) // 8}".encode()
    hue = (zlib.crc32(key) % 3600) / 3600.0
    c = Gdk.RGBA()
    c.red, c.green, c.blue = colorsys.hsv_to_rgb(hue, 0.68, 1.0)
    c.alpha = 1.0
    return c



def blend(a: Gdk.RGBA, b: Gdk.RGBA, e: float) -> Gdk.RGBA:
    c = Gdk.RGBA()
    c.red = a.red + (b.red - a.red) * e
    c.green = a.green + (b.green - a.green) * e
    c.blue = a.blue + (b.blue - a.blue) * e
    c.alpha = a.alpha + (b.alpha - a.alpha) * e
    return c


def with_alpha(col: Gdk.RGBA, a: float) -> Gdk.RGBA:
    """``col`` with its alpha scaled by ``a`` (clamped to 0..1)."""
    c = Gdk.RGBA()
    c.red, c.green, c.blue = col.red, col.green, col.blue
    c.alpha = col.alpha * max(0.0, min(1.0, a))
    return c


# ---------- drawing ----------
def append_shimmer(snapshot: Gtk.Snapshot, rect: Graphene.Rect, phase: float,
                   bounds: Graphene.Rect | None = None) -> None:
    """The "scanning" cue: a soft diagonal highlight band over ``rect``, at ``phase`` (0..1).

    A moving bright stop in an otherwise transparent linear gradient, from the
    top-left to the bottom-right. The band starts before the corner and ends
    past the other, so it enters and leaves rather than wrapping abruptly.

    ``bounds`` draws only that part of it, the sweep unchanged: Edge quality's
    band, whose box is often a small part of the picture.
    """
    p = -0.20 + 1.40 * phase

    def stop(off: float, a: float) -> Gsk.ColorStop:
        s = Gsk.ColorStop()
        c = Gdk.RGBA()
        c.red = c.green = c.blue = 1.0
        c.alpha = a
        s.offset = min(1.0, max(0.0, off))
        s.color = c
        return s

    stops = [stop(0.0, 0.0), stop(p - _SHIMMER_BAND, 0.0), stop(p, _SHIMMER_PEAK),
             stop(p + _SHIMMER_BAND, 0.0), stop(1.0, 0.0)]
    snapshot.push_opacity(_SHIMMER_OPACITY)
    snapshot.append_linear_gradient(
        bounds if bounds is not None else rect,
        Graphene.Point().init(rect.get_x(), rect.get_y()),
        Graphene.Point().init(rect.get_x() + rect.get_width(),
                              rect.get_y() + rect.get_height()), stops)
    snapshot.pop()


def append_ants(snapshot: Gtk.Snapshot, path: Gsk.Path | None, col: Gdk.RGBA, scale: float,
                travel_px: float) -> None:
    """A marching-ants stroke along ``path`` (source pixels), ``travel_px`` screen pixels on.

    Width and dashes are divided by ``scale``, so they stay the same on screen at any zoom.
    """
    if path is None:
        return
    stroke = Gsk.Stroke.new(max(0.6, ANT_WIDTH_PX / scale))
    stroke.set_dash([ANT_DASH_PX[0] / scale, ANT_DASH_PX[1] / scale])
    stroke.set_dash_offset(-travel_px / scale)
    snapshot.append_stroke(path, stroke, col)


def append_waves(snapshot: Gtk.Snapshot, waves: Sequence[tuple[float, float]],
                 centre: tuple[float, float], reach: float, scale: float) -> None:
    """The ripple's waves: white rings from ``centre`` out to ``reach`` source pixels."""
    for spread, alpha in waves:
        builder = Gsk.PathBuilder.new()
        builder.add_circle(Graphene.Point().init(*centre), _WAVE_START_PX + spread * reach)
        colour = Gdk.RGBA()
        colour.red = colour.green = colour.blue = 1.0
        colour.alpha = alpha
        width = Gsk.Stroke.new(max(1.0, _WAVE_WIDTH_PX / scale))
        snapshot.append_stroke(builder.to_path(), width, colour)


@dataclass(frozen=True)
class MaskLayer:
    """A mask to tint or glow: its texture, where it goes, and how the texture reads.

    The old page's mask PNGs are opaque greys (LUMINANCE); the new page's are A8 (ALPHA).
    """

    texture: Gdk.Texture
    rect: Graphene.Rect
    mode: Gsk.MaskMode = Gsk.MaskMode.ALPHA


def append_tint(snapshot: Gtk.Snapshot, mask: MaskLayer, col: Gdk.RGBA, alpha: float) -> None:
    """``col`` at ``alpha`` wherever ``mask`` is set."""
    snapshot.push_mask(mask.mode)
    snapshot.append_texture(mask.texture, mask.rect)
    snapshot.pop()
    snapshot.push_opacity(alpha)
    snapshot.append_color(col, mask.rect)
    snapshot.pop()
    snapshot.pop()


def append_glow(snapshot: Gtk.Snapshot, mask: MaskLayer, col: Gdk.RGBA, alpha: float,
                radius: float) -> None:
    """A soft blurred halo of ``col`` around ``mask``'s shape."""
    snapshot.push_blur(radius)
    append_tint(snapshot, mask, col, alpha)
    snapshot.pop()


@dataclass(frozen=True)
class Morph:
    """An outline tweening from one ring to the next; either end may be None.

    None at the start blooms the new ring out of its centre; None at the end
    collapses the old one into its centre.
    """

    start: Ring | None
    end: Ring | None
    start_colour: Gdk.RGBA
    end_colour: Gdk.RGBA
    start_centre: tuple[float, float] | None = None
    end_centre: tuple[float, float] | None = None

    def at(self, e: float) -> tuple[Ring, Gdk.RGBA] | None:
        """The ring and its colour ``e`` (0..1, eased) of the way through, or None."""
        a, b = self.start, self.end
        if a is not None and b is not None:
            ring = [(pa[0] + (pb[0] - pa[0]) * e, pa[1] + (pb[1] - pa[1]) * e)
                    for pa, pb in zip(a, b)]
            return ring, blend(self.start_colour, self.end_colour, e)
        if b is not None:
            cx, cy = self.end_centre or centre_of(b)
            ring = [(cx + (pb[0] - cx) * e, cy + (pb[1] - cy) * e) for pb in b]
            return ring, with_alpha(self.end_colour, e)
        if a is not None:
            cx, cy = self.start_centre or centre_of(a)
            ring = [(pa[0] + (cx - pa[0]) * e, pa[1] + (cy - pa[1]) * e) for pa in a]
            return ring, with_alpha(self.start_colour, 1.0 - e)
        return None
