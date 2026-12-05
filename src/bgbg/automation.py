"""A development-only automation server: tools drive and read the window through it.

Off unless the app starts with ``--automation-port=N``; tools/uidrive.py
starts test instances that way, each with its own application id and
folders. It listens on 127.0.0.1 only, and answers one JSON object per line
with one JSON object per line. Every handler runs on the GTK main thread;
the socket threads only wait for their answer.

What a client can ask (``{"op": NAME, ...}``; tools/uidrive.md has examples):

- ``hello``: who this is (pid, instance id, renderer, scale, window handle).
- ``tree`` and ``find``: widgets, their text, state and rectangles, in
  logical, client and screen pixels.
- ``state``: the page, the busy flags, the worker, and Segment's rows,
  finds, mode and markers. Its ``frame_us`` is when the last frame of any
  kind painted, on ``clock``'s clock: a frame after a change has laid the
  change out.
- ``idle``: wait until no request or job is out and nothing has painted for
  a while. Paints of a steady loop (Segment's marching ants, a breathing
  glow) don't count, here or in ``state``'s ``quiet_ms``: the canvas keeps
  them up for as long as a target is hovered or a draft is open.
- ``screenshot``: the window rendered from its own snapshot by its own
  renderer, so it works where a desktop capture sees black (the GPU path).
- ``activate``, ``action``, ``open``, ``goto``, ``close``: act without input
  events. ``goto`` answers with the ``clock_us`` it switched by.
- ``map``: image pixels on a canvas -> client and screen pixels.
- ``input``: Win32 mouse and keyboard messages posted to this window, paced
  on the main loop. Only this window gets them: the real cursor and the
  keyboard focus are left alone, so many instances run at once, on hidden
  desktops too.
- ``record_start`` / ``record_stop``: every painted frame, with its frame
  clock times, captured from inside GTK.

HACK: ``state`` and ``idle`` read the window's and the Segment page's
private attributes (``_jobs``, ``_worker_state``...), since adding public
accessors for a tool would grow the app for no user. A rename there breaks
``state``; its reply then names the missing attribute.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import logging
import math
import os
import queue
import socket
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast
from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib, GObject, Graphene, Gtk  # noqa: E402

if sys.platform == "win32":
    # Loaded before any surface exists: a surface wrapped first gets a class
    # without GdkWin32's methods, and get_handle() is then missing.
    gi.require_version("GdkWin32", "4.0")
    from gi.repository import GdkWin32  # noqa: E402

import rawpng  # noqa: E402
from viewer import MAX_ZOOM, MIN_ZOOM, ImageView  # noqa: E402

_log = logging.getLogger("bgbg.automation")

OPTION = "automation-port"
PROTOCOL = 1
# How long the socket thread waits for a handler: the longest a handler takes
# is its own timeout (``idle``, ``input``), and each caps that well below this.
_HANDLER_WAIT_S = 600.0
_IDLE_POLL_MS = 50
# How long an input reply waits after its last message: GTK handles it first.
_SETTLE_MS = 40
# An input event this close to when it's due is posted at once, not after a timer.
_EARLY_US = 2_000
# How long a screenshot waits for the next frame, when the window had none to give.
_SCREENSHOT_WAIT_MS = 3000
_MAX_IDLE_TIMEOUT_MS = 300_000
# A refined fringe pixel (state's "fringe") lies this far inside it, in image pixels, so a
# click zoomed in on it lands inside whatever the rounding.
_FRINGE_MARGIN_PX = 3

Reply = Callable[[dict[str, Any]], None]


class Visible(enum.Enum):
    """Which widgets ``tree`` and ``find`` look at."""

    MAPPED = "mapped"  # on screen now
    ANY = "any"  # hidden ones too


class Recording(enum.Enum):
    OFF = "off"
    ON = "on"


class Stroke(enum.Enum):
    """A key going down or coming up."""

    DOWN = "down"
    UP = "up"


class Capture(enum.Enum):
    """What a recording keeps of each painted frame."""

    PIXELS = "pixels"  # the frame as a PNG, and its times
    TIMES = "times"  # its times only: no capture cost added to the frame


class AutomationError(Exception):
    """A request the server can't carry out; its text goes back to the client."""


class Target(Protocol):
    """The app as the server sees it; tests give it a small window of their own."""

    @property
    def window(self) -> Gtk.Window: ...

    def state(self) -> dict[str, Any]: ...

    def busy(self) -> list[str]:
        """Why the app isn't idle yet, in words; empty when it is."""
        ...

    def steady(self) -> bool:
        """Whether the window's only motion is a steady loop, whose paints never stop."""
        ...

    def open(self, path: str) -> None: ...

    def goto(self, page: str) -> None: ...

    def view(self, name: str) -> ImageView:
        """A canvas, by its name."""
        ...


# ---------- command line ----------


def add_option(app: Gtk.Application) -> None:
    """Declare ``--automation-port=N`` on ``app``; read it with :func:`port_of`."""
    app.add_main_option(
        OPTION,
        0,
        GLib.OptionFlags.NONE,
        GLib.OptionArg.INT,
        "Serve the development automation protocol on 127.0.0.1:PORT",
        "PORT",
    )


def port_of(options: GLib.VariantDict) -> int | None:
    """The port ``--automation-port`` asked for, or None when it wasn't given."""
    value = options.lookup_value(OPTION, GLib.VariantType.new("i"))
    return None if value is None else value.get_int32()


# ---------- Win32 ----------


class _Win32:
    """The Win32 calls the server makes. Python ships no binding for them, so
    each constant is named as in its header, which is cited beside it."""

    # winuser.h, mouse and keyboard messages:
    # https://learn.microsoft.com/windows/win32/inputdev/mouse-input-notifications
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_CHAR = 0x0102
    WM_MOUSEMOVE = 0x0200
    WM_LBUTTONDOWN = 0x0201
    WM_LBUTTONUP = 0x0202
    WM_RBUTTONDOWN = 0x0204
    WM_RBUTTONUP = 0x0205
    WM_MBUTTONDOWN = 0x0207
    WM_MBUTTONUP = 0x0208
    WM_MOUSEWHEEL = 0x020A
    WM_MOUSELEAVE = 0x02A3
    # winuser.h, SetWindowLongPtrW's index of the window procedure.
    GWLP_WNDPROC = -4
    # winuser.h, the key-state flags in a mouse message's wParam.
    MK_LBUTTON = 0x0001
    MK_RBUTTON = 0x0002
    MK_SHIFT = 0x0004
    MK_CONTROL = 0x0008
    MK_MBUTTON = 0x0010
    WHEEL_DELTA = 120
    # winuser.h, MapVirtualKeyW's map type: a virtual key to its scan code.
    MAPVK_VK_TO_VSC = 0
    # winuser.h, the virtual-key codes the protocol names:
    # https://learn.microsoft.com/windows/win32/inputdev/virtual-key-codes
    VK_LBUTTON = 0x01
    VK_RBUTTON = 0x02
    VK_MBUTTON = 0x04
    VK_BACK = 0x08
    VK_TAB = 0x09
    VK_RETURN = 0x0D
    VK_SHIFT = 0x10
    VK_CONTROL = 0x11
    VK_MENU = 0x12
    VK_ESCAPE = 0x1B
    VK_SPACE = 0x20
    VK_PRIOR = 0x21
    VK_NEXT = 0x22
    VK_END = 0x23
    VK_HOME = 0x24
    VK_LEFT = 0x25
    VK_UP = 0x26
    VK_RIGHT = 0x27
    VK_DOWN = 0x28
    VK_DELETE = 0x2E
    VK_F1 = 0x70
    VK_LSHIFT = 0xA0
    VK_LCONTROL = 0xA2
    VK_LMENU = 0xA4
    # A key message's lParam (WM_KEYDOWN's documentation): bit 24 marks an
    # extended key, bit 30 the key's previous state, bit 31 a release.
    KF_EXTENDED_BIT = 1 << 24
    KF_REPEAT_BIT = 1 << 30
    KF_UP_BIT = 1 << 31
    # winnt.h: PAGE_READWRITE, for rewriting an import slot; and the PE layout:
    # IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_ORDINAL_FLAG64, a PE32+ optional header's magic.
    PAGE_READWRITE = 0x04
    IMAGE_DIRECTORY_ENTRY_IMPORT = 1
    IMAGE_ORDINAL_FLAG64 = 1 << 63
    IMAGE_NT_OPTIONAL_HDR64_MAGIC = 0x20B

    def __init__(self) -> None:
        import ctypes
        import ctypes.wintypes as wt

        self.ctypes, self.wt = ctypes, wt
        # hwnd -> (our procedure, GDK's): kept alive while the window lives.
        self._hooked: dict[int, tuple[Any, int]] = {}
        self._leaves_allowed: set[int] = set()
        # The posted pointer, in screen pixels, and the window it's over; None
        # until posted input moves it, and after a posted leave.
        self.pointer: tuple[int, int] | None = None
        self._pointer_hwnd = 0
        self._patched: tuple[Any, ...] | None = None
        # After the attributes above, so type checkers off Windows still see them.
        # Each method that calls Win32 asserts Windows too: type checkers read
        # that, and skip the rest off Windows, where ctypes has no WinDLL.
        assert sys.platform == "win32"
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        self.user32.PostMessageW.restype = wt.BOOL
        self.user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
        self.user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        self.user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
        self.user32.MapVirtualKeyW.restype = wt.UINT
        self.user32.VkKeyScanW.argtypes = [wt.WCHAR]
        self.user32.VkKeyScanW.restype = ctypes.c_short
        self.user32.GetKeyboardState.argtypes = [ctypes.c_char_p]
        self.user32.SetKeyboardState.argtypes = [ctypes.c_char_p]
        self.WNDPROC = ctypes.WINFUNCTYPE(wt.LPARAM, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        self.user32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
        self.user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        self.user32.CallWindowProcW.argtypes = [
            ctypes.c_void_p,
            wt.HWND,
            wt.UINT,
            wt.WPARAM,
            wt.LPARAM,
        ]
        self.user32.CallWindowProcW.restype = wt.LPARAM

    def keep_pointer_inside(self, hwnd: int) -> None:
        """HACK: drop the WM_MOUSELEAVE Windows sends ``hwnd`` because the real cursor
        isn't there. (The real fix, here and below, is an input API in GTK: GTK 4 has
        none on Windows.)

        GDK asks for one (TrackMouseEvent) on every mouse move, and Windows
        answers at once when the real cursor is elsewhere, which it always is
        for posted input: GTK then saw every posted move leave again within
        2 ms, so a press reached no widget and buttons never clicked. Only a
        leave posted on purpose (the ``leave`` event) gets through.
        """
        assert sys.platform == "win32"
        if hwnd in self._hooked:
            return

        def procedure(window: int, message: int, wparam: int, lparam: int) -> int:
            if message == self.WM_MOUSELEAVE:
                if window not in self._leaves_allowed:
                    return 0
                self._leaves_allowed.discard(window)
            return self.user32.CallWindowProcW(original, window, message, wparam, lparam)

        callback = self.WNDPROC(procedure)
        original = self.user32.SetWindowLongPtrW(
            hwnd, self.GWLP_WNDPROC, self.ctypes.cast(callback, self.ctypes.c_void_p)
        )
        if not original:
            raise AutomationError(
                f"SetWindowLongPtrW failed: Win32 error {self.ctypes.get_last_error()}"
            )
        self._hooked[hwnd] = (callback, original)

    def post_leave(self, hwnd: int) -> None:
        self._leaves_allowed.add(hwnd)
        self.pointer = None
        self.post(hwnd, self.WM_MOUSELEAVE, 0, 0)

    def follow_posted_pointer(self, module: str = "libgtk-4-1.dll") -> None:
        """HACK: make GDK's cursor queries answer with the posted pointer.

        GDK's window procedure stamps each message with GetMessagePos(), and
        asks GetCursorPos() and WindowFromPoint() where the pointer is when a
        grab ends. For a posted message those answer with the real cursor,
        which is elsewhere: GTK saw the pointer leave after every posted
        click, and the next press on the same spot reached no widget. This
        rewrites those three entries in GTK's import table, in this process
        only, to answer with ``pointer`` while posted input has set it.
        """
        assert sys.platform == "win32"
        if self._patched is not None:
            return
        ctypes, wt = self.ctypes, self.wt
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        kernel32.VirtualProtect.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
        ]
        base = kernel32.GetModuleHandleW(module)
        if not base:
            raise AutomationError(f"{module} isn't loaded")
        slots = _import_slots(ctypes, base, "user32.dll", self)
        GetCursorPos = ctypes.WINFUNCTYPE(wt.BOOL, ctypes.POINTER(wt.POINT))
        WindowFromPoint = ctypes.WINFUNCTYPE(wt.HWND, wt.POINT)
        GetMessagePos = ctypes.WINFUNCTYPE(wt.DWORD)
        real_cursor = GetCursorPos(self._read_slot(slots["GetCursorPos"]))
        real_from_point = WindowFromPoint(self._read_slot(slots["WindowFromPoint"]))
        real_message_pos = GetMessagePos(self._read_slot(slots["GetMessagePos"]))

        def message_pos() -> int:
            if self.pointer is None:
                return real_message_pos()
            x, y = self.pointer
            return ((y & 0xFFFF) << 16) | (x & 0xFFFF)  # as MAKELONG(x, y)

        def cursor(point: Any) -> int:
            if self.pointer is None:
                return real_cursor(point)
            point[0].x, point[0].y = self.pointer
            return 1

        def from_point(point: Any) -> int:
            at_pointer = self.pointer is not None and (point.x, point.y) == self.pointer
            if at_pointer and self._pointer_hwnd:
                return self._pointer_hwnd
            return real_from_point(point) or 0

        replacements = {
            "GetCursorPos": GetCursorPos(cursor),
            "WindowFromPoint": WindowFromPoint(from_point),
            "GetMessagePos": GetMessagePos(message_pos),
        }
        for name, function in replacements.items():
            slot = slots[name]
            old = wt.DWORD()
            if not kernel32.VirtualProtect(slot, 8, self.PAGE_READWRITE, ctypes.byref(old)):
                raise AutomationError(f"VirtualProtect: Win32 error {ctypes.get_last_error()}")
            ctypes.c_void_p.from_address(slot).value = ctypes.cast(function, ctypes.c_void_p).value
            kernel32.VirtualProtect(slot, 8, old.value, ctypes.byref(old))
        self._patched = (replacements, real_cursor, real_from_point, real_message_pos)

    def place_pointer(self, hwnd: int, x: float, y: float) -> None:
        self.pointer = self.to_screen(hwnd, x, y)
        self._pointer_hwnd = hwnd

    def _read_slot(self, slot: int) -> int:
        return self.ctypes.c_void_p.from_address(slot).value

    # The timer period, in ms, while posted input runs: Windows' default tick is
    # 15.6 ms, coarser than the 16 ms between a drag's moves.
    TIMER_PERIOD_MS = 1

    def fine_timers(self) -> None:
        """timeBeginPeriod while input runs, so its timers fire on time; one call
        each, as Windows counts them, matched by coarse_timers."""
        assert sys.platform == "win32"
        self.ctypes.WinDLL("winmm").timeBeginPeriod(self.TIMER_PERIOD_MS)

    def coarse_timers(self) -> None:
        assert sys.platform == "win32"
        self.ctypes.WinDLL("winmm").timeEndPeriod(self.TIMER_PERIOD_MS)

    def post(self, hwnd: int, message: int, wparam: int, lparam: int) -> None:
        assert sys.platform == "win32"
        if not self.user32.PostMessageW(hwnd, message, wparam, lparam):
            raise AutomationError(
                f"PostMessageW failed: Win32 error {self.ctypes.get_last_error()}"
            )

    def to_screen(self, hwnd: int, x: float, y: float) -> tuple[int, int]:
        assert sys.platform == "win32"
        point = self.wt.POINT(int(round(x)), int(round(y)))
        self.user32.ClientToScreen(hwnd, self.ctypes.byref(point))
        return point.x, point.y

    def client_size(self, hwnd: int) -> tuple[int, int]:
        assert sys.platform == "win32"
        rect = self.wt.RECT()
        self.user32.GetClientRect(hwnd, self.ctypes.byref(rect))
        return rect.right - rect.left, rect.bottom - rect.top

    def scan_code(self, vk: int) -> int:
        assert sys.platform == "win32"
        return self.user32.MapVirtualKeyW(vk, self.MAPVK_VK_TO_VSC)

    def key_for(self, char: str) -> int | None:
        """The virtual key that types ``char`` on the keyboard layout in use; None
        when the layout has none."""
        assert sys.platform == "win32"
        found = self.user32.VkKeyScanW(char)
        if found == -1:
            return None
        return found & 0xFF  # the low byte is the key; the high one, the shift it needs

    def set_keys_down(self, keys: set[int]) -> None:
        """HACK: make this thread's key state say ``keys`` are held: modifiers and
        mouse buttons both, and no other of them.

        GDK reads modifiers, and the buttons for the motion it makes up itself
        (after a cursor change, say), from the key state of the thread that
        takes the message; a posted message doesn't change it. Without the
        button there, GTK took a made-up motion during a press for the button
        coming up, and cancelled the click.
        """
        assert sys.platform == "win32"
        state = self.ctypes.create_string_buffer(256)
        self.user32.GetKeyboardState(state)
        raw = bytearray(state.raw)
        for vk in (
            self.VK_SHIFT,
            self.VK_CONTROL,
            self.VK_MENU,
            self.VK_LSHIFT,
            self.VK_LCONTROL,
            self.VK_LMENU,
            self.VK_LBUTTON,
            self.VK_RBUTTON,
            self.VK_MBUTTON,
        ):
            raw[vk] = 0
        for vk in keys:
            raw[vk] = 0x80  # the high bit: down (GetKeyboardState's documentation)
        self.user32.SetKeyboardState(bytes(raw))


def _import_slots(ctypes: Any, base: int, dll: str, w: _Win32) -> dict[str, int]:
    """The addresses of a loaded module's import-table slots for ``dll``'s functions, by name."""

    def u16(at: int) -> int:
        return ctypes.c_uint16.from_address(at).value

    def u32(at: int) -> int:
        return ctypes.c_uint32.from_address(at).value

    def u64(at: int) -> int:
        return ctypes.c_uint64.from_address(at).value

    pe = base + u32(base + 0x3C)  # IMAGE_DOS_HEADER.e_lfanew
    optional = pe + 24  # after the signature and file header
    if u16(optional) != w.IMAGE_NT_OPTIONAL_HDR64_MAGIC:
        raise AutomationError("not a 64-bit module")
    directory = optional + 112 + 8 * w.IMAGE_DIRECTORY_ENTRY_IMPORT  # DataDirectory[1]
    descriptor = base + u32(directory)
    slots: dict[str, int] = {}
    while u32(descriptor + 12):  # IMAGE_IMPORT_DESCRIPTOR.Name
        name = ctypes.string_at(base + u32(descriptor + 12)).decode().lower()
        if name == dll:
            names = base + u32(descriptor)  # OriginalFirstThunk
            thunks = base + u32(descriptor + 16)  # FirstThunk: the slots the code calls through
            i = 0
            while u64(names + 8 * i):
                entry = u64(names + 8 * i)
                if not entry & w.IMAGE_ORDINAL_FLAG64:
                    function = ctypes.string_at(base + entry + 2).decode()  # past the hint
                    slots[function] = thunks + 8 * i
                i += 1
        descriptor += 20
    return slots


_win32: _Win32 | None = None


def _w32() -> _Win32:
    global _win32
    if sys.platform != "win32":
        raise AutomationError("input is posted as Win32 messages: Windows only")
    if _win32 is None:
        _win32 = _Win32()
    return _win32


def _hwnd_of(native: Gtk.Native) -> int | None:
    if sys.platform != "win32":
        return None
    surface = native.get_surface()
    if surface is None:
        return None
    # A cast, not isinstance: every surface here is GDK's Win32 one, but one
    # wrapped before GdkWin32 loaded has a plain Gdk.Surface class (see above).
    return int(GdkWin32.Win32Surface.get_handle(cast(GdkWin32.Win32Surface, surface)))


# Key names the protocol takes -> virtual keys. Letters and digits are their own codes.
_KEYS = {
    "BackSpace": _Win32.VK_BACK,
    "Tab": _Win32.VK_TAB,
    "Return": _Win32.VK_RETURN,
    "Enter": _Win32.VK_RETURN,
    "Escape": _Win32.VK_ESCAPE,
    "space": _Win32.VK_SPACE,
    "Page_Up": _Win32.VK_PRIOR,
    "Page_Down": _Win32.VK_NEXT,
    "End": _Win32.VK_END,
    "Home": _Win32.VK_HOME,
    "Left": _Win32.VK_LEFT,
    "Up": _Win32.VK_UP,
    "Right": _Win32.VK_RIGHT,
    "Down": _Win32.VK_DOWN,
    "Delete": _Win32.VK_DELETE,
    "Shift": _Win32.VK_SHIFT,
    "Control": _Win32.VK_CONTROL,
    "Alt": _Win32.VK_MENU,
    **{f"F{n}": _Win32.VK_F1 + n - 1 for n in range(1, 13)},
}
_EXTENDED = {
    _Win32.VK_PRIOR,
    _Win32.VK_NEXT,
    _Win32.VK_END,
    _Win32.VK_HOME,
    _Win32.VK_LEFT,
    _Win32.VK_UP,
    _Win32.VK_RIGHT,
    _Win32.VK_DOWN,
    _Win32.VK_DELETE,
}
# Modifier names -> (the virtual key held, the mouse message's MK_ flag or 0).
_MODIFIERS = {
    "shift": (_Win32.VK_SHIFT, _Win32.MK_SHIFT),
    "ctrl": (_Win32.VK_CONTROL, _Win32.MK_CONTROL),
    "alt": (_Win32.VK_MENU, 0),
}
# Button names -> (down message, up message, MK_ flag, virtual key).
_BUTTONS = {
    "left": (_Win32.WM_LBUTTONDOWN, _Win32.WM_LBUTTONUP, _Win32.MK_LBUTTON, _Win32.VK_LBUTTON),
    "right": (_Win32.WM_RBUTTONDOWN, _Win32.WM_RBUTTONUP, _Win32.MK_RBUTTON, _Win32.VK_RBUTTON),
    "middle": (_Win32.WM_MBUTTONDOWN, _Win32.WM_MBUTTONUP, _Win32.MK_MBUTTON, _Win32.VK_MBUTTON),
}


# Key names for characters whose key moves with the keyboard layout (ABNT2 has "\"
# beside the left Shift, US above Enter): found through the layout in use.
_LAYOUT_KEYS = {"backslash": "\\"}


def virtual_key(name: str) -> int:
    """The virtual-key code for a key name: a _KEYS or _LAYOUT_KEYS name, a letter or a digit."""
    if name in _KEYS:
        return _KEYS[name]
    if name in _LAYOUT_KEYS:
        found = _w32().key_for(_LAYOUT_KEYS[name])
        if found is None:
            raise AutomationError(f"this keyboard layout has no key for {name!r}")
        return found
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper())  # VK_A..VK_Z and VK_0..VK_9 are their ASCII codes
    raise AutomationError(
        f"unknown key {name!r}; known: {', '.join(sorted(_KEYS))}, "
        f"{', '.join(sorted(_LAYOUT_KEYS))}, letters and digits"
    )


def _point_lparam(x: float, y: float) -> int:
    """MAKELPARAM(x, y), each a signed 16-bit coordinate."""
    return ((int(round(y)) & 0xFFFF) << 16) | (int(round(x)) & 0xFFFF)


# ---------- geometry ----------


@dataclass(frozen=True)
class Frame:
    """How one native surface's logical pixels map to its window's client pixels."""

    hwnd: int | None
    origin: tuple[float, float]  # the widget tree's origin in the surface (CSD shadow)
    scale: float  # client pixels per logical pixel

    def to_client(self, x: float, y: float) -> tuple[float, float]:
        return (x + self.origin[0]) * self.scale, (y + self.origin[1]) * self.scale

    def to_logical(self, x: float, y: float) -> tuple[float, float]:
        return x / self.scale - self.origin[0], y / self.scale - self.origin[1]


def frame_of(native: Gtk.Native) -> Frame:
    origin = native.get_surface_transform()
    hwnd = _hwnd_of(native)
    surface = native.get_surface()
    scale = float(surface.get_scale()) if surface is not None else 1.0
    if hwnd is not None and surface is not None and surface.get_width() > 0:
        width, _height = _w32().client_size(hwnd)
        if width > 0:
            scale = width / surface.get_width()
    return Frame(hwnd, (float(origin[0]), float(origin[1])), scale)


def _rects(widget: Gtk.Widget) -> dict[str, Any] | None:
    """``widget``'s bounds: logical (in its native), client and screen pixels."""
    native = widget.get_native()
    # A native is always a widget too (GtkNative requires GtkWidget); the stubs don't say so.
    if native is None or not isinstance(native, Gtk.Widget):
        return None
    ok, bounds = widget.compute_bounds(native)
    if not ok:
        return None
    x, y = bounds.get_x(), bounds.get_y()
    w, h = bounds.get_width(), bounds.get_height()
    frame = frame_of(native)
    cx, cy = frame.to_client(x, y)
    out: dict[str, Any] = {
        "logical": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
        "client": [round(cx), round(cy), round(w * frame.scale), round(h * frame.scale)],
        "hwnd": frame.hwnd,
    }
    if frame.hwnd is not None:
        sx, sy = _w32().to_screen(frame.hwnd, cx, cy)
        out["screen"] = [sx, sy, out["client"][2], out["client"][3]]
    return out


# ---------- widgets ----------

_TEXT_PROPS = (
    "label",
    "title",
    "subtitle",
    "text",
    "tooltip-text",
    "icon-name",
    "placeholder-text",
)
_STATE_PROPS = (
    "active",
    "selected",
    "value",
    "visible-child-name",
    "show-sidebar",
    "collapsed",
    "revealed",
)


def _has_property(obj: GObject.Object, name: str) -> bool:
    """Whether ``obj`` has a property called ``name``.

    PyGObject offers GObjectClass's find_property on every object, as a class
    method; pygobject-stubs types it only on GObject.ObjectClass, hence the cast.
    """
    return cast(Any, obj).find_property(name) is not None


def _props(widget: Gtk.Widget, names: tuple[str, ...]) -> dict[str, Any]:
    out = {}
    for name in names:
        if not _has_property(widget, name):
            continue
        value = widget.get_property(name)
        if value is None or value == "":
            continue
        if isinstance(value, (bool, int, float, str)):
            out[name.replace("-", "_")] = value
    return out


def describe(widget: Gtk.Widget, path: str) -> dict[str, Any]:
    node: dict[str, Any] = {
        "type": type(widget).__name__,
        "gtype": widget.__gtype__.name,
        "css": widget.get_css_name(),
        "path": path,
    }
    name = widget.get_name()
    if name and name != widget.__gtype__.name:
        node["name"] = name
    classes = widget.get_css_classes()
    if classes:
        node["classes"] = list(classes)
    node.update(_props(widget, _TEXT_PROPS))
    node.update(_props(widget, _STATE_PROPS))
    node["visible"] = widget.get_visible()
    node["mapped"] = widget.get_mapped()
    node["sensitive"] = widget.is_sensitive()
    if widget.has_focus():
        node["focus"] = True
    rects = _rects(widget) if widget.get_mapped() else None
    if rects is not None:
        node.update(rects)
    return node


def _children(widget: Gtk.Widget) -> list[Gtk.Widget]:
    out = []
    child = widget.get_first_child()
    while child is not None:
        out.append(child)
        child = child.get_next_sibling()
    return out


def _walk(widget: Gtk.Widget, path: str, visible: Visible):
    """Every widget under ``widget`` with its path, depth first, in drawing order."""
    yield widget, path
    counts: dict[str, int] = {}
    for child in _children(widget):
        if visible is Visible.MAPPED and not child.get_mapped():
            continue
        kind = child.__gtype__.name
        counts[kind] = counts.get(kind, 0) + 1
        yield from _walk(child, f"{path}/{kind}[{counts[kind] - 1}]", visible)


def tree(widget: Gtk.Widget, visible: Visible, depth: int) -> dict[str, Any]:
    def build(w: Gtk.Widget, path: str, left: int) -> dict[str, Any]:
        node = describe(w, path)
        if left == 0:
            return node
        kids = []
        counts: dict[str, int] = {}
        for child in _children(w):
            if visible is Visible.MAPPED and not child.get_mapped():
                continue
            kind = child.__gtype__.name
            counts[kind] = counts.get(kind, 0) + 1
            kids.append(build(child, f"{path}/{kind}[{counts[kind] - 1}]", left - 1))
        if kids:
            node["children"] = kids
        return node

    return build(widget, widget.__gtype__.name, depth)


def _matches(widget: Gtk.Widget, path: str, selector: dict[str, Any]) -> bool:
    for key, wanted in selector.items():
        if key in ("index", "visible"):
            continue
        if key == "path":
            if path != wanted:
                return False
        elif key == "type":
            if wanted not in (type(widget).__name__, widget.__gtype__.name):
                return False
        elif key == "name":
            if widget.get_name() != wanted:
                return False
        elif key == "class":
            if not widget.has_css_class(wanted):
                return False
        elif key in ("text", "contains"):
            texts = [v for v in _props(widget, _TEXT_PROPS).values() if isinstance(v, str)]
            if key == "text" and wanted not in texts:
                return False
            if key == "contains" and not any(wanted.lower() in t.lower() for t in texts):
                return False
        else:
            prop = key.replace("_", "-")
            if not _has_property(widget, prop) or widget.get_property(prop) != wanted:
                return False
    return True


def find(root: Gtk.Widget, selector: dict[str, Any]) -> list[tuple[Gtk.Widget, str]]:
    """Widgets under ``root`` that ``selector`` names.

    A selector holds any of: ``text`` (an exact label, title, subtitle,
    tooltip or icon name), ``contains`` (part of one, any case), ``type``,
    ``name``, ``class`` (a CSS class), ``path`` (as ``tree`` prints it), or
    any property by name (``"active": true``). ``visible: "any"`` looks at
    unmapped widgets too.
    """
    visible = Visible(selector.get("visible", Visible.MAPPED.value))
    return [
        (w, p) for w, p in _walk(root, root.__gtype__.name, visible) if _matches(w, p, selector)
    ]


def one(root: Gtk.Widget, selector: dict[str, Any]) -> tuple[Gtk.Widget, str]:
    found = find(root, selector)
    index = int(selector.get("index", 0))
    if not found:
        raise AutomationError(f"no widget matches {json.dumps(selector)}")
    if index >= len(found):
        raise AutomationError(
            f"{len(found)} widgets match {json.dumps(selector)}; index {index} is past them"
        )
    return found[index]


def activate(widget: Gtk.Widget, params: dict[str, Any]) -> str:
    """Do what a click or a choice on ``widget`` does, without input events; say what."""
    if "select" in params and _has_property(widget, "selected"):
        choice = params["select"]
        if isinstance(choice, str):
            model = widget.get_property("model")
            names = [_item_text(model.get_item(i)) for i in range(model.get_n_items())]
            if choice not in names:
                raise AutomationError(f"{choice!r} isn't one of {names}")
            choice = names.index(choice)
        widget.set_property("selected", int(choice))
        return f"selected {choice}"
    # pygobject-stubs types GTK's interfaces as Protocols, which isinstance can't
    # take; PyGObject's interface classes can. Here and in _popup_offset.
    if "text" in params and isinstance(widget, Gtk.Editable):  # pyright: ignore[reportArgumentType]
        widget.set_text(params["text"])
        return "text set"
    if isinstance(widget, Gtk.MenuButton):
        widget.popup()
        return "popped up"
    # Switches, switch rows and check or toggle buttons flip; a plain button has
    # no "active" and is clicked below.
    toggles = isinstance(widget, (Gtk.ToggleButton, Gtk.CheckButton)) or (
        _has_property(widget, "active") and not isinstance(widget, Gtk.Button)
    )
    if toggles:
        wanted = params.get("active", not widget.get_property("active"))
        widget.set_property("active", bool(wanted))
        return f"active={bool(wanted)}"
    if widget.activate():
        return "activated"
    raise AutomationError(f"{widget.__gtype__.name} has no activate action: click it instead")


def _item_text(item: GObject.Object) -> str:
    for prop in ("string", "title", "label", "name"):
        if _has_property(item, prop):
            return str(item.get_property(prop))
    return str(item)


def region_at(window: Gtk.Window, frame: Frame, at: tuple[float, float]) -> list[int] | None:
    """Where a frame should change for input at client pixel ``at``: the client
    rectangle of the widget there, or of its parent for a label or icon (a button's)."""
    widget = window.pick(*frame.to_logical(*at), Gtk.PickFlags.DEFAULT)
    while isinstance(widget, (Gtk.Label, Gtk.Image)):
        widget = widget.get_parent()
    if widget is None or widget is window:
        return None
    rects = _rects(widget)
    return None if rects is None else rects["client"]


# ---------- capture ----------


def _popup_offset(surface: Gdk.Surface | None, top: Gdk.Surface) -> tuple[float, float] | None:
    """Where a popup surface sits in ``top``'s logical pixels, through any popups
    between them (a submenu's), or None when it isn't one of ``top``'s."""
    x = y = 0.0
    while surface is not None and surface != top:
        if not isinstance(surface, Gdk.Popup):  # pyright: ignore[reportArgumentType]
            return None
        x += surface.get_position_x()
        y += surface.get_position_y()
        surface = surface.get_parent()
    return (x, y) if surface == top else None


def _draw_popovers(window: Gtk.Window, snapshot: Gtk.Snapshot) -> None:
    """Draw each open popover (a menu, a dropdown's list) and tooltip where it sits over
    the window.

    A popover is a surface of its own, so the window's paintable never holds
    it, and captures showed menus as if they were closed. A tooltip is one too.
    """
    top = window.get_surface()
    if top is None:  # not realized: no popover can be open
        return
    window_origin = window.get_surface_transform()
    for widget, _path in _walk(window, "", Visible.MAPPED):
        # GtkTooltipWindow isn't in GTK's API: its CSS name says what it is.
        if not (isinstance(widget, Gtk.Popover) or widget.get_css_name() == "tooltip"):
            continue
        native = widget.get_native()  # a popup is a native: itself
        if native is None:
            continue
        offset = _popup_offset(native.get_surface(), top)
        if offset is None:
            continue
        origin = native.get_surface_transform()
        # The paintable draws the widget's bounds, which reach past it for a CSS shadow
        # (a tooltip's starts 11 px left of it): drawn at the widget's own size, it was squeezed.
        paintable = Gtk.WidgetPaintable.new(widget)
        _found, bounds = widget.compute_bounds(widget)
        snapshot.save()
        snapshot.translate(
            Graphene.Point().init(
                offset[0] + origin[0] - window_origin[0] + bounds.get_x(),
                offset[1] + origin[1] - window_origin[1] + bounds.get_y(),
            )
        )
        paintable.snapshot(
            snapshot, paintable.get_intrinsic_width(), paintable.get_intrinsic_height()
        )
        snapshot.restore()


def render(window: Gtk.Window, shrink: float = 1.0) -> tuple[rawpng.Image, Frame]:
    """The window as its renderer draws it now, open popovers included, as RGB:
    one pixel per client pixel, times ``shrink`` (a recording draws smaller
    frames, which cost less)."""
    frame = frame_of(window)
    width, height = window.get_width(), window.get_height()
    if width <= 0 or height <= 0:
        raise AutomationError("the window isn't laid out yet")
    scale = frame.scale * shrink
    snapshot = Gtk.Snapshot.new()
    snapshot.scale(scale, scale)
    Gtk.WidgetPaintable.new(window).snapshot(snapshot, width, height)
    _draw_popovers(window, snapshot)
    node = snapshot.to_node()
    if node is None:
        raise AutomationError("the window drew nothing")
    out_w, out_h = round(width * scale), round(height * scale)
    bounds = Graphene.Rect().init(0, 0, out_w, out_h)
    renderer = window.get_renderer()
    if renderer is None:
        raise AutomationError("the window has no renderer: it isn't realized")
    texture = renderer.render_texture(node, bounds)
    downloader = Gdk.TextureDownloader.new(texture)
    downloader.set_format(Gdk.MemoryFormat.R8G8B8)
    data, stride = downloader.download_bytes()
    pixels = data.get_data()
    return rawpng.from_rows(
        texture.get_width(), texture.get_height(), rawpng.Layout.RGB, pixels, stride
    ), frame


@dataclass
class _Recorder:
    """Every frame the window paints, while recording: its times, and its pixels."""

    window: Gtk.Window
    folder: Path
    capture: Capture
    every: int
    shrink: float
    frames: list[dict[str, Any]] = field(default_factory=list)
    _handler: int = 0
    _clock: Gdk.FrameClock | None = None
    _queue: queue.Queue = field(default_factory=queue.Queue)
    _writer: threading.Thread | None = None
    _painted: int = 0
    _started_us: int = 0

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._clock = self.window.get_frame_clock()
        if self._clock is None:
            raise AutomationError("the window has no frame clock: it isn't shown")
        self._started_us = GLib.get_monotonic_time()
        self._writer = threading.Thread(target=self._write, daemon=True, name="automation-frames")
        self._writer.start()
        self._handler = self._clock.connect("after-paint", self._on_paint)
        # One frame now, so the recording starts with what's on screen.
        self.window.queue_draw()

    def _on_paint(self, clock: Gdk.FrameClock) -> None:
        self._painted += 1
        if (self._painted - 1) % self.every:
            return
        painted_us = GLib.get_monotonic_time()
        entry: dict[str, Any] = {
            "index": len(self.frames),
            "counter": clock.get_frame_counter(),
            "frame_us": clock.get_frame_time(),
            "painted_us": painted_us,
        }
        if self.capture is Capture.PIXELS:
            try:
                image, _frame = render(self.window, self.shrink)
            except AutomationError as e:
                entry["error"] = str(e)
            else:
                name = f"{len(self.frames):06d}.png"
                entry["file"] = f"frames/{name}"
                self._queue.put((self.folder / name, image))
            entry["capture_us"] = GLib.get_monotonic_time() - painted_us
        self.frames.append(entry)

    def _write(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, image = item
            rawpng.write(path, image)

    def stop(self) -> dict[str, Any]:
        if self._clock is not None and self._handler:
            self._clock.disconnect(self._handler)
        self._handler = 0
        self._queue.put(None)
        if self._writer is not None:
            self._writer.join(timeout=120)
        refresh = None
        if self._clock is not None:
            refresh = self._clock.get_refresh_info(0)[0]
        return {
            "frames": self.frames,
            "started_us": self._started_us,
            "stopped_us": GLib.get_monotonic_time(),
            "refresh_interval_us": refresh,
            "renderer": type(self.window.get_renderer()).__name__,
            "capture": self.capture.value,
            "every": self.every,
            "shrink": self.shrink,
        }


# ---------- input ----------


@dataclass
class _InputRun:
    """One ``input`` request's events, posted one at a time from the main loop."""

    server: Server
    events: list[dict[str, Any]]
    reply: Reply
    hwnd: int
    frame: Frame
    log: list[dict[str, Any]] = field(default_factory=list)
    buttons: set[str] = field(default_factory=set)
    modifiers: set[str] = field(default_factory=set)
    at: tuple[float, float] = (0.0, 0.0)
    index: int = 0
    seen: list[dict[str, Any]] = field(default_factory=list)
    due_us: int = 0  # when the next event is due, on the main loop's clock
    _watch: Gtk.EventControllerLegacy | None = None

    def start(self) -> None:
        w = _w32()
        w.keep_pointer_inside(self.hwnd)
        w.follow_posted_pointer()
        # What GTK made of the messages: each press, release and key, and the
        # widget it landed on, so a lost click shows where it went.
        self._watch = Gtk.EventControllerLegacy()
        self._watch.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        self._watch.connect("event", self._saw)
        self.server.target.window.add_controller(self._watch)
        w.fine_timers()
        self.due_us = GLib.get_monotonic_time()
        GLib.idle_add(self._step, priority=GLib.PRIORITY_DEFAULT)

    _WATCHED = {
        Gdk.EventType.BUTTON_PRESS,
        Gdk.EventType.BUTTON_RELEASE,
        Gdk.EventType.KEY_PRESS,
        Gdk.EventType.KEY_RELEASE,
        Gdk.EventType.SCROLL,
    }

    def _saw(self, controller: Gtk.EventControllerLegacy, event: Gdk.Event | None) -> bool:
        event = event or controller.get_current_event()
        if event is None or event.get_event_type() not in self._WATCHED:
            return False
        entry: dict[str, Any] = {
            "t_us": GLib.get_monotonic_time(),
            "type": event.get_event_type().value_nick,
        }
        ok, x, y = event.get_position()
        if ok:
            window = self.server.target.window
            native_x, native_y = window.get_surface_transform()
            widget = window.pick(x - native_x, y - native_y, Gtk.PickFlags.DEFAULT)
            entry["widget"] = widget.__gtype__.name if widget is not None else None
        entry["state"] = int(event.get_modifier_state())
        self.seen.append(entry)
        return False

    def _finish(self, answer: dict[str, Any]) -> None:
        """Reply once GTK has had a moment for the last messages posted."""

        def done() -> bool:
            _w32().coarse_timers()
            if self._watch is not None:
                self.server.target.window.remove_controller(self._watch)
                self._watch = None
            self.reply({**answer, "log": self.log, "seen": self.seen})
            return False

        GLib.timeout_add(_SETTLE_MS, done, priority=GLib.PRIORITY_DEFAULT)

    def _mk(self) -> int:
        flags = 0
        for button in self.buttons:
            flags |= _BUTTONS[button][2]
        for modifier in self.modifiers:
            flags |= _MODIFIERS[modifier][1]
        return flags

    def _region(self) -> list[int] | None:
        return region_at(self.server.target.window, self.frame, self.at)

    def _key(self, vk: int, stroke: Stroke) -> None:
        w = _w32()
        lparam = 1 | (w.scan_code(vk) << 16)
        if vk in _EXTENDED:
            lparam |= w.KF_EXTENDED_BIT
        if stroke is Stroke.UP:
            lparam |= w.KF_REPEAT_BIT | w.KF_UP_BIT
        w.post(self.hwnd, w.WM_KEYUP if stroke is Stroke.UP else w.WM_KEYDOWN, vk, lparam)

    def _hold(self, modifiers: set[str]) -> None:
        for name in sorted(self.modifiers - modifiers):
            self._key(_MODIFIERS[name][0], Stroke.UP)
        for name in sorted(modifiers - self.modifiers):
            self._key(_MODIFIERS[name][0], Stroke.DOWN)
        self.modifiers = set(modifiers)
        self._sync_keys()

    def _sync_keys(self) -> None:
        """The thread's key state: the modifiers and buttons held now."""
        _w32().set_keys_down(
            {_MODIFIERS[name][0] for name in self.modifiers}
            | {_BUTTONS[button][3] for button in self.buttons}
        )

    def _post(self, event: dict[str, Any]) -> int:
        """Post one event; return how long to wait before the next, in ms."""
        w = _w32()
        if "at" in event:
            self.at = (float(event["at"][0]), float(event["at"][1]))
            w.place_pointer(self.hwnd, *self.at)
        kind = event.get("kind")
        if kind == "wait":
            return int(event.get("ms", 0))
        if kind == "mods":
            unknown = set(event.get("held", [])) - set(_MODIFIERS)
            if unknown:
                raise AutomationError(f"unknown modifiers {sorted(unknown)}")
            self._hold(set(event.get("held", [])))
        elif kind == "move":
            w.post(self.hwnd, w.WM_MOUSEMOVE, self._mk(), _point_lparam(*self.at))
        elif kind == "leave":
            w.post_leave(self.hwnd)
        elif kind in ("down", "up"):
            button = event.get("button", "left")
            if button not in _BUTTONS:
                raise AutomationError(f"unknown button {button!r}")
            down, up, _flag, _vk = _BUTTONS[button]
            if kind == "down":
                self.buttons.add(button)
                self._sync_keys()
                w.post(self.hwnd, down, self._mk(), _point_lparam(*self.at))
            else:
                self.buttons.discard(button)
                w.post(self.hwnd, up, self._mk(), _point_lparam(*self.at))
                self._sync_keys()
        elif kind == "wheel":
            # One WM_MOUSEWHEEL a notch, as a wheel sends them: GTK makes one
            # scroll event of each, and Segment zooms a step per event. Positive
            # notches turn the wheel away from the user (up, zooming in). The
            # delta is in wParam's high word; lParam holds screen coordinates.
            notches = float(event.get("notches", 1))
            whole = int(abs(notches))
            steps = [math.copysign(1.0, notches)] * whole
            if abs(notches) > whole:
                steps.append(notches - math.copysign(whole, notches))
            sx, sy = w.to_screen(self.hwnd, *self.at)
            for step in steps:
                delta = int(round(step * w.WHEEL_DELTA))
                w.post(
                    self.hwnd,
                    w.WM_MOUSEWHEEL,
                    ((delta & 0xFFFF) << 16) | self._mk(),
                    _point_lparam(sx, sy),
                )
        elif kind == "key":
            vk = virtual_key(event["key"])
            action = event.get("action", "press")
            if action in ("press", "down"):
                self._key(vk, Stroke.DOWN)
            if action in ("press", "up"):
                self._key(vk, Stroke.UP)
        elif kind == "text":
            for ch in event["text"]:
                w.post(self.hwnd, w.WM_CHAR, ord(ch), 1)
        else:
            raise AutomationError(f"unknown input event {event!r}")
        entry = {
            "index": self.index,
            "t_us": GLib.get_monotonic_time(),
            "event": event,
            "client": [round(self.at[0]), round(self.at[1])],
        }
        if kind in ("move", "down", "up", "wheel"):
            entry["region"] = self._region()
        self.log.append(entry)
        return int(event.get("after_ms", 0))

    def _step(self) -> bool:
        try:
            while self.index < len(self.events):
                # Paced against the clock, not by sleeping after each event: a
                # timer fires late (by up to a 15.6 ms tick), and those delays
                # added up to a drag taking twice as long as asked.
                now = GLib.get_monotonic_time()
                if self.due_us > now + _EARLY_US:
                    GLib.timeout_add(
                        max(1, (self.due_us - now) // 1000),
                        self._step,
                        priority=GLib.PRIORITY_DEFAULT,
                    )
                    return False
                wait = self._post(self.events[self.index])
                self.index += 1
                # After a busy main loop the late events go at once and catch up,
                # as a real mouse's queued moves do.
                self.due_us += wait * 1000
        except (AutomationError, KeyError, ValueError, TypeError) as e:
            self.release()
            self._finish({"ok": False, "error": f"event {self.index}: {e}"})
            return False
        self.release()
        self._finish({"ok": True, "released": True})
        return False

    def release(self) -> None:
        """Let go of every button and modifier still held, whatever happened."""
        w = _w32()
        for button in sorted(self.buttons):
            try:
                w.post(self.hwnd, _BUTTONS[button][1], 0, _point_lparam(*self.at))
            except AutomationError:
                _log.exception("releasing %s", button)
        self.buttons.clear()
        try:  # _hold syncs the key state: no button or modifier left down
            self._hold(set())
        except AutomationError:
            _log.exception("releasing the modifiers")


# ---------- the server ----------


class Server:
    """Serves the protocol for ``target`` on 127.0.0.1:``port``."""

    def __init__(self, target: Target, port: int) -> None:
        self.target = target
        self._sock = socket.create_server(("127.0.0.1", port))
        self.port = self._sock.getsockname()[1]
        self._recorder: _Recorder | None = None
        self._last_paint_us = GLib.get_monotonic_time()
        self._frame_us = 0  # the last frame painted, a steady loop's included; none yet
        self._paint_handler: tuple[Gdk.FrameClock, int] | None = None
        self._handlers: dict[str, Callable[[dict[str, Any], Reply], None]] = {
            "hello": self._hello,
            "clock": self._clock,
            "tree": self._tree,
            "find": self._find,
            "state": self._state,
            "idle": self._idle,
            "screenshot": self._screenshot,
            "activate": self._activate,
            "action": self._action,
            "open": self._open,
            "goto": self._goto,
            "close": self._close,
            "present": self._present,
            "region": self._region,
            "map": self._map,
            "zoom": self._zoom,
            "input": self._input,
            "record_start": self._record_start,
            "record_stop": self._record_stop,
        }
        threading.Thread(target=self._accept, daemon=True, name="automation-accept").start()
        _log.warning("automation server on 127.0.0.1:%d (development only)", self.port)

    # ----- plumbing -----
    def _accept(self) -> None:
        while True:
            try:
                conn, _addr = self._sock.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(conn,), daemon=True, name="automation-conn"
            ).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rwb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    request = json.loads(line)
                except ValueError as e:
                    answer = {"ok": False, "error": f"not JSON: {e}"}
                else:
                    answer = self.call(request)
                stream.write(json.dumps(answer).encode() + b"\n")
                stream.flush()

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run ``request`` on the main thread and wait for its answer (from any other thread)."""
        answers: queue.Queue = queue.Queue()

        def reply(answer: dict[str, Any]) -> None:
            answer.setdefault("ok", True)
            if "id" in request:
                answer["id"] = request["id"]
            answers.put(answer)

        def run() -> bool:
            op = request.get("op")
            handler = self._handlers.get(op) if isinstance(op, str) else None
            if handler is None:
                reply(
                    {
                        "ok": False,
                        "error": f"unknown op {op!r}; known: {', '.join(sorted(self._handlers))}",
                    }
                )
                return False
            try:
                handler(request, reply)
            except AutomationError as e:
                reply({"ok": False, "error": str(e)})
            # A bug in a handler: the client sees it, the app goes on.
            except Exception as e:  # noqa: BLE001
                _log.exception("automation op %s", op)
                reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
            return False

        GLib.idle_add(run, priority=GLib.PRIORITY_DEFAULT)
        try:
            return answers.get(timeout=_HANDLER_WAIT_S)
        except queue.Empty:
            return {"ok": False, "error": "the main loop didn't answer in time"}

    def _watch_paints(self) -> None:
        """Remember when the window last painted: ``idle`` and ``state``'s ``quiet_ms``
        wait for a quiet spell. A steady loop's paints (Segment's marching ants) don't
        count: they go on for as long as a target is hovered or a draft is open."""
        clock = self.target.window.get_frame_clock()
        if clock is None or (self._paint_handler and self._paint_handler[0] is clock):
            return
        steady = getattr(self.target, "steady", None)

        def painted(_clock: Gdk.FrameClock) -> None:
            now = GLib.get_monotonic_time()
            self._frame_us = now
            if steady is None or not steady():
                self._last_paint_us = now

        self._paint_handler = (clock, clock.connect("after-paint", painted))

    def close(self) -> None:
        self._sock.close()

    # ----- handlers -----
    def _hello(self, params: dict[str, Any], reply: Reply) -> None:
        window = self.target.window
        self._watch_paints()
        frame = frame_of(window) if window.get_native() is not None else None
        app = window.get_application()
        reply(
            {
                "app": "bg-be-gone",
                "protocol": PROTOCOL,
                "pid": os.getpid(),
                "instance": app.get_application_id() if app else None,
                "renderer": type(window.get_renderer()).__name__ if window.get_renderer() else None,
                "hwnd": frame.hwnd if frame else None,
                "scale": frame.scale if frame else None,
                "origin": list(frame.origin) if frame else None,
                "size": [window.get_width(), window.get_height()],
                "clock_us": GLib.get_monotonic_time(),
            }
        )

    def _clock(self, params: dict[str, Any], reply: Reply) -> None:
        reply({"clock_us": GLib.get_monotonic_time()})

    def _root(self, params: dict[str, Any]) -> Gtk.Widget:
        window = self.target.window
        if "root" in params:
            return one(window, params["root"])[0]
        return window

    def _tree(self, params: dict[str, Any], reply: Reply) -> None:
        visible = Visible(params.get("visible", Visible.MAPPED.value))
        reply({"tree": tree(self._root(params), visible, int(params.get("depth", 64)))})

    def _find(self, params: dict[str, Any], reply: Reply) -> None:
        found = find(self._root(params), params.get("selector", {}))
        reply({"widgets": [describe(w, p) for w, p in found]})

    def _state(self, params: dict[str, Any], reply: Reply) -> None:
        reply(
            {
                "state": self.target.state(),
                "busy": self.target.busy(),
                "quiet_ms": (GLib.get_monotonic_time() - self._last_paint_us) // 1000,
                "frame_us": self._frame_us,
            }
        )

    def _idle(self, params: dict[str, Any], reply: Reply) -> None:
        """Answer once nothing is busy and the window hasn't painted for ``quiet_ms``."""
        self._watch_paints()
        timeout_ms = min(int(params.get("timeout_ms", 30_000)), _MAX_IDLE_TIMEOUT_MS)
        quiet_ms = int(params.get("quiet_ms", 300))
        started = GLib.get_monotonic_time()

        def check() -> bool:
            now = GLib.get_monotonic_time()
            reasons = self.target.busy()
            quiet = (now - self._last_paint_us) // 1000
            if quiet_ms > 0 and quiet < quiet_ms:
                reasons = reasons + [f"painted {quiet} ms ago"]
            waited = (now - started) // 1000
            if not reasons:
                reply({"idle": True, "waited_ms": waited})
                return False
            if waited >= timeout_ms:
                reply(
                    {
                        "ok": False,
                        "idle": False,
                        "waited_ms": waited,
                        "busy": reasons,
                        "error": "not idle after %d ms: %s" % (waited, "; ".join(reasons)),
                    }
                )
                return False
            return True

        if check():
            GLib.timeout_add(_IDLE_POLL_MS, check, priority=GLib.PRIORITY_DEFAULT)

    def _screenshot(self, params: dict[str, Any], reply: Reply) -> None:
        """Render the window now; when it has nothing to give, right after its next frame."""
        window = self.target.window
        path = Path(params["path"])

        def shoot() -> None:
            image, frame = render(window)
            path.parent.mkdir(parents=True, exist_ok=True)
            rawpng.write(path, image)
            reply(
                {
                    "path": str(path),
                    "size": [image.width, image.height],
                    "scale": frame.scale,
                    "origin_client": [
                        round(frame.origin[0] * frame.scale),
                        round(frame.origin[1] * frame.scale),
                    ],
                    "clock_us": GLib.get_monotonic_time(),
                }
            )

        try:
            shoot()
            return
        except AutomationError as e:
            if "drew nothing" not in str(e):
                raise
        # GtkWidgetPaintable draws nothing while the window waits for a new layout
        # (seen right after Segment swapped its bars): the next frame lays it out.
        clock = window.get_frame_clock()
        if clock is None:
            raise AutomationError("the window drew nothing, and has no frame clock to wait on")
        pending = {"handler": 0, "timer": 0}

        def painted(_clock: Gdk.FrameClock) -> None:
            clock.disconnect(pending["handler"])
            GLib.source_remove(pending["timer"])
            try:
                shoot()
            except AutomationError as e:
                reply({"ok": False, "error": str(e)})

        def gave_up() -> bool:
            # A minimized window paints nothing, so no next frame comes.
            clock.disconnect(pending["handler"])
            reply(
                {
                    "ok": False,
                    "error": "the window painted no frame in "
                    f"{_SCREENSHOT_WAIT_MS} ms: is it minimized?",
                }
            )
            return False

        pending["handler"] = clock.connect("after-paint", painted)
        pending["timer"] = GLib.timeout_add(_SCREENSHOT_WAIT_MS, gave_up)
        window.queue_draw()

    def _activate(self, params: dict[str, Any], reply: Reply) -> None:
        widget, path = one(self._root(params), params["selector"])
        if not widget.is_sensitive():
            raise AutomationError(f"{path} is insensitive")
        reply({"did": activate(widget, params), "path": path})

    def _action(self, params: dict[str, Any], reply: Reply) -> None:
        """Run a named action (``seg.combine``, ``win.open-log``) as its menu item would."""
        name = params["name"]
        args = params.get("args")
        target = None if args is None else GLib.Variant(params["type"], args)
        if "selector" in params:
            candidates = [one(self._root(params), params["selector"])[0]]
        else:
            # An action group sits on some widget: the first that finds the name wins.
            candidates = [w for w, _path in _walk(self.target.window, "", Visible.MAPPED)]
        for widget in candidates:
            if widget.activate_action(name, target):
                reply({"did": name})
                return
        raise AutomationError(f"no widget on screen has the action {name!r}")

    def _open(self, params: dict[str, Any], reply: Reply) -> None:
        path = os.path.abspath(params["path"])
        if not os.path.isfile(path):
            raise AutomationError(f"no file {path}")
        self.target.open(path)
        reply({"opened": path})

    def _goto(self, params: dict[str, Any], reply: Reply) -> None:
        self.target.goto(params["page"])
        reply({"page": params["page"], "clock_us": GLib.get_monotonic_time()})

    def _close(self, params: dict[str, Any], reply: Reply) -> None:
        reply({"closing": True})
        GLib.idle_add(lambda: (self.target.window.close(), False)[1])

    def _region(self, params: dict[str, Any], reply: Reply) -> None:
        """The rectangle input at a client pixel would change (real input asks after each event)."""
        window = self.target.window
        at = (float(params["at"][0]), float(params["at"][1]))
        reply({"region": region_at(window, frame_of(window), at)})

    def _present(self, params: dict[str, Any], reply: Reply) -> None:
        """Ask for the window in front: real input checks it is, before each event."""
        self.target.window.present()
        reply({"presented": True})

    def _zoom(self, params: dict[str, Any], reply: Reply) -> None:
        """Set a canvas's zoom (1.0 fits the image), centred on an image pixel when given:
        a close-up that doesn't depend on wheel steps."""
        view = self.target.view(params.get("view", "segment"))
        zoom = float(params["zoom"])
        if not MIN_ZOOM <= zoom <= MAX_ZOOM:
            raise AutomationError(f"zoom {zoom} is outside {MIN_ZOOM}..{MAX_ZOOM}")
        view.zoom = zoom
        view.ox = view.oy = 0.0
        if "at" in params:
            # Pan so the image pixel lands in the middle of the canvas.
            at = view.image_to_widget(float(params["at"][0]), float(params["at"][1]))
            if at is None:
                raise AutomationError("the canvas has no image, or isn't laid out")
            view.ox = view.get_width() / 2 - at[0]
            view.oy = view.get_height() / 2 - at[1]
        view.queue_draw()
        reply({"view": view_state(view)})

    def _map(self, params: dict[str, Any], reply: Reply) -> None:
        """Image pixels on a canvas -> client and screen pixels of its window."""
        view = self.target.view(params.get("view", "segment"))
        native = view.get_native()
        # A native is always a widget too, as in _rects.
        if native is None or not isinstance(native, Gtk.Widget) or not view.get_mapped():
            raise AutomationError("that canvas isn't on screen")
        frame = frame_of(native)
        out = []
        for ix, iy in params["points"]:
            at = view.image_to_widget(float(ix), float(iy))
            if at is None:
                raise AutomationError("the canvas has no image, or isn't laid out")
            ok, point = view.compute_point(native, Graphene.Point().init(*at))
            if not ok:
                raise AutomationError("the canvas isn't in its window")
            cx, cy = frame.to_client(point.x, point.y)
            entry = {"image": [ix, iy], "client": [round(cx, 1), round(cy, 1)]}
            if frame.hwnd is not None:
                entry["screen"] = list(_w32().to_screen(frame.hwnd, cx, cy))
            out.append(entry)
        rects = _rects(view)
        reply({"points": out, "hwnd": frame.hwnd, "view": rects})

    def _input(self, params: dict[str, Any], reply: Reply) -> None:
        window = self.target.window
        frame = frame_of(window)
        hwnd = int(params.get("hwnd") or frame.hwnd or 0)
        if not hwnd:
            raise AutomationError("no window handle to post to")
        _InputRun(self, list(params["events"]), reply, hwnd, frame).start()

    def _record_start(self, params: dict[str, Any], reply: Reply) -> None:
        if self._recorder is not None:
            raise AutomationError("already recording")
        recorder = _Recorder(
            self.target.window,
            Path(params["folder"]),
            Capture(params.get("capture", Capture.PIXELS.value)),
            max(1, int(params.get("every", 1))),
            min(1.0, max(0.1, float(params.get("shrink", 0.5)))),
        )
        recorder.start()
        self._recorder = recorder
        reply({"recording": Recording.ON.value, "clock_us": GLib.get_monotonic_time()})

    def _record_stop(self, params: dict[str, Any], reply: Reply) -> None:
        if self._recorder is None:
            raise AutomationError("not recording")
        recorder, self._recorder = self._recorder, None
        reply(recorder.stop())


# ---------- bg-be-gone's window ----------


def _missing(name: str) -> str:
    return f"<{name} is gone: automation.py reads it and needs updating>"


def _style_state() -> dict[str, Any]:
    """The color scheme libadwaita's style manager is set to, and whether it shows dark."""
    manager = Adw.StyleManager.get_default()
    return {"scheme": manager.get_color_scheme().value_nick, "dark": manager.get_dark()}


class WindowTarget:
    """bg-be-gone's Window (app.py), as the server reads and drives it."""

    def __init__(self, window: Gtk.Window) -> None:
        # app.Window, which imports this module. Read by name, as the module's
        # HACK note says, so untyped.
        self._win: Any = window

    @property
    def window(self) -> Gtk.Window:
        return self._win

    def _segment(self) -> Any:
        return getattr(self._win, "segment", None)

    def state(self) -> dict[str, Any]:
        win = self._win
        out: dict[str, Any] = {
            "page": win.stack.get_visible_child_name(),
            "source": getattr(win, "source_path", None),
            "result": getattr(win, "result_output", None),  # Single's cutout, once made
            "busy": getattr(win, "busy", _missing("Window.busy")),
            "seg_busy": getattr(win, "seg_busy", _missing("Window.seg_busy")),
            "worker": getattr(
                getattr(win, "_worker_state", None), "name", _missing("Window._worker_state")
            ),
            "worker_ready": getattr(win.worker, "_queued", ()) is None,
            # Segment's model holds the open image: finds no longer wait for a load.
            "seg_model_ready": bool(getattr(win, "seg_loaded_for", None))
            and win.seg_loaded_for[0] == getattr(win, "source_path", None),
            "requests": len(getattr(win, "_jobs", {})),
            "renderer": type(win.get_renderer()).__name__ if win.get_renderer() else None,
            "size": [win.get_width(), win.get_height()],
            "style": _style_state(),
        }
        page = self._segment()
        if page is not None:
            out["segment"] = _segment_state(page)
        return out

    def busy(self) -> list[str]:
        win = self._win
        reasons = []
        if getattr(win.worker, "_queued", None) is not None and win.worker.ok:
            reasons.append("the worker isn't ready")
        requests = getattr(win, "_requests", None)
        live = requests.live_count() if requests is not None else 0
        if live:
            reasons.append(f"{live} worker request(s) out")
        if getattr(win, "busy", False):
            reasons.append("a job runs")
        if getattr(win, "seg_busy", False):
            reasons.append("Segment is busy")
        page = self._segment()
        if page is not None:
            if getattr(page, "_jobs", {}):
                reasons.append(f"{len(page._jobs)} Segment job(s) out")
            if getattr(getattr(page, "_load", None), "value", "idle") != "idle":
                reasons.append("Segment's model is loading")
            # A reply that asks for a render (seg_colors) leaves nothing out until the
            # render goes: it's busy until then, or a test reads Result before it changes.
            if getattr(page, "_render_timer", 0):
                reasons.append("Segment's Result render is scheduled")
            binding = page.binding
            if binding is not None and binding.jobs is not None:
                pending = [
                    s
                    for s in binding.session.history.slots
                    if s.status.name in ("PENDING", "WAITING")
                ]
                if pending:
                    reasons.append(f"{len(pending)} find(s) pending")
        return reasons

    def steady(self) -> bool:
        page = self._segment()
        canvas = getattr(page, "canvas", None)
        movement = getattr(canvas, "movement", None)
        # Segment's canvas is the only widget with loops that never end on their own.
        return movement is not None and movement().value == "steady"

    def open(self, path: str) -> None:
        self._win._load_source(path)

    def goto(self, page: str) -> None:
        names = [p.get_name() for p in self._win.stack.get_pages()]
        if page not in names:
            raise AutomationError(f"no page {page!r}; pages: {names}")
        self._win.stack.set_visible_child_name(page)

    def view(self, name: str) -> ImageView:
        if name == "segment":
            return self._win.segment.canvas
        if name == "source":
            return self._win.src_panel.view
        raise AutomationError(f"no canvas {name!r}; canvases: segment, source")


def _plain(value: Any, depth: int = 3) -> Any:
    """``value`` as JSON can hold it: enums by name, dataclasses as dicts, the rest as text."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.name
    if depth == 0:
        return str(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v, depth - 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v, depth - 1) for k, v in value.items()}
    if dataclasses.is_dataclass(value):
        return {
            f.name: _plain(getattr(value, f.name), depth - 1)
            for f in dataclasses.fields(value)
            if not f.name.startswith("_")
        }
    return str(value)


def view_state(view: ImageView) -> dict[str, Any]:
    """A canvas's zoom (1.0 fits the image to it), pan in widget pixels, and whether
    Space is held down for it (a drag pans)."""
    return {
        "zoom": round(view.zoom, 4),
        "pan": [round(view.ox, 1), round(view.oy, 1)],
        "space_held": view._space_down,
    }


# The last _fringe: the refined shapes it was for, and its answer. State is read often
# while a test waits; the shapes change only with the document.
_fringe_cache: list[Any] = [None, None]


def _fringe(page: Any, binding: Any) -> list[int] | None:
    """A pixel a click on Source hits a refined object on that its hard mask doesn't cover,
    _FRINGE_MARGIN_PX inside that fringe; None when there's none. The UI suite clicks it."""
    document = binding.pointer.doc
    shapes = page._refined_shapes(document)
    if _fringe_cache[0] is not shapes:
        _fringe_cache[:] = [shapes, _fringe_in(document, shapes)]
    return _fringe_cache[1]


def _fringe_in(document: Any, shapes: Any) -> list[int] | None:
    import segment_paint as paint

    margin = _FRINGE_MARGIN_PX
    for ident, shown in shapes.items():
        fringe = paint.subtract(shown.hit, document.hard(ident))
        rows = list(fringe.rows())
        for index in range(margin, len(rows) - margin):
            inside = rows[index]
            for other in rows[index - margin : index + margin + 1]:
                inside &= other
            column_wise = inside
            for step in range(1, margin + 1):
                inside &= (column_wise >> step) & (column_wise << step)
            if inside:
                column = (inside & -inside).bit_length() - 1
                return [fringe.x + column, fringe.y + index]
    return None


def _split_state(splitting: Any) -> dict[str, Any] | None:
    """Split mode: its parent, gestures, and the parts shown (in number order)."""
    if splitting is None:
        return None
    answer = splitting.answer
    parts = []
    for part in answer.parts if answer is not None else ():
        x, y = part.hit.x, part.hit.y
        parts.append(
            {
                "id": part.ident,
                "mark": list(part.mark) if part.mark is not None else None,
                "kind": part.kind.name,
                "shape": [part.shape + 1, part.shapes],
                "area": part.hit.area,
                "box": [x, y, x + part.hit.width, y + part.hit.height],
            }
        )
    return {
        "parent": splitting.parent,
        "revision": splitting.revision,
        "waiting": splitting.waiting,
        "failed": splitting.failed,
        "marks": [[m.ident, m.x, m.y, m.rest.name] for m in splitting.gestures.marks],
        "drags": len(splitting.gestures.drags),
        "parts": parts,
    }


def _segment_state(page: Any) -> dict[str, Any]:
    binding = page.binding
    out: dict[str, Any] = {
        "status": page.status.get_label(),
        "jobs": len(getattr(page, "_jobs", {})),
        "image": binding is not None,
        "view": view_state(page.canvas),
        "result_view": view_state(page.result.view),
    }
    if binding is None:
        return out
    doc = binding.document
    # Each row's refine as its subtitle says it, and the refine asked for or out.
    edge_states = page._edge_states()
    live = page._live
    rows = []
    for ident in doc.order:
        row = doc.rows.get(ident)
        if row is None:
            continue
        state = edge_states.get(ident)
        rows.append(
            {
                "id": row.id,
                "name": row.name,
                "eye": doc.eye(row.id).name,
                "touched": row.touched.name,
                "compound": ident in doc.groups,
                "edge": state.name if state is not None else None,
                "edge_strokes": row.edge.strokes if row.edge is not None else None,
            }
        )
    if live is not None:
        scope = live.asked_scope()
        out["refine"] = {
            # How Result's edges are going (segment_matte.Edges): FAILED for a refine that
            # couldn't run.
            "edges": page._edge_status()[0].name,
            "scope": list(scope) if scope is not None else None,
            "out": live.edges_in_flight is not None,
            "stale": sorted(live.stale),
            "colors_pending": live.colors_pending,
            "colors_round": page._colors_round,
            # The kept objects Source fills from a refined edge.
            "source_soft": sum(1 for soft in page.canvas.scene.kept_soft if soft is not None),
            "fringe": _fringe(page, binding),
        }
    slots = binding.session.history.slots
    out.update(
        {
            "size": [doc.width, doc.height],
            "rows": rows,
            "photo_eye": doc.photo.name,
            "cuts": len(doc.cuts),
            "slots": [
                {"seq": s.seq, "intent": type(s.intent).__name__, "status": s.status.name}
                for s in slots
            ],
            "scanning": binding.scanning() is not None,
            "combine": list(binding.combine) if binding.combine is not None else None,
            "split": _split_state(binding.splitting),
            "naming": list(binding.typing) if binding.typing is not None else None,
            "editing": None
            if binding.editing is None
            else {
                "row": binding.editing.target,
                "tool": binding.editing.tool.name,
                "dirty": binding.editing.edit.dirty,
                # A Refine edge made in this edit shows (an edit step).
                "refined": bool(binding.editing.edit.edges),
            },
            "armed": binding.pointer.armed.name,
            "escape": binding.escape_meaning().name,
            "waiting": binding.waiting().name,
            "markers": [
                {
                    "seq": m.seq,
                    "number": m.number,
                    "point": list(m.point),
                    "mark": m.mark.name,
                    "text": m.text,
                }
                for m in binding.markers()
            ],
            "undo": binding.undo_label(),
            "redo": binding.redo_label(),
            "held": binding.held.name,
        }
    )
    # A click or box waiting for Keep: its points, box and outline.
    if binding.find_draft is not None:
        out["find_draft"] = _plain(binding.find_draft)
    return out


_server: Server | None = None


def serve(window: Gtk.Window, port: int) -> Server:
    """Start serving ``window`` (app.py's Window) on ``port``; once per process."""
    global _server
    if _server is None:
        _server = Server(WindowTarget(window), port)
    return _server
