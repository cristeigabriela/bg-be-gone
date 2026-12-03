"""Single's Subject row: the anime Subject runs ToonOut where PyTorch runs it, and says so.

The row asks for the model the worker can run (the request's model), and its
subtitle names it: ToonOut on PyTorch, else ISNet Anime with why.

app.Window's own methods run on a small stand-in around the real Subject and
Model rows, since building the app's window starts a worker. Without GTK 4
and libadwaita this skips.
"""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
import modelinfo  # noqa: E402
from engines import HalfPrecision, Precision  # noqa: E402
from engines.selection import Engine  # noqa: E402
from modelinfo import TorchStack  # noqa: E402
from options import ANIME_SUBJECT, SUBJECTS  # noqa: E402
from widgets import model_picker  # noqa: E402


class Window:
    """Just what the Model group's rows read, around the real rows."""

    _bg_model_key = app.Window._bg_model_key
    _subject_model = app.Window._subject_model
    _describe_subject = app.Window._describe_subject
    _describe_bg_model = app.Window._describe_bg_model
    _engine_of = app.Window._engine_of
    _asked_precision = app.Window._asked_precision
    _precision_of = app.Window._precision_of
    _set_bg_engine = app.Window._set_bg_engine
    _note_engine_used = app.Window._note_engine_used
    _refresh_bg_costs = app.Window._refresh_bg_costs
    _refresh_bg_subtitles = app.Window._refresh_bg_subtitles
    _on_subject_changed = app.Window._on_subject_changed
    _on_bg_model_changed = app.Window._on_bg_model_changed
    _add_subject_gpu_link = app.Window._add_subject_gpu_link
    subject_gpu_button: Gtk.Button
    subject_gpu_row: Adw.ActionRow

    def __init__(self, gpu_backend: object | None = None) -> None:
        # Not None where the window can add PyTorch (gpubackend.backend).
        self._gpu_backend = gpu_backend
        self._bg_engine = Engine.ORT
        self._engine_used: dict[str, Engine] = {}
        self._precision_used: dict[str, Precision] = {}
        self._bg_gpu_failed: set[str] = set()
        self._half = HalfPrecision.USABLE
        self._torch_stack = TorchStack.ROCM
        self.subject_row, self._refresh_subject_entries = model_picker(
            "Subject",
            [(None, [s[1] for s in SUBJECTS] + [app.CUSTOM_SUBJECT])],
            self._describe_subject,
        )
        self.model_row, self._refresh_model_entries = model_picker(
            "Model",
            [(f.value, keys) for f, keys in modelinfo.by_family(modelinfo.PICKER_MODELS)],
            self._describe_bg_model,
        )
        self.subject_row.connect("notify::selected", self._on_subject_changed)
        self._add_subject_gpu_link()

    def _mark_stale(self) -> None:
        pass

    def pick_anime(self) -> None:
        self.subject_row.set_selected([s[1] for s in SUBJECTS].index(ANIME_SUBJECT))

    def subtitle(self) -> str:
        return self.subject_row.get_subtitle() or ""

    def tooltip(self) -> str | None:
        return self.subject_row.get_tooltip_text()

    def anime_entry(self) -> str:
        """The anime Subject's line in the open list."""
        return self._describe_subject(ANIME_SUBJECT)[2]

    def pick_custom(self) -> None:
        self.subject_row.set_selected(len(SUBJECTS))

    def gpu_link(self) -> Gtk.Button | None:
        """The "GPU support…" button under the Subject row, when its row shows."""
        return self.subject_gpu_button if self.subject_gpu_row.get_visible() else None


def width(text: str) -> int:
    """`text`'s width in pixels, in an action row's subtitle font."""
    label = Gtk.Label()
    label.add_css_class("subtitle")
    return label.create_pango_layout(text).get_pixel_size()[0]


# The anime Subject's subtitle before ToonOut. Driven at 1460x845, it fit on
# one line beside a whole "Anime / illustration".
FITS = "ISNet Anime · 168 MB · ~709 MB VRAM"


def test_on_pytorch_the_anime_subject_runs_toonout():
    window = Window()
    window.pick_anime()
    window._set_bg_engine(Engine.TORCH)  # the worker's "ready": BiRefNet runs on PyTorch
    assert window._bg_model_key() == modelinfo.TOONOUT, "requests ask for ToonOut"
    assert window.subtitle() == "ToonOut · 844 MB · ~2.2 GB VRAM", (
        "the row names ToonOut, its download and its VRAM on ROCm in fp16"
    )
    assert window.tooltip() is None, "nothing to explain"


def test_on_onnx_runtime_the_anime_subject_runs_isnet_anime_and_says_why():
    window = Window()
    window.pick_anime()
    window._set_bg_engine(Engine.ORT)
    assert window._bg_model_key() == modelinfo.ISNET_ANIME, "requests ask for ISNet Anime"
    assert window.subtitle() == FITS, "the row names the model that runs"
    assert window.tooltip() == "ToonOut needs PyTorch, so ISNet Anime runs", "and says why"
    assert window.anime_entry() == f"{FITS} (ToonOut needs PyTorch)", (
        "the open list, which has room, says why on the line itself"
    )


def test_toonout_that_fell_back_leaves_the_anime_subject_on_isnet_anime():
    """The worker's device reply: ToonOut's session was made on ONNX Runtime, its stand-in's."""
    window = Window()
    window.pick_anime()
    window._set_bg_engine(Engine.TORCH)
    window._note_engine_used(modelinfo.TOONOUT, Engine.ORT, Precision.FULL)
    assert window._bg_model_key() == modelinfo.ISNET_ANIME, "the next request asks for the stand-in"
    assert window.tooltip() == "ToonOut didn't load, so ISNet Anime runs", window.tooltip()


@pytest.mark.parametrize(
    "engine",
    [
        # ToonOut's subtitle.
        pytest.param(Engine.TORCH, id="pytorch"),
        # ISNet Anime's, with its reason in the tooltip.
        pytest.param(Engine.ORT, id="onnx-runtime"),
    ],
)
def test_the_anime_subjects_subtitle_is_no_wider_than_the_one_that_fits(engine):
    """Wider, it wraps, and the row's value ellipsizes to "Anime / illustrati…"."""
    window = Window()
    window.pick_anime()
    window._set_bg_engine(engine)
    assert width(window.subtitle()) <= width(FITS), f"{window.subtitle()!r} would wrap"


def test_the_custom_model_row_offers_no_toonout():
    window = Window()
    model = window.model_row.get_model()
    assert model is not None, "the picker has a list"
    items = [model.get_item(i) for i in range(model.get_n_items())]
    keys = [item.get_string() for item in items if isinstance(item, Gtk.StringObject)]
    assert modelinfo.TOONOUT not in keys, "only the Subject picks it, where PyTorch runs it"
    assert modelinfo.ISNET_ANIME in keys, "the rest of the list is still there"


# What gpubackend.backend returns where the window can add PyTorch: the
# button only checks that there is one.
CAN_ADD_PYTORCH = object()


def test_where_toonout_needs_pytorch_the_subject_row_leads_to_gpu_support():
    """As Edges' "Needs PyTorch" does: the same remedy, so the same link."""
    window = Window(gpu_backend=CAN_ADD_PYTORCH)
    window.pick_anime()
    window._set_bg_engine(Engine.ORT)
    link = window.gpu_link()
    assert link is not None, "the row offers GPU support"
    assert window.subject_gpu_row.get_title() == "ToonOut needs PyTorch", "and says why"
    assert link.get_label() == "GPU support…", link.get_label()
    assert link.get_action_name() == "win.gpu-support", "it opens the GPU support dialog"


def test_an_install_that_cant_add_pytorch_offers_no_link():
    window = Window(gpu_backend=None)
    window.pick_anime()
    window._set_bg_engine(Engine.ORT)
    assert window.gpu_link() is None, "nothing in this window would add it"


def test_where_toonout_runs_the_link_is_gone():
    window = Window(gpu_backend=CAN_ADD_PYTORCH)
    window.pick_anime()
    window._set_bg_engine(Engine.ORT)
    window._set_bg_engine(Engine.TORCH)  # a new worker with PyTorch
    assert window.gpu_link() is None, "ToonOut runs: nothing to add"


def test_toonout_that_failed_on_pytorch_offers_no_link():
    """PyTorch is there already; adding it again wouldn't help."""
    window = Window(gpu_backend=CAN_ADD_PYTORCH)
    window.pick_anime()
    window._set_bg_engine(Engine.TORCH)
    window._note_engine_used(modelinfo.TOONOUT, Engine.ORT, Precision.FULL)
    assert window.gpu_link() is None, window.tooltip()


def test_other_subjects_offer_no_link():
    window = Window(gpu_backend=CAN_ADD_PYTORCH)
    window.pick_anime()
    window._set_bg_engine(Engine.ORT)
    window.pick_custom()
    assert window.gpu_link() is None, "only the anime Subject needs PyTorch"
