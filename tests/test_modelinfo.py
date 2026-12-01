"""What the model rows say: the subtitle every model row renders through."""

import dataclasses

import pytest

from engines import HalfPrecision, Precision
from engines.describe import TORCH_AMD, TORCH_NVIDIA
from engines.selection import Engine
from modelinfo import (
    Device,
    Family,
    Measured,
    ModelInfo,
    Pick,
    SwitchCost,
    precision_row_subtitle,
    precision_switch_cost,
    row_subtitle,
    size_text,
    torch_stack,
)

ONNX_BYTES = 972_666_916  # 928 MB, BiRefNet's ONNX export
PTH_BYTES = 885_082_437  # 844 MB, its PyTorch checkpoint

# Runs on both engines, with a different VRAM peak on each.
BOTH_ENGINES = ModelInfo(
    "both",
    "Both Model",
    "Both",
    Family.BIREFNET,
    "test",
    download={Engine.ORT: ONNX_BYTES, Engine.TORCH: PTH_BYTES},
    vram={Engine.ORT: 3174, Engine.TORCH: 4608},
)
# ONNX Runtime only, measured.
ORT_ONLY = ModelInfo(
    "ort",
    "Ort Model",
    "Ort",
    Family.ISNET,
    "test",
    download={Engine.ORT: ONNX_BYTES},
    vram={Engine.ORT: 512},
)
# The GPU computed NaN, so it runs on the CPU.
CPU_HERE = ModelInfo(
    "cpu",
    "Cpu Model",
    "Cpu",
    Family.MOBILESAM,
    "test",
    download={Engine.ORT: ONNX_BYTES},
    vram={Engine.ORT: Measured.RUNS_ON_CPU},
)
# Never measured.
UNMEASURED = ModelInfo(
    "new", "New Model", "New", Family.SAM2, "test", download={Engine.ORT: ONNX_BYTES}
)


@pytest.mark.parametrize(
    "pick, info, engine, why, name, device, expected",
    [
        # Auto names its pick and the room it had: the row the user reads on Auto.
        (
            Pick.AUTO,
            BOTH_ENGINES,
            Engine.ORT,
            "11.2 GB free",
            None,
            Device.GPU,
            "Auto · Both Model · ~3.1 GB VRAM (11.2 GB free)",
        ),
        # Auto without a measurement still names the pick.
        (
            Pick.AUTO,
            UNMEASURED,
            Engine.ORT,
            None,
            None,
            Device.GPU,
            "Auto · New Model · VRAM unknown",
        ),
        # A model this table doesn't know: the worker's name for it.
        (
            Pick.AUTO,
            None,
            Engine.ORT,
            None,
            "SAM 3 Huge",
            Device.GPU,
            "Auto · SAM 3 Huge · VRAM unknown",
        ),
        # A fallback says so, not "Auto"; on the CPU, VRAM doesn't apply.
        (
            Pick.FALLBACK,
            UNMEASURED,
            Engine.ORT,
            None,
            None,
            Device.CPU,
            "Fallback · New Model · on the CPU",
        ),
        # The free VRAM Auto picked by still shows after the model fell back to the CPU.
        (
            Pick.FALLBACK,
            UNMEASURED,
            Engine.ORT,
            "2.0 GB free",
            None,
            Device.CPU,
            "Fallback · New Model · on the CPU (2.0 GB free)",
        ),
        # Picked by name: the row's value already names it, so only the cost.
        (
            Pick.MANUAL,
            BOTH_ENGINES,
            Engine.ORT,
            None,
            None,
            Device.GPU,
            "928 MB download · ~3.1 GB VRAM",
        ),
        # A preset names the model it maps to.
        (
            Pick.PRESET,
            BOTH_ENGINES,
            Engine.ORT,
            None,
            None,
            Device.GPU,
            "Both Model · 928 MB · ~3.1 GB VRAM",
        ),
        # PyTorch's own download and VRAM, when the model runs on it.
        (
            Pick.MANUAL,
            BOTH_ENGINES,
            Engine.TORCH,
            None,
            None,
            Device.GPU,
            "844 MB download · ~4.5 GB VRAM",
        ),
        # Measured, but the GPU couldn't run it: says where it runs instead of a size.
        (
            Pick.AUTO,
            CPU_HERE,
            Engine.ORT,
            None,
            None,
            Device.GPU,
            "Auto · Cpu Model · runs on the CPU here",
        ),
        # The odd one out: PyTorch asked for, but this model runs on ONNX Runtime.
        (
            Pick.MANUAL,
            ORT_ONLY,
            Engine.TORCH,
            None,
            None,
            Device.GPU,
            "928 MB download · ~512 MB VRAM",
        ),
    ],
    ids=[
        "auto measured",
        "auto unmeasured",
        "auto unknown model",
        "fallback on cpu",
        "fallback on cpu, free vram known",
        "manual",
        "preset",
        "torch",
        "runs on cpu",
        "torch asked, ort runs it",
    ],
)
def test_a_model_row_names_the_pick_and_its_cost(pick, info, engine, why, name, device, expected):
    got = row_subtitle(pick, info, engine, why=why, name=name, device=device)
    assert got == expected, "the row must say what runs and what it costs on that engine"


@pytest.mark.parametrize(
    "pick, why, expected",
    [
        # Segment's row on Auto: the free VRAM it picked by goes too.
        pytest.param(
            Pick.AUTO,
            "9.4 GB free",
            "Auto · Both Model · on the CPU, since the GPU failed",
            id="auto",
        ),
        # Single's Subject row: no VRAM figure in place of the size.
        pytest.param(
            Pick.PRESET,
            None,
            "Both Model · 928 MB · on the CPU, since the GPU failed",
            id="preset",
        ),
        # Single's Model row, picked by name.
        pytest.param(
            Pick.MANUAL,
            None,
            "928 MB download · on the CPU, since the GPU failed",
            id="manual",
        ),
    ],
)
def test_a_model_a_gpu_fault_moved_says_so_and_names_no_vram(pick, why, expected):
    got = row_subtitle(pick, BOTH_ENGINES, Engine.ORT, why=why, device=Device.CPU_SINCE_GPU_FAILED)
    assert got == expected, "nothing on the row may still claim the GPU"


# BOTH_ENGINES, measured again on ROCm.
REMEASURED = ModelInfo(
    "again",
    "Again Model",
    "Again",
    Family.BIREFNET,
    "test",
    download={Engine.ORT: ONNX_BYTES, Engine.TORCH: PTH_BYTES},
    vram={Engine.ORT: 3174, Engine.TORCH: 4608},
    vram_rocm={Precision.FULL: 2048, Precision.HALF: 1126},
)


@pytest.mark.parametrize(
    "info, engine, label, expected",
    [
        # ROCm, measured again: its own, lower figure.
        pytest.param(
            REMEASURED, Engine.TORCH, TORCH_AMD, "844 MB download · ~2.0 GB VRAM", id="rocm"
        ),
        # CUDA, never measured since: the higher figure from before.
        pytest.param(
            REMEASURED, Engine.TORCH, TORCH_NVIDIA, "844 MB download · ~4.5 GB VRAM", id="cuda"
        ),
        # PyTorch hasn't started, so its stack isn't known: the higher figure, to be safe.
        pytest.param(
            REMEASURED, Engine.TORCH, None, "844 MB download · ~4.5 GB VRAM", id="not-started"
        ),
        # ONNX Runtime runs it: the stack under PyTorch doesn't matter.
        pytest.param(
            REMEASURED, Engine.ORT, TORCH_AMD, "928 MB download · ~3.1 GB VRAM", id="onnx-runtime"
        ),
        # The odd one out: a model with no ROCm figure of its own keeps the one it has.
        pytest.param(
            BOTH_ENGINES,
            Engine.TORCH,
            TORCH_AMD,
            "844 MB download · ~4.5 GB VRAM",
            id="rocm-unmeasured",
        ),
    ],
)
def test_pytorchs_vram_figure_follows_its_gpu_stack(info, engine, label, expected):
    got = row_subtitle(Pick.MANUAL, info, engine, stack=torch_stack(label))
    assert got == expected, "only ROCm was measured with expandable segments and batch 16"


@pytest.mark.parametrize(
    "label, precision, expected",
    [
        # fp16 on ROCm: its own figure, about half of fp32's.
        pytest.param(TORCH_AMD, Precision.HALF, "844 MB download · ~1.1 GB VRAM", id="rocm-half"),
        # Full precision on, or fp16 broke: fp32's figure.
        pytest.param(TORCH_AMD, Precision.FULL, "844 MB download · ~2.0 GB VRAM", id="rocm-full"),
        # CUDA measured neither: the higher figure from before, in either precision.
        pytest.param(
            TORCH_NVIDIA, Precision.HALF, "844 MB download · ~4.5 GB VRAM", id="cuda-half"
        ),
    ],
)
def test_birefnets_vram_figure_is_the_one_of_the_precision_it_runs_in(label, precision, expected):
    got = row_subtitle(
        Pick.MANUAL, REMEASURED, Engine.TORCH, stack=torch_stack(label), precision=precision
    )
    assert got == expected, "eviction and the row follow what actually runs"


# What switching costs where fp16 is a file of its own: 467 MB more, 1.4 GB with both.
ANOTHER_FILE = SwitchCost(fetch=490_000_000, kept=490_000_000 + ONNX_BYTES)


@pytest.mark.parametrize(
    "asked, half, engine, cost, expected",
    [
        # The default: fp16 on PyTorch.
        pytest.param(
            Precision.HALF,
            HalfPrecision.USABLE,
            Engine.TORCH,
            None,
            "Off: BiRefNet runs in half precision, in about half the VRAM",
            id="off",
        ),
        pytest.param(
            Precision.FULL,
            HalfPrecision.USABLE,
            Engine.TORCH,
            None,
            "On: BiRefNet runs in full precision, in about twice the VRAM",
            id="on",
        ),
        # Off, but fp16 broke on this GPU: say why the row's VRAM is fp32's.
        pytest.param(
            Precision.HALF,
            HalfPrecision.UNUSABLE,
            Engine.TORCH,
            None,
            "Half precision broke on this GPU, so BiRefNet runs in full precision "
            "until bg-be-gone restarts",
            id="broke",
        ),
        # ONNX Runtime runs the model picked: the setting does nothing for it.
        pytest.param(
            Precision.FULL,
            HalfPrecision.USABLE,
            Engine.ORT,
            None,
            "Applies when PyTorch runs BiRefNet",
            id="onnx-runtime",
        ),
        # The odd one out: switching needs another file, so it warns of the download and the disk.
        pytest.param(
            Precision.HALF,
            HalfPrecision.USABLE,
            Engine.TORCH,
            ANOTHER_FILE,
            "Off: BiRefNet runs in half precision, in about half the VRAM; switching "
            "gets another copy of the model once (467 MB), and keeps both (1.4 GB on "
            "disk)",
            id="another-file",
        ),
    ],
)
def test_the_full_precision_row_says_what_runs_and_what_switching_costs(
    asked, half, engine, cost, expected
):
    assert precision_row_subtitle(asked, half, engine, cost) == expected


@pytest.mark.parametrize(
    "info, engine, cost",
    [
        # PyTorch runs fp16 and fp32 from one checkpoint: nothing to warn of.
        pytest.param(REMEASURED, Engine.TORCH, None, id="one-checkpoint"),
        # An fp16 file of its own: fetched once, and kept beside the fp32 one.
        pytest.param(
            dataclasses.replace(REMEASURED, half_file={Engine.ORT: 490_000_000}),
            Engine.ORT,
            ANOTHER_FILE,
            id="own-half-file",
        ),
    ],
)
def test_a_precision_switch_costs_disk_only_where_it_needs_another_file(info, engine, cost):
    assert precision_switch_cost(info, engine) == cost


@pytest.mark.parametrize(
    "n_bytes, expected",
    [
        (4_574_861, "4.4 MB"),  # under 10 MB keeps a decimal
        (44_173_029, "42 MB"),
        (972_666_916, "928 MB"),
        (1_024_331_469, "977 MB"),  # 1.02 GB on the wire, but under 1024 MiB
        (1_200_000_000, "1.1 GB"),
    ],
    ids=["tiny", "small", "large", "just under a gibibyte", "over a gibibyte"],
)
def test_download_sizes_read_like_the_file_manager(n_bytes, expected):
    assert size_text(n_bytes) == expected, "sizes are in binary units, as Windows and GNOME show"
