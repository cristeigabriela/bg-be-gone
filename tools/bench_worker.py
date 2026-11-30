"""Time the worker's user-visible paths, the way the window drives them.

    WORKER_PYTHON tools/bench_worker.py --python WORKER_PYTHON --image PHOTO [options]

Starts src/bgbg/worker.py with that interpreter, sends it the requests the
window sends, and times each from request to reply. Each path gets a fresh
worker, one after the other, so its first run is cold (its model's load and
first-use kernels); then it runs --repeats times warm.
Prints a table, and with --json appends one line per run to a file.

What runs, each optional (--paths):

- ``start``: process start to "ready", to the first Generate's result, and
  to PyTorch's "engine_started".
- ``single``: Generate, per --model, transparent with a keep folder and no
  checkered preview, as the window sends it; then the background changed to
  white and back to transparent.
- ``batch``: a batch of --batch-size copies of the photo, with thumbnails.
- ``seg``: Segment, per --sam: load, a click, a box drag's draft, Segment
  everything (its grid of points, and what follows it: de-duplicating,
  scaling up and "Building layers"), an edit of the objects and an extract.

Run it with any Python that has Pillow; the worker's own is simplest.

With --engine torch, a worker that won't run the models on PyTorch is
stopped before any job. The worker runs with BGBG_STRICT_ENGINE=1, so a
model PyTorch can't run fails its job instead of moving to ONNX Runtime:
that's a run not to record, not a slow one. A worker from before that
switch is stopped at its fallback notice instead.

Results go to --out (a scratch folder by default), so two runs can be
compared file by file: --compare DIR does it, against an earlier run's
--out, matching a file Segment names at random by its content. Only runs
on the CPU with u2netp are known to repeat byte for byte
(tests/test_recomposite.py). The worker gets its own LOCALAPPDATA there unless
--appdata names one that holds models already; a model it doesn't find is
downloaded on first use, as in the app.
"""
import argparse
import enum
import filecmp
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import queue

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# How long a reply may take: a first job loads its model, and may download it.
REPLY_TIMEOUT_S = 900.0
# Segment everything on the CPU, or on a slow GPU, takes longer still.
EVERYTHING_TIMEOUT_S = 1800.0
# PyTorch's start-up: up to 40 s right after an install, while antivirus scans it.
TORCH_START_TIMEOUT_S = 300.0


class Worker:
    """worker.py on a pipe: send a request, wait for the reply that ends it."""

    def __init__(self, python, worker, env, log):
        self.t_spawn = time.perf_counter()
        self.proc = subprocess.Popen(
            [python, "-X", "utf8", worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log,
            text=True, encoding="utf-8", bufsize=1, env=env)
        self.replies = queue.Queue()
        self.engine = None           # what "ready" says runs BiRefNet and SAM
        self.engine_started = None   # (seconds after launch, reply), once it comes
        self._next_id = 1
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.strip()
            if line.startswith("{"):
                msg = json.loads(line)
                if msg.get("type") == "engine_started":
                    self.engine_started = (time.perf_counter() - self.t_spawn, msg)
                self.replies.put((time.perf_counter(), msg))
        self.replies.put((time.perf_counter(), {"type": "eof"}))

    def wait_for(self, types, rid=None, timeout=REPLY_TIMEOUT_S, seen=None, watch=None):
        """The first reply of one of `types` (for request `rid`, when given).

        Every reply on the way goes into `seen` as (time, reply), and to
        `watch(reply)`, which may raise to stop. An error for the request,
        or the worker ending, raises.
        """
        end = time.perf_counter() + timeout
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                raise TimeoutError(f"no {types} within {timeout} s")
            t, msg = self.replies.get(timeout=left)
            if seen is not None:
                seen.append((t, msg))
            if watch is not None:
                watch(msg)
            kind = msg.get("type")
            if kind == "eof":
                raise RuntimeError("the worker ended")
            if kind == "error" and (rid is None or msg.get("id") == rid):
                raise RuntimeError(f"worker error: {msg.get('message')}")
            if kind in types and (rid is None or msg.get("id") == rid):
                return t, msg

    def request(self, op, ends, timeout=REPLY_TIMEOUT_S, watch=None, **fields):
        """Send `op`; (seconds to its ending reply, that reply, every reply on the way)."""
        rid = self._next_id
        self._next_id += 1
        seen = []
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps({"op": op, "id": rid, **fields}) + "\n")
        self.proc.stdin.flush()
        t, msg = self.wait_for(ends, rid, timeout, seen, watch)
        return t - t0, msg, [(ts - t0, m) for ts, m in seen]

    def close(self, kill=False):
        """End the worker, and wait until its process is gone, so the next
        one never shares the GPU with it. `kill` ends it at once, mid-job."""
        try:
            if not kill:
                self.proc.stdin.write('{"op":"shutdown"}\n')
                self.proc.stdin.flush()
                self.proc.wait(30)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


class Results:
    """Timings by path: the cold run and the warm repeats."""

    def __init__(self):
        self.rows = {}          # path -> {"cold": s, "warm": [s...], "note": str}

    def add(self, path, seconds, cold=False, note=None):
        row = self.rows.setdefault(path, {"cold": None, "warm": [], "note": ""})
        if cold:
            row["cold"] = seconds
        else:
            row["warm"].append(seconds)
        if note:
            row["note"] = note

    def table(self):
        lines = ["| path | first s | warm median s | warm min s | warm max s | n | note |",
                 "|---|---:|---:|---:|---:|---:|---|"]

        def f(v):
            return "" if v is None else "%.3f" % v
        for path, row in self.rows.items():
            w = row["warm"]
            lines.append("| %s | %s | %s | %s | %s | %d | %s |" % (
                path, f(row["cold"]), f(statistics.median(w) if w else None),
                f(min(w) if w else None), f(max(w) if w else None), len(w), row["note"]))
        return "\n".join(lines)


def _grid_end(seen):
    """When Segment everything's grid of points was done, from its progress."""
    for t, m in seen:
        if (m.get("type") == "seg_progress" and m.get("phase") == "points"
                and m.get("done") == m.get("total")):
            return t
    return None


class BenchError(Exception):
    """Base for the runs this bench refuses to record."""


class NotOnTorchError(BenchError):
    """--engine torch, and the worker won't run these models on PyTorch."""

    def __init__(self, why):
        super().__init__(f"the worker won't run this on pytorch: {why}")
        self.why = why


def ready(w, args):
    """Wait for "ready"; under --engine torch, first make sure PyTorch runs
    the models, before any job could fall back to ONNX Runtime.

    A fallback isn't a slow run to record: on DirectML, birefnet-general
    peaks at about 10 GB of VRAM, which a shared desktop GPU may not have
    to spare. The in-app setting outranks BGBG_ENGINE, and a switched-off or
    missing PyTorch settles on ONNX Runtime before "ready", so both are asked.
    """
    t, msg = w.wait_for({"ready"})
    w.engine = msg.get("engine")
    if args.engine == "torch":
        if w.engine != "torch":
            raise NotOnTorchError(f"it settled on {w.engine} ({msg.get('engine_why')})")
        # Waits for PyTorch's start-up, as a job would.
        _, status, _ = w.request("engine_status", {"engine_status"})
        if status.get("state") != "ready" or status.get("failed"):
            raise NotOnTorchError(f"{status.get('state')}: {status.get('reason')} "
                                  f"{status.get('failed') or ''}".strip())
    return t, msg


def bench_start(w, res, info, args):
    """Launch to "ready". The first job goes out right after it, as the
    window sends one; under --engine torch, after PyTorch's start-up, which
    a BiRefNet job waits for anyway. PyTorch's start-up is recorded when its
    reply comes (bench_end)."""
    t, msg = ready(w, args)
    res.add("start: ready", t - w.t_spawn, cold=True)
    info.update(engine=msg.get("engine"), engine_why=msg.get("engine_why"),
                providers=msg.get("providers"))


def _wait_for_torch(w, res, args, out):
    """Start-up alone: PyTorch's start-up is the rest of it, when it runs."""
    if w.engine == "torch" and w.engine_started is None:
        w.wait_for({"engine_started"}, timeout=TORCH_START_TIMEOUT_S)


def bench_end(w, res, info):
    if w.engine_started is not None:
        t, started = w.engine_started
        res.add("start: PyTorch ready", t, cold=True,
                note=f"{started.get('state')} {started.get('label') or ''}".strip())
        info["torch"] = started.get("label") or started.get("state")


class FellBackError(BenchError):
    """PyTorch was asked to run BiRefNet, and the worker moved it to ONNX Runtime."""


# The notice a worker sends when PyTorch can't run BiRefNet, before it
# builds the ONNX Runtime session instead (worker.py's _torch_session).
_TORCH_REFUSED = "The PyTorch engine can't run this"


def _stay_on_torch(model, args):
    """A `watch` that stops when BiRefNet falls back to ONNX Runtime under
    --engine torch: at the notice that says so, which comes before the
    fallback's session is built, or else at its "device" reply. The caller
    then kills the worker at once (Worker.close(kill=True)).

    Not a slow run to record: on DirectML, birefnet-general peaks at about
    10 GB of VRAM, which a shared desktop GPU may not have to spare. A
    worker with BGBG_STRICT_ENGINE fails the job instead; this watch is for
    one from before that switch, such as a "before" run's.
    """
    def watch(m):
        if args.engine != "torch" or not model.startswith("birefnet"):
            return
        if m.get("type") == "notice" and _TORCH_REFUSED in (m.get("message") or ""):
            raise FellBackError(f"{model}: {m['message']}")
        if m.get("type") == "device" and m.get("engine") == "ort":
            raise FellBackError(f"{model} fell back to ONNX Runtime ({m.get('label')})")
    return watch


def _device_note(reply):
    d = reply.get("device") or {}
    return d.get("label") or d.get("provider") or ""


def bench_single(w, res, args, out):
    first = True
    for model in args.model:
        for i in range(args.repeats + 1):
            # As the window sends it: a keep_dir, for changing the background
            # later, no checkered preview, which it doesn't show, and PNGs only
            # it reads. A worker from before "preview" or "png" ignores them.
            dst = os.path.join(out, f"single-{model}-{i}.png")
            kept = os.path.join(out, f"kept-{model}-{i}")
            s, msg, _ = w.request("single", {"done_single"}, input=args.image, output=dst,
                                  model=model, alpha=False, bg="transparent",
                                  keep_dir=kept, preview=False, png="fast",
                                  watch=_stay_on_torch(model, args))
            if first:
                res.add("start: launch to the first Generate's result",
                        time.perf_counter() - w.t_spawn, cold=True, note=model)
                first = False
            res.add(f"single {model}", s, cold=(i == 0), note=_device_note(msg))
            res.add(f"single {model}: worker's own seconds", msg["seconds"], cold=(i == 0))
            # Changing the background: onto white, then back to transparent.
            for bg in ("#ffffff", "transparent"):
                name = "white" if bg != "transparent" else "transparent"
                s, _, _ = w.request("recomposite", {"recomposited"}, keep_dir=kept, bg=bg,
                                    output=os.path.join(out, f"live-{model}-{i}-{name}.png"),
                                    preview=False, png="fast")
                res.add(f"single {model}: background to {name}", s, cold=(i == 0))


def bench_batch(w, res, args, out):
    src = os.path.join(out, "batch-in")
    os.makedirs(src, exist_ok=True)
    ext = os.path.splitext(args.image)[1]
    files = []
    for k in range(args.batch_size):
        p = os.path.join(src, f"photo{k:02d}{ext}")
        shutil.copyfile(args.image, p)
        files.append(p)
    model = args.model[0]
    for i in range(args.repeats + 1):
        dst = os.path.join(out, f"batch-out-{i}")
        thumbs = os.path.join(out, f"batch-thumbs-{i}")
        s, msg, _ = w.request("batch", {"done_batch"}, files=files, input_dir=src,
                              output_dir=dst, thumbs=thumbs, model=model, alpha=False,
                              bg="transparent", format="png",
                              watch=_stay_on_torch(model, args))
        res.add(f"batch {model} x{len(files)}", s, cold=(i == 0), note=_device_note(msg))
        res.add(f"batch {model}: per image", s / len(files), cold=(i == 0))


def bench_seg(w, res, args, out):
    # The window unloads background removal when Segment is opened.
    w.request("unload", {"unloaded"}, scope="bg")
    for rung in args.sam:
        maskdir = os.path.join(out, f"masks-{rung}")
        for i in range(args.repeats + 1):
            # A fresh worker-side load the first time; then the same model again
            # encodes the next image only.
            s, msg, _ = w.request("seg_load", {"seg_ready", "seg_canceled"}, input=args.image,
                                  model=rung, maskdir=maskdir)
            res.add(f"seg {rung}: load+encode" if i == 0 else f"seg {rung}: encode",
                    s, cold=True if i == 0 else False, note=msg.get("label", ""))
        size = _image_size(args.image)
        cx, cy = size[0] / 2, size[1] / 2
        for i in range(args.repeats + 1):
            s, msg, _ = w.request("seg_refine", {"seg_mask"}, points=[[cx, cy, 1]])
            res.add(f"seg {rung}: click", s, cold=(i == 0))
        box = [size[0] * 0.25, size[1] * 0.25, size[0] * 0.75, size[1] * 0.75]
        for i in range(args.repeats + 1):
            s, msg, _ = w.request("seg_refine", {"seg_mask"}, box=box, draft=True)
            res.add(f"seg {rung}: box draft", s, cold=(i == 0))
        objects = None
        for i in range(args.everything_repeats + 1):
            s, msg, seen = w.request("seg_everything", {"seg_objects", "seg_canceled"},
                                     timeout=EVERYTHING_TIMEOUT_S)
            grid = _grid_end(seen)
            cold = i == 0
            res.add(f"seg {rung}: everything", s, cold=cold, note=f"{msg.get('count')} objects")
            if grid is not None:
                res.add(f"seg {rung}: everything, points", grid, cold=cold)
                res.add(f"seg {rung}: everything, after the grid", s - grid, cold=cold)
            objects = msg.get("objects") or []
        if objects:
            keep = [{"id": o["id"], "masks": [o["mask"]]} for o in objects[1:]]
            for i in range(args.repeats + 1):
                s, msg, _ = w.request("seg_set_objects", {"seg_objects"}, objects=keep)
                res.add(f"seg {rung}: set objects (one removed)", s, cold=(i == 0))
            masks = [o["mask"] for o in objects[:3]]
            # Save selection's extract, then the live preview's, which is only
            # for the window to read.
            for kind, fields in (("extract", {}), ("preview", {"png": "fast"})):
                for i in range(args.repeats + 1):
                    dst = os.path.join(out, f"{kind}-{rung}-{i}.png")
                    s, msg, _ = w.request("seg_extract", {"seg_extracted"}, masks=masks,
                                          input=args.image, bg="transparent", output=dst,
                                          **fields)
                    res.add(f"seg {rung}: {kind} 3 objects", s, cold=(i == 0))


def _image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def _git_head(repo):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", required=True, help="the worker's interpreter")
    ap.add_argument("--image", required=True)
    ap.add_argument("--engine", choices=["auto", "torch", "ort"], default="auto",
                    help="BGBG_ENGINE for the worker")
    ap.add_argument("--model", action="append", help="background-removal model, repeatable "
                    "(default birefnet-general)")
    ap.add_argument("--sam", action="append", help="SAM rung, repeatable (default large)")
    ap.add_argument("--paths", default="start,single,batch,seg")
    ap.add_argument("--repeats", type=int, default=3, help="warm runs after the cold one")
    ap.add_argument("--everything-repeats", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", help="where results go (default: a new temp folder)")
    ap.add_argument("--appdata", help="LOCALAPPDATA for the worker (default: under --out)")
    ap.add_argument("--repo", default=REPO,
                    help="the checkout whose worker runs (default: this one)")
    ap.add_argument("--json", help="append the results to this JSON-lines file")
    ap.add_argument("--label", default="", help="a name for this run, in --json")
    ap.add_argument("--compare", metavar="DIR",
                    help="then compare each result file, byte for byte, with the one at its "
                    "place in DIR, an earlier run's --out; exit 1 if any differs")
    args = ap.parse_args(argv)
    args.model = args.model or ["birefnet-general"]
    args.sam = args.sam or ["large"]
    args.image = os.path.abspath(args.image)
    paths = set(args.paths.split(","))
    out = os.path.abspath(args.out or tempfile.mkdtemp(prefix="bgbg-bench-"))
    os.makedirs(out, exist_ok=True)

    env = dict(os.environ)
    env["LOCALAPPDATA"] = os.path.abspath(args.appdata or os.path.join(out, "appdata"))
    env.pop("U2NET_HOME", None)            # the worker sets it under LOCALAPPDATA
    env["PYTHONUTF8"] = "1"
    if args.engine != "auto":
        env["BGBG_ENGINE"] = args.engine
    if args.engine == "torch":
        env["BGBG_STRICT_ENGINE"] = "1"

    info = {"head": _git_head(args.repo), "image": os.path.basename(args.image),
            "size": "%dx%d" % _image_size(args.image), "python": args.python,
            "label": args.label}
    res = Results()
    worker = os.path.join(args.repo, "src", "bgbg", "worker.py")
    with open(os.path.join(out, "worker.log"), "a", encoding="utf-8") as log:
        # A fresh worker for each path, one after the other, so each path's
        # first run is cold: its model's load and first-use kernels included.
        steps = [("single", bench_single), ("batch", bench_batch), ("seg", bench_seg)]
        steps = [s for s in steps if s[0] in paths] or [("start", _wait_for_torch)]
        for i, (_name, bench) in enumerate(steps):
            w = Worker(args.python, worker, env, log)
            kill = True                    # on any failure, end it at once
            try:
                if i == 0:
                    bench_start(w, res, info, args)
                else:
                    ready(w, args)
                bench(w, res, args, out)
                if i == 0:
                    bench_end(w, res, info)
                kill = False
            finally:
                w.close(kill=kill)

    print("; ".join(f"{k}: {v}" for k, v in info.items() if v))
    print(res.table())
    print(f"results in {out}")
    if args.json:
        with open(args.json, "a", encoding="utf-8") as f:
            f.write(json.dumps({**info, "rows": res.rows, "out": out}) + "\n")
    if args.compare and _compare_results(out, os.path.abspath(args.compare)) is Match.DIFFERENT:
        return 1


class Match(enum.Enum):
    """How two runs' result files compare."""

    IDENTICAL = "identical"
    DIFFERENT = "different"    # a file differs, or is in one run only


# Segment names some files at random (a uuid4's hex: its mask crops and mattes), so two
# runs of the same work never share those names. Such a file is known by its content.
_RANDOM_STEM = re.compile(r"[0-9a-f]{32}")


def _results(out):
    """A run's result files, as {the key that names it across runs: its path under `out`}.

    The key is the path, or for a randomly named file, its folder, a hash of its
    content and its suffix. All but the run's log and its LOCALAPPDATA.
    """
    found = {}
    for root, dirs, files in os.walk(out):
        dirs[:] = [d for d in dirs if os.path.join(root, d) != os.path.join(out, "appdata")]
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), out)
            stem, suffix = os.path.splitext(name)
            key = rel
            if _RANDOM_STEM.fullmatch(stem):
                with open(os.path.join(root, name), "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                key = os.path.join(os.path.relpath(root, out), f"<content {digest}>{suffix}")
                while key in found:      # the same content twice: each one counts
                    key += "+"
            found[key] = rel
    found.pop("worker.log", None)
    return found


def _compare_results(out, other):
    """Whether two runs hold the same result files, byte for byte; prints those that don't."""
    ours, theirs = _results(out), _results(other)
    shared = ours.keys() & theirs.keys()
    differ = sorted(key for key in shared
                    if not filecmp.cmp(os.path.join(out, ours[key]),
                                       os.path.join(other, theirs[key]), shallow=False))
    for key in differ:
        print(f"differs: {ours[key]}")
    for key in sorted(ours.keys() - theirs.keys()):
        print(f"only in this run: {ours[key]}{_by_content(key, ours)}")
    for key in sorted(theirs.keys() - ours.keys()):
        print(f"only in {other}: {theirs[key]}{_by_content(key, theirs)}")
    match = Match.IDENTICAL if ours.keys() == theirs.keys() and not differ else Match.DIFFERENT
    print(f"compared {len(shared)} result files with {other}: {match.value}")
    return match


def _by_content(key, results):
    """A note for a file matched by its content, which no file in the other run has."""
    return "" if key == results[key] else " (no file with its content there)"


if __name__ == "__main__":
    sys.exit(main())
