# uidrive: drive the real window from a script

`tools/uidrive.py` starts a bg-be-gone test instance, acts on its window, and writes what it saw to a session folder: screenshots, state dumps, recordings of every painted frame, and an analysis of them. It's for development and for AI coding tools checking a UI change; it's Windows only.

The app side is `src/bgbg/automation.py`. It's off unless the app starts with `--automation-port=N`, which only `uidrive.py` passes.

## What a run looks like

```
python -X utf8 tools/uidrive.py run SCRIPT.json --worker-python WORKER_PY --out SESSION
```

- **Run it with the GTK Python** (the one with PyGObject, GTK 4 and libadwaita): it's the app's Python too unless `--python` names another.
- **`--worker-python`** is a Python with the worker's packages (a CPU onnxruntime venv keeps the GPU free).
- **`--tree`** picks the checkout to run, this one by default. The tree needs `automation.py`, `rawpng.py` and the hook in `app.py`.
- **`--models DIR`** hard-links an existing models folder into the instance, so nothing downloads. Hard links need the same drive: put `--scratch` there too.

Each instance gets its own application id, port, `LOCALAPPDATA`, `XDG_*` folders and temp folder. A bg-be-gone already running is never reached: it has no automation port. Several instances run at once.

**Each instance also gets its own stand-in GitHub** (`tests/releaseserver.py`), named by `BGBG_UPDATE_ORIGIN`, so its update check never reaches github.com. By default the stand-in has no release, and the check finds nothing. `--release v1.5.0` makes it name one, with the notes of `--release-notes METAINFO` (the tree's metainfo by default). A checkout shows the marker only; `--env BGBG_INSTALL_KIND=windows-release` makes it act as a release install, banner and dialog included. Both variables are for development and tests only. `--env BGBG_INSTALL_KIND=appimage --env APPIMAGE=<a scratch file>`, with `--release-assets` serving a stand-in AppImage, makes Update replace that file as an AppImage replaces itself.

**The worker starts as an installed bg-be-gone starts it** (`plat.worker_env()`), from the environment `uidrive.py` runs in. On Windows nothing sets a GPU override: a ROCm worker's PyTorch is built for one card target, so `--worker-python` must be one built for this card. When the worker can't run on the GPU ("device kernel image is invalid"), the session stops at its next step with that line from the worker's log or a find's marker (`GpuError`), instead of leaving finds failing one by one. A fault the worker recovers from doesn't stop it: when the log says, within 60 s of the fault, that a fresh GPU session ran the model or that it runs on the CPU until bg-be-gone restarts, the session goes on. Its end waits out those 60 s.

| Option | Default | Meaning |
| --- | --- | --- |
| `--desktop` | `hidden` | `hidden`: a desktop of its own, never on screen. `real`: the user's screen. |
| `--input` | `posted` | `posted`: the app posts mouse and key messages to its own window. `real`: the real mouse and keyboard (below). |
| `--renderer` | `cairo` | `cairo`: software drawing, no GPU. `app`: whatever the app picks (its GPU path on Windows). |
| `--size` | `1300x820` | The window's size, through its settings file. |
| `--setting KEY=JSON` | | Any other `settings.json` value for the instance. |
| `--env NAME=VALUE` | | An environment variable for the instance, e.g. `GDK_DEBUG=events` to log every event GDK makes (in `app.out`, once the instance closes). |
| `--release TAG` | none | The latest release the instance's stand-in GitHub names, e.g. `v1.5.0`. |
| `--release-notes METAINFO` | the tree's | The metainfo file the stand-in serves as that release's notes. |
| `--release-latency SECONDS` | `0` | How long the stand-in waits before each answer, so a recording started after launch catches the banner rising. |
| `--release-assets DIR` | none | A folder whose files the stand-in serves as the release's downloads, e.g. a stand-in AppImage and its `SHA256SUMS`. |
| `--release-raw DIR` | none | A folder standing in for the repository at the release's tag, as `raw.githubusercontent.com` serves it, e.g. `packaging/locks/`. |
| `--release-pace` | `whole` | `slow`: the stand-in sends each download in small pieces, so its progress shows. |
| `--keep`, `--attach PORT` | | Leave the instance running; drive one already running. |

The last line printed is the session folder.

## Scripts

A script is a JSON list of steps, each one key:

```json
[
 {"goto": "segment"},
 {"open": "C:/images/shapes.png"},
 {"idle": {"timeout_ms": 120000}},
 {"screenshot": "opened"},
 {"click": {"image": [270, 290]}},
 {"record": "box"},
 {"drag": [{"image": [500, 140]}, {"image": [840, 400]}], "ms": 500},
 {"idle": {"timeout_ms": 120000}},
 {"record": "stop"},
 {"click": {"widget": {"text": "Find all objects"}}},
 {"idle": {"timeout_ms": 300000}},
 {"screenshot": "found-all"},
 {"state": "end"}
]
```

| Step | Does |
| --- | --- |
| `open`, `goto` | Open a file; show a page (`single`, `batch`, `segment`). No input events. |
| `idle` | Wait until no worker request or job is out and nothing painted for `quiet_ms` (300). `"check": false` goes on after `timeout_ms` instead of failing. |
| `screenshot`, `state`, `tree` | Save `NNN-name.png`, the app's state, or the widget tree. |
| `click` | A place; `button`, `mods` (`["ctrl"]`), `count` (2 for a double click). |
| `drag` | Press at the first place, move through the rest in `ms`, release at the last. `mods` held throughout. |
| `hover` | Move through places in `ms`, no button. |
| `key`, `text`, `wheel` | `{"key": "z", "mods": ["ctrl"]}`, `{"key": "Escape"}`; text by characters; `{"wheel": PLACE, "notches": 2}`: one wheel message a notch, positive away from you (on Segment, a zoom step in each). |
| `zoom` | `{"zoom": 4, "at": [x, y]}`: set a canvas's zoom (1 fits the image), centered on an image pixel, for close-ups. `"view": "source"` for Single's. |
| `activate` | Do what a click does, without input: toggles a switch, presses a button. `"select": "large"` picks a combo row's entry. |
| `action` | Run a named action, as its menu item would: `{"action": "seg.combine"}`. |
| `record` | `{"record": "name"}` starts recording into its own folder; `{"record": "stop"}` stops and analyzes. |
| `sleep_ms`, `input` | A pause; raw input events (as the protocol takes them). |

A place is one of:
- `{"image": [x, y]}`: a pixel of the open image on Segment's Source canvas (`"view": "source"` for Single's).
- `{"widget": SELECTOR}`: the center of a widget.
- `{"client": [x, y]}`: a window pixel.

A selector names widgets by any of: `text` (an exact label, title, subtitle or tooltip), `contains` (part of one, any case), `type` (`GtkButton`, `AdwSwitchRow`), `name`, `class` (a CSS class), `path` (as `tree` prints it), or a property (`"active": true`). `index` picks among several matches. `"visible": "any"` includes widgets not on screen.

> Add `"type"` when a label repeats: `{"text": "Segment"}` also matches the tab's inner label.

## The session folder

| File | Holds |
| --- | --- |
| `NNN-name.png` | Screenshots, rendered by the window's own renderer, open popovers (menus, dropdown lists) included. |
| `NNN-name.json` | State dumps: page, worker, busy reasons, and Segment's rows, finds (`slots`), markers, mode, undo, and its canvas's zoom, pan and held Space (`view`; Result's in `result_view`). |
| `NNN-name/` | A recording: `frames/`, `frames.json`, `contact.png`, `video.mp4` (when `ffmpeg` is on PATH). |
| `steps.jsonl`, `protocol.jsonl` | Each step with its time; every request and reply. |
| `app.out` | The app's output. |

`frames.json` has:
- **gaps:** each frame-to-frame time, minus what capturing the frame before cost. Over 16.7 ms is `late`, over 33.3 ms `janky`, 250 ms or more `rest` (the app had nothing to draw).
- **input_to_paint:** for each mouse event, the first frame whose pixels changed in the widget under the pointer, and how long after the event it painted.
- **capture_ms:** what capturing cost the app per frame.

> **Recording slows the app.** Under Cairo a captured frame costs 20 to 60 ms. Frames are half size by default (`"shrink": 1.0` for full size). For timing numbers, record with `"capture": "times"`: no pixels, no cost.

`contact.png` tiles 16 evenly spaced frames, each labeled with its number and time, so one image shows an animation's motion.

## Before and after

`uidrive.py compare BEFORE AFTER --out DIR` puts two sessions side by side:
- **Screenshots** taken at steps of the same name: one `before | after` picture each.
- **Recordings** of the same name: their contact sheets side by side, and with `ffmpeg` on PATH an MP4 (H.264) and a GIF of both playing at their real timing. The GIF shrinks until it's under 8 MB, so a PR body can show it inline.
- **`--crop x,y,w,h`** cuts both to one region, in screenshot pixels.

`uidrive.py run SCRIPT --baseline main` does it in one go. It checks out `main` into a worktree in uidrive's temp folder (adding the automation server when `main` predates it), runs the script there as `before/` and on `--tree` as `after/`, and writes `compare/`.

`uidrive.py diff SESSION_A SESSION_B` compares the screenshots two sessions took at steps of the same name: changed pixels, their box, and a picture with the changes in magenta.

## Input, and what reaches GTK

**Posted (default).** The server posts Win32 messages to its own window, paced on the main loop. Nothing touches the real cursor or the focus. Checked by `tests/test_automation_gtk.py`:

| Input | Reaches GTK as |
| --- | --- |
| click | press and release; buttons click |
| drag, with Ctrl or Shift held | drag-begin, updates, drag-end, with the modifier in the event state |
| hover | motion, enter |
| wheel | scroll |
| keys, Ctrl+key, Escape | key presses with their modifiers |

`text` steps post characters (WM_CHAR); no test checks them yet.

> **HACK:** GDK reads three things from the real mouse that a posted message doesn't change. In a driven instance only, the server makes each agree with the posted input:
> - **Where the pointer is:** GDK stamps each message with the real cursor's position, so GTK saw every posted move leave again and clicks went nowhere. GDK's cursor queries answer with the posted pointer instead (`follow_posted_pointer()`).
> - **The mouse-leave:** Windows sends one because the real cursor isn't over the window. The server drops it (`keep_pointer_inside()`).
> - **Which buttons and modifiers are down:** GDK reads them from the GTK thread's key state, for modifiers and for the motion it makes up during a press. Without the button there, GTK canceled the click. The server sets that state while it holds a button or modifier (`set_keys_down()`).
>
> The real fix would be an input API in GTK, which GTK 4 doesn't have on Windows (it dropped `gdk_test_simulate_*`). Real input (`--input real`) needs none of this.
>
> `input` replies list what GTK saw (`seen`): each press, release and key, and the widget it landed on. A click that did nothing there is the app's; one missing there is the driver's.

**Real (`--input real`).** `SendInput` moves the real mouse and keyboard, for a last check of how it feels.
- **One session at a time:** a system-wide mutex; the next waits (`--lock-timeout`).
- **The instance comes to the front first.** No event is sent while another process's window is in front.
- **You can take the mouse back:** moving it yourself, or into a screen corner, stops the session.
- **Held keys and buttons are let go** when the session ends, failed or not.
- It needs `--desktop real`.

## Other commands

| Command | Does |
| --- | --- |
| `launch [options]` | Start an instance and print its port; `run --attach PORT` drives it. |
| `call PORT OP [JSON]` | One protocol request, e.g. `call 50123 tree`. |
| `stop PORT` | Close an instance this tool started. |
| `analyze RECORDING` | Redo a recording's analysis. |
| `hidden --log FILE -- CMD...` | Run a command on a hidden desktop, e.g. the GTK tests. |

GTK tests on a hidden desktop:

```
python -X utf8 tools/uidrive.py hidden --log gtk.log -- python -X utf8 -m pytest tests/test_automation_gtk.py -q
```
