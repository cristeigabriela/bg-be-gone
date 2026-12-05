# Working on bg-be-gone

Notes for AI coding tools and people alike. The README covers what the app does and how to install it from source.

## Layout

- `src/bgbg/app.py`: the GTK 4 / libadwaita window. It runs on the system Python with PyGObject (MSYS2's on Windows).
- `src/bgbg/worker.py`: the model process, in its own virtual environment. The window talks to it in line-delimited JSON.
- `src/bgbg/segment_*.py`: the Segment page. Its behavior (`segment_binding`, `segment_controller`, `segment_document`) is plain Python, tested without GTK.
- `tools/uidrive.py`: drives the real window from a script (`tools/uidrive.md`).

## Checks

What CI runs, so run them before calling a change done:

| Check | Command |
| --- | --- |
| Lint | `ruff check src tests` |
| Syntax | `python -m compileall -q src` |
| Unit tests | `python -m pytest tests -q` |

- **The worker's tests need its packages** (rembg, onnxruntime): run pytest with the worker's Python, or one with `rembg[cpu]` and `pi-heif`.
- **CI splits the unit tests across three runners** with `--shard K/N` (`tests/shard.py`). To rerun one shard's tests, pass the same `--shard` on the same OS: the share depends on which tests are collected.
- **GTK tests skip without GTK and a display.** Run them with the GTK Python. On Windows, run them on a hidden desktop, so no window takes the focus:

  ```
  python -X utf8 tools/uidrive.py hidden --log gtk.log -- python -X utf8 -m pytest tests/test_segment_page_gtk.py tests/test_automation_gtk.py -q
  ```

## UI changes

A change to what the window shows or how it reacts isn't done until it has been driven in the real window. That covers `app.py`, the Segment page (`segment_page`, `segment_canvas`, `segment_rows`, `segment_words`), `viewer.py`, `batchpage.py`, `widgets.py` and any CSS.

1. **Run the UI suite** (`tests/ui/`, below).
2. **Drive the changed flow** with `tools/uidrive.py`, in a window of 1460×845 and one of 1920×1032 (`--size`).
3. **Look at what it recorded:** the screenshots, and for anything that moves, the recording's `contact.png` and `frames.json` (slow frames, input-to-paint).
4. **Compare with `main`:** `uidrive.py run SCRIPT --baseline main` runs the same script on both and writes before | after pictures of each screenshot, and an MP4 and a GIF of each recording.
5. **Put them in the PR's Testing section:** the before | after pictures that show the change, the GIF for anything that moves (GitHub shows a GIF inline, not an MP4), and the frame numbers that matter.

- **Menus come from `menus.py`.** Its menus open at their content's full size; GTK's own clipped. `tests/test_menus_scan.py` fails on a menu made anywhere else, and `tests/ui/test_menus_ui.py` opens every menu button it finds, so a new menu is covered.

While driving:
- **Hidden desktop and posted input are the defaults; keep them.** They leave the mouse, the keyboard focus and the screen alone, and several runs can go at once. Use `--input real` only for a last check of how it feels, on a machine nobody is using.
- **Never touch the clipboard.** A hidden desktop shares it with the user's.
- **Never drive a bg-be-gone someone is running.** `uidrive.py` starts its own instances, each with its own application id and folders; drive only those.

`tools/uidrive.md` has the options, the script steps, and what each file in a session means.

### The UI suite

`tests/ui/` holds one test per promise the window makes, each driving a fresh instance. It is skipped unless asked for:

```
python -X utf8 -m pytest tests/ui --ui --ui-worker-python <worker python> -q
```

- **Run it with the GTK Python,** on Windows, ideally through `tools/uidrive.py hidden` as above.
- **`--ui-worker-python`** is the worker's interpreter, e.g. `%LOCALAPPDATA%\bg-be-gone\worker\python.exe` after `install.ps1`. Its timings are tuned for a CPU worker, where the model (MobileSAM) loads in seconds. A GPU worker works too, but its first SAM load can take minutes (MIOpen tunes kernels on ROCm); tests wait up to 15 minutes for it.
- **`--ui-models <folder>`** hard-links an existing models folder in, so nothing downloads. Hard links need one drive: give `--ui-scratch <folder>` on the models' drive too.
- **CI runs it** in `ui.yml`, on a CPU worker and a 1920×1080 screen (`tools/set-screen-size.ps1`: a runner's 1024×768 cuts the windows down).
  - **When:** on PRs that change `src/`, `tests/ui/` or what the suite runs on, and on `main`. Any other branch runs it by hand: `gh workflow run ui.yml --ref <branch>`.
  - **Two runners** take half the tests each (`--shard 1/2` and `--shard 2/2`).
  - **When a shard fails,** its `ui-sessions-<shard>` artifact holds each test's session folder and `ui.log`. A failed test's folder ends with a screenshot and a state dump of where it stopped (`NNN-failed`).
- **Its tests assert on what the app reports:** rows, finds, markers, widget visibility and sizes, frame timings. Never on pixels.

## Releases

**A release is a version-bump PR, a tag, and notes written by hand.** Only the maintainer decides when one goes out: an AI coding tool asks before the bump, the tag and the publish.

### Steps

1. **The bump PR,** on a branch `release/vX.Y.Z`, titled "Set the version to X.Y.Z". It changes six places, as [#115](https://github.com/cristeigabriela/bg-be-gone/pull/115) did:

   | File | Line |
   | --- | --- |
   | `install.ps1` | `$Version = 'X.Y.Z'` |
   | `packaging/build-appimage.sh` | `VERSION="${VERSION:-X.Y.Z}"` |
   | `pyproject.toml` | `version = "X.Y.Z"` |
   | `src/bgbg/app.py` | `CODE_VERSION = "X.Y.Z"` |
   | `uv.lock` | the `bg-be-gone` package's `version`, not another package's |
   | `data/io.github.cristeigabriela.BgBeGone.metainfo.xml` | a new `<release>` entry, first in `<releases>` |

2. **The metainfo entry is what users read in the app.** "What's new" shows it after an update, and the update dialog before one. Write it for them: one plain `<p>`, then a short `<ul>` when there's more than one change. `tools/check_release_notes.py --version X.Y.Z` must pass; the release job runs it too, and fails a release whose entry is missing or that drops an older one.
3. **Merge, then tag the merge commit:** `git tag -a vX.Y.Z -m "bg-be-gone X.Y.Z"` and push the tag. `release.yml` builds the downloads and publishes the release, with GitHub's generated list of merged PRs as its notes.
4. **Put the notes on top of that list,** keeping it below them (see the structure below): `gh release edit vX.Y.Z --notes-file <notes>`.
5. **Check the release:** exactly the three downloads plus `SHA256SUMS`, and every name in `SHA256SUMS`.
6. **The wiki,** when a release changes what a page describes (`Using-bg-be-gone`, `Hotkeys`, `GPU-support`, the install pages).

### The notes

Every release follows the same shape. Read the closest example before writing one:

| Release | Shows |
| --- | --- |
| [v1.4.0](https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.4.0) | A feature release: a section per feature, each with its GIF, a table of downloads |
| [v1.3.0](https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.3.0) | Before and after pictures over black, a table of levels, credits for art |
| [v1.2.0](https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.2.0) | A big release: a contents line, and measured before and after tables |
| [v1.2.2](https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.2.2) | A patch release: one fix, "What changed", "Updating" |

- **First, one bold sentence** saying what the release brings, then one or two plain ones.
- **Right under it, a picture or a GIF** of the headline change. Every release has pictures; a patch release with nothing to show is the only exception.
- **A `##` section per feature,** opening with a bold line on how to use it, then its picture, then a few bullets.
- **Pictures show the release as users get it:** real version numbers and real notes, never a test build's "9.9.0" or a stand-in's text. Record them with `tools/uidrive.py`, and upload them to `cristeigabriela/pr-assets` under `bg-be-gone/release-X.Y.Z/`, linked by commit SHA. A PR's pictures can be reused when they already show the real thing.
- **Credit any art or photo** in a `>` line under it.
- **Tables for comparisons:** downloads, levels, before and after numbers.
- **`## Fixed`** for bugs users could have hit, one bullet each.
- **No `## Updating` section:** since 1.5.0, bg-be-gone updates itself. Add one only when a release needs a step by hand, and keep it to a line or two.
- **Then `---`, and GitHub's generated "What's Changed" list,** with its "Full Changelog" link.
