"""The window's look: its CSS, and the CSS classes code picks.

The pages' widgets name these classes (`.pill`, `.action-bar`, ...); the
look of each lives here, loaded once for the whole display.
"""

from engines.describe import Vendor

# The device dot's style for each vendor; the label beside it names the device too.
VENDOR_CSS = {
    Vendor.NVIDIA: "dev-nvidia",
    Vendor.AMD: "dev-amd",
    Vendor.DIRECTML: "dev-dml",
    Vendor.CPU: "dev-cpu",
}


CSS = """
/* bg-be-gone — playful, Apple-ish polish */
.view-frame {
  background: #17171a;
  border-radius: 16px;
  box-shadow: 0 10px 30px alpha(black, 0.35);
}
.zoom-badge {
  background: alpha(black, 0.5); color: white; border-radius: 999px;
  padding: 2px 10px; margin: 10px; font-size: 0.78em;
}
.cursor-badge {
  background: alpha(black, 0.72); color: white; border-radius: 999px;
  padding: 3px 11px; font-size: 0.8em;
  box-shadow: 0 3px 10px alpha(black, 0.35);
}
.canvas-hint {
  background: alpha(black, 0.72); color: white; border-radius: 999px;
  padding: 6px 16px; font-size: 0.92em;
  box-shadow: 0 3px 12px alpha(black, 0.35);
}
.panel-title { font-weight: 700; opacity: 0.85; letter-spacing: 0.2px; }

.statusbar { min-height: 26px; font-size: 0.9em; }
.statusbar .dev-dot { min-width: 10px; min-height: 10px; }

.action-bar {
  padding: 8px;
  border-radius: 18px;
  background: alpha(@window_bg_color, 0.6);
  box-shadow: 0 1px 2px alpha(black, 0.15), inset 0 1px 0 alpha(white, 0.03);
}
.status-label { font-size: 0.92em; }

/* libadwaita's own button transition (focus ring, colour, shadow: 200 ms,
   ease-out), plus the press. A transition list replaces libadwaita's whole,
   so without them a pill's hover colour and focus ring would snap. */
button.pill {
  border-radius: 999px;
  padding: 6px 16px;
  transition: outline-color 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              outline-width 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              outline-offset 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              background 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              box-shadow 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              transform 120ms cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
button.pill:hover { box-shadow: 0 3px 10px alpha(black, 0.22); }
button.pill:active { transform: scale(0.96); }
/* The glow fits in its action bar's 8px padding: offset + blur <= 8px. A wider
   one spilled past the bar, and the bar's edge cut it off in a hard line. */
button.suggested-action.pill { box-shadow: 0 1px 7px alpha(@accent_bg_color, 0.75); }
/* A button that can't be pressed doesn't glow as if it could. */
button.pill:disabled, button.suggested-action.pill:disabled { box-shadow: none; }

.empty-title { font-size: 1.25em; font-weight: 700; }
/* An empty canvas's words sit on the image well (.view-frame), which stays dark in
   both color schemes so a photo and its checkerboard look the same in either. So
   they're light in both too: the light scheme's dark text didn't read on it. */
.empty-state, .empty-title { color: @light_1; }
.empty-hint { opacity: 0.62; }
.tip-banner { font-size: 0.94em; }

/* device indicator dot — vendor coloured */
.dev-dot {
  min-width: 11px; min-height: 11px; border-radius: 999px;
  background: #8a8a8a; box-shadow: 0 0 0 2px alpha(black, 0.15);
}
/* The dot says a GPU is working, the label names it: never red against green,
   which reads as an error to a colourblind eye. */
.dev-nvidia, .dev-amd, .dev-dml { background: #0a84ff; box-shadow: 0 0 8px alpha(#0a84ff, 0.6); }
.dev-cpu    { background: #9aa0a6; }

/* footer progress (ProgressMotion): a sheen sweeps the filled part while work
   runs, when GTK draws on the GPU; with no fraction yet, a pulse sweeps the
   whole bar. Accent only. */
progressbar.footer-progress > trough > progress { background-repeat: no-repeat; }
progressbar.footer-progress.running.sheen > trough > progress {
  background-image: linear-gradient(90deg, alpha(white, 0), alpha(white, 0.45), alpha(white, 0));
  background-size: 48px 100%;
  animation: footer-sheen 1.6s ease-in-out infinite;
}
@keyframes footer-sheen {
  from { background-position: -48px 0; }
  to   { background-position: 200px 0; }
}
progressbar.footer-progress.unknown > trough > progress {
  background-color: alpha(@accent_bg_color, 0.3);
  background-image: linear-gradient(90deg, alpha(@accent_bg_color, 0), @accent_bg_color,
                                    alpha(@accent_bg_color, 0));
  background-size: 64px 100%;
  animation: footer-pulse 1.2s ease-in-out infinite alternate;
}
@keyframes footer-pulse {
  from { background-position: -24px 0; }
  to   { background-position: 110px 0; }
}

/* The main menu's color-scheme row (colorscheme.py), drawn as GNOME Text
   Editor draws its own: each circle previews its scheme in libadwaita's palette,
   and the chosen one gets an accent ring and a check mark, a shape as well as a color. */
.scheme-switcher { margin: 6px 6px 9px; }
.scheme-switcher checkbutton {
  min-width: 44px; min-height: 44px; padding: 1px; border-radius: 999px;
  background-clip: content-box;
  box-shadow: inset 0 0 0 1px alpha(currentColor, 0.2);
}
.scheme-switcher checkbutton:checked { box-shadow: inset 0 0 0 2px @accent_bg_color; }
.scheme-switcher checkbutton.follow {
  background-image: linear-gradient(to bottom right, @light_1 49.99%, @dark_4 50.01%);
}
.scheme-switcher checkbutton.light { background-color: @light_1; }
.scheme-switcher checkbutton.dark { background-color: @dark_4; }
.scheme-switcher checkbutton radio {
  -gtk-icon-source: none; border: none; box-shadow: none; background: none;
  min-width: 12px; min-height: 12px; padding: 2px;
  transform: translate(27px, 14px);
}
.scheme-switcher checkbutton radio:checked {
  -gtk-icon-source: -gtk-icontheme("object-select-symbolic");
  background-color: @accent_bg_color; color: @accent_fg_color;
}

/* Source | Result: the handle is the gap between the two cards, with no line.
   It keeps a 12 px grab area and the resize cursor; hovering or dragging it
   shows a short grip, a shape rather than a colour change. */
paned.card-split > separator {
  min-width: 12px;
  background: none;
  box-shadow: none;
  border: none;
}
paned.card-split > separator:hover,
paned.card-split > separator:active {
  background-image: image(alpha(@window_fg_color, 0.35));
  background-size: 4px 40px;
  background-position: center;
  background-repeat: no-repeat;
}
/* GPU support's "✓ Installed": blue, never green, so it reads as good for every eye. */
.gpu-good { color: @blue_3; font-weight: bold; }
"""
