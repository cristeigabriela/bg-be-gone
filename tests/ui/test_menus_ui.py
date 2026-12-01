"""Every menu in the window opens at the full size of its content, driven for real.

Menu buttons are found from the widget tree on each page, so a new one is
covered without editing this file; the right-click menus are opened by hand.
Each open menu must show all of its content: no scrollbar, no row cut off.
"""

from __future__ import annotations

from typing import Any

from drive import BLUE, PURPLE, RED, SUBJECT, Page

# How long a menu may take to open: it pops up once GTK has built its rows.
OPEN_TIMEOUT_S = 10.0
# Logical pixels a row may sit past its menu's edge from rounding alone.
ROUNDING_PX = 1.0


def nodes(node: dict[str, Any]):
    """``node`` and every node under it, depth first."""
    yield node
    for child in node.get("children", []):
        yield from nodes(child)


def open_menus(app) -> list[dict[str, Any]]:
    """Every PopoverMenu on screen now, as the widget tree has it."""
    tree = app.client.request("tree", visible="mapped")["tree"]
    return [n for n in nodes(tree) if n["gtype"] == "GtkPopoverMenu" and n.get("mapped")]


def clipped(menu: dict[str, Any]) -> list[str]:
    """What ``menu`` doesn't show of itself; empty when it shows everything."""
    inside = list(nodes(menu))
    scrolled = next(n for n in inside if n["gtype"] == "GtkScrolledWindow")
    content = next(n for n in nodes(scrolled) if n["gtype"] == "GtkStack")
    sx, sy, sw, sh = scrolled["logical"]
    problems = []
    if content["logical"][2:] != scrolled["logical"][2:]:
        problems.append(f"content {content['logical'][2:]} in a view of {[sw, sh]}")
    problems += [
        f"a {bar['classes'][0]} scrollbar"
        for bar in inside
        if bar["gtype"] == "GtkScrollbar" and bar.get("mapped")
    ]
    for label in (n for n in inside if n["gtype"] == "GtkLabel" and "logical" in n):
        x, y, w, h = label["logical"]
        if x + w > sx + sw + ROUNDING_PX or y + h > sy + sh + ROUNDING_PX:
            problems.append(f"{label.get('label', '')!r} cut off")
    return problems


def check_menu(app, open_it, what: str) -> None:
    """Open a menu with ``open_it()``, assert it shows all of itself, and close it."""
    open_it()
    menus = app.wait_for(lambda: open_menus(app), OPEN_TIMEOUT_S, f"{what} opening")
    app.session.screenshot(what)
    for menu in menus:
        assert clipped(menu) == [], f"{what} must show all of itself"
    app.session.key("Escape")
    app.wait_for(lambda: not open_menus(app), OPEN_TIMEOUT_S, f"{what} closing")


def check_menu_buttons(app, page: str) -> int:
    """Open each menu button on screen; return how many held a menu."""
    buttons = app.session.find({"type": "GtkMenuButton"})
    menus = 0
    for button in buttons:
        app.session.click({"widget": {"path": button["path"]}})
        opened = _wait_any(app)
        if opened:
            menus += 1
            name = button.get("tooltip_text") or button.get("icon_name") or button["path"]
            app.session.screenshot(f"{page} {name}")
            for menu in opened:
                assert clipped(menu) == [], f"{name}'s menu ({page}) must show all of itself"
        # A plain popover (Output's) closes the same way.
        app.session.key("Escape")
        app.quiet()
    return menus


def _wait_any(app) -> list[dict[str, Any]]:
    try:
        return app.wait_for(lambda: open_menus(app), OPEN_TIMEOUT_S, "a menu opening")
    except AssertionError:
        return []  # a button with a plain popover, not a menu


def test_every_menu_opens_at_the_full_size_of_its_content(app):
    window = app()
    window.open_on(Page.SEGMENT)
    for pixel in (RED, BLUE, PURPLE):
        window.find_at(pixel)
    window.wait_rows(3)
    window.quiet()

    button_menus = check_menu_buttons(window, "segment")
    check_menu(
        window,
        lambda: window.session.click({"image": PURPLE}, button="right"),
        "the canvas menu, low",
    )
    check_menu(
        window,
        lambda: window.session.click({"image": RED}, button="right"),
        "the canvas menu, high",
    )
    check_menu(
        window,
        lambda: window.session.click(
            {"widget": {"type": "GtkLabel", "text": "Object 3"}}, button="right"
        ),
        "a row's menu",
    )

    window.open_on(Page.SINGLE, SUBJECT)
    window.quiet()
    button_menus += check_menu_buttons(window, "single")
    check_menu(
        window,
        lambda: window.session.click({"image": [100, 100], "view": "source"}, button="right"),
        "Single's view menu",
    )

    assert button_menus >= 2, "the ☰ menu and the Objects list's ⋮ are menu buttons at least"
