import pyautogui

from src.aim.find_the_position_in_screen import get_center, get_screen_position


def ctrl_left_click(x: int, y: int) -> None:
    pyautogui.moveTo(x, y, duration=0, _pause=False)
    pyautogui.keyDown("ctrl", _pause=False)
    try:
        pyautogui.click(button="left", _pause=False)
    finally:
        pyautogui.keyUp("ctrl", _pause=False)


def click_box_center(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int]:
    center_x, center_y = get_center(x1, y1, x2, y2)
    screen_x, screen_y = get_screen_position(
        center_x,
        center_y,
        offset_x,
        offset_y,
    )
    ctrl_left_click(screen_x, screen_y)
    return screen_x, screen_y