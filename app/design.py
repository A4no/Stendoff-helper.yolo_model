import ctypes
import sys
import time
import tkinter as tk
from ctypes import wintypes
from tkinter import ttk

from mss.exception import ScreenShotError

from src.aim.fire import click_box_center
from src.model_predictions import Detection, ModelPredictions
from src.screen_record import ScreenFrame, ScreenRecorder


TARGET_CLASS_BY_TEAM = {
    "ct": "head_of_t",
    "t": "head_of_ct",
}
CLICK_INTERVAL_SECONDS = 0.1


def target_class_for_team(team: str) -> str:
    try:
        return TARGET_CLASS_BY_TEAM[team.strip().casefold()]
    except KeyError:
        raise ValueError("team must be CT or T") from None


def highest_confidence_target(
    detections: list[Detection],
    target_class: str,
) -> Detection | None:
    return max(
        (
            detection
            for detection in detections
            if detection.class_name == target_class
        ),
        key=lambda detection: detection.confidence,
        default=None,
    )


class ScreenOverlay:
    _TRANSPARENT_COLOR = "#ff00ff"

    def __init__(
        self,
        parent: tk.Tk,
        frame: ScreenFrame,
    ) -> None:
        height, width = frame.image.shape[:2]
        self._window = tk.Toplevel(parent)
        self._window.overrideredirect(True)
        self._window.attributes("-topmost", True)
        self._window.configure(background=self._TRANSPARENT_COLOR)
        self._window.wm_attributes(
            "-transparentcolor",
            self._TRANSPARENT_COLOR,
        )
        self._window.geometry(
            f"{width}x{height}+{frame.offset_x}+{frame.offset_y}"
        )

        self._canvas = tk.Canvas(
            self._window,
            background=self._TRANSPARENT_COLOR,
            highlightthickness=0,
            borderwidth=0,
        )
        self._canvas.pack(fill="both", expand=True)
        self._window.update_idletasks()

        try:
            self._configure_windows_overlay()
        except (OSError, RuntimeError, tk.TclError):
            self._window.destroy()
            raise

    def _configure_windows_overlay(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("the click-through overlay requires Windows")

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_ancestor = user32.GetAncestor
        get_ancestor.argtypes = [wintypes.HWND, ctypes.c_uint]
        get_ancestor.restype = wintypes.HWND
        get_window_long = user32.GetWindowLongW
        get_window_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_window_long.restype = ctypes.c_long
        set_window_long = user32.SetWindowLongW
        set_window_long.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_long,
        ]
        set_window_long.restype = ctypes.c_long
        set_window_pos = user32.SetWindowPos
        set_window_pos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        set_window_pos.restype = wintypes.BOOL
        set_display_affinity = user32.SetWindowDisplayAffinity
        set_display_affinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        set_display_affinity.restype = wintypes.BOOL

        widget_hwnd = wintypes.HWND(self._window.winfo_id())
        hwnd = get_ancestor(widget_hwnd, 2)  # GA_ROOT
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

        extended_style = get_window_long(hwnd, -20)
        click_through_style = (
            extended_style
            | 0x00000020  # WS_EX_TRANSPARENT
            | 0x00000080  # WS_EX_TOOLWINDOW
            | 0x00080000  # WS_EX_LAYERED
            | 0x08000000  # WS_EX_NOACTIVATE
        )

        ctypes.set_last_error(0)
        previous_style = set_window_long(hwnd, -20, click_through_style)
        if previous_style == 0 and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())

        topmost = wintypes.HWND(-1)
        position_flags = 0x0001 | 0x0002 | 0x0010 | 0x0020
        if not set_window_pos(
            hwnd,
            topmost,
            0,
            0,
            0,
            0,
            position_flags,
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        if not set_display_affinity(hwnd, 0x00000011):
            raise ctypes.WinError(ctypes.get_last_error())

    def draw(
        self,
        detections: list[Detection],
        target_class: str,
    ) -> None:
        self._canvas.delete("all")
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            color = (
                "#ff3030"
                if detection.class_name == target_class
                else "#00ff66"
            )
            self._canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=color,
                width=2,
            )
            self._canvas.create_text(
                x1 + 4,
                max(14, y1 - 4),
                anchor="sw",
                fill=color,
                text=f"{detection.class_name} {detection.confidence:.2f}",
                font=("Arial", 10, "bold"),
            )

    def close(self) -> None:
        self._window.destroy()


class App:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Live Screen Detection")
        self.root.geometry("360x210")
        self.root.resizable(False, False)

        self._team = tk.StringVar(self.root, value="ct")
        self._status = tk.StringVar(
            self.root,
            value="Select your team, then press Start.",
        )
        self._recorder = ScreenRecorder()
        self._predictor: ModelPredictions | None = None
        self._overlay: ScreenOverlay | None = None
        self._target_class = ""
        self._running = False
        self._last_click_at = 0.0

        self._build_controls()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_controls(self) -> None:
        content = ttk.Frame(self.root, padding=16)
        content.pack(fill="both", expand=True)

        ttk.Label(content, text="Choose your team:").pack(anchor="w")
        choices = ttk.Frame(content)
        choices.pack(anchor="w", pady=(6, 12))
        ttk.Radiobutton(
            choices,
            text="Counter-Terrorist",
            variable=self._team,
            value="ct",
        ).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(
            choices,
            text="Terrorist",
            variable=self._team,
            value="t",
        ).pack(side="left")

        buttons = ttk.Frame(content)
        buttons.pack(anchor="w")
        self._start_button = ttk.Button(
            buttons,
            text="Start",
            command=self.start_detection,
        )
        self._start_button.pack(side="left", padx=(0, 8))
        self._stop_button = ttk.Button(
            buttons,
            text="Stop",
            command=self.stop_detection,
            state="disabled",
        )
        self._stop_button.pack(side="left")

        ttk.Label(
            content,
            textvariable=self._status,
            wraplength=320,
        ).pack(anchor="w", pady=(14, 0))

    def start_detection(self) -> None:
        if self._running:
            return

        self._target_class = target_class_for_team(self._team.get())
        self._status.set("Loading model and starting screen capture...")
        self._start_button.configure(state="disabled")
        self.root.update_idletasks()

        try:
            if self._predictor is None:
                self._predictor = ModelPredictions()
            self._recorder.start()
            frame = self._recorder.capture_frame()
            self._overlay = ScreenOverlay(self.root, frame)
        except (
            FileNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
            ScreenShotError,
            tk.TclError,
        ) as error:
            self._recorder.close()
            self._status.set(f"Could not start: {error}")
            self._start_button.configure(state="normal")
            return

        self._running = True
        self._last_click_at = 0.0
        self._stop_button.configure(state="normal")
        self._status.set(f"Running; looking for {self._target_class}.")
        self._process_frame(frame)

    def _process_frame(self, frame: ScreenFrame | None = None) -> None:
        if not self._running or self._predictor is None or self._overlay is None:
            return

        try:
            current_frame = frame or self._recorder.capture_frame()
            detections = self._predictor.predict(current_frame.image)
        except (OSError, RuntimeError, ValueError, ScreenShotError) as error:
            self.stop_detection()
            self._status.set(f"Detection stopped: {error}")
            return

        self._overlay.draw(detections, self._target_class)
        target = highest_confidence_target(detections, self._target_class)
        now = time.monotonic()
        if (
            target is not None
            and now - self._last_click_at >= CLICK_INTERVAL_SECONDS
        ):
            click_box_center(
                *target.box,
                offset_x=current_frame.offset_x,
                offset_y=current_frame.offset_y,
            )
            self._last_click_at = now

        self.root.after(16, self._process_frame)

    def stop_detection(self) -> None:
        self._running = False
        self._recorder.close()
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None
        self._start_button.configure(state="normal")
        self._stop_button.configure(state="disabled")
        self._status.set("Stopped.")

    def close(self) -> None:
        self.stop_detection()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()