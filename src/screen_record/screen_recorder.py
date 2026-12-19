from dataclasses import dataclass

import mss
import numpy as np
from mss.models import Monitor


@dataclass(frozen=True)
class ScreenFrame:
    image: np.ndarray
    offset_x: int
    offset_y: int


class ScreenRecorder:
    def __init__(self, monitor_index: int = 1) -> None:
        if monitor_index < 1:
            raise ValueError("monitor_index must select a physical monitor")

        self._monitor_index = monitor_index
        self._capture: mss.MSS | None = None
        self._monitor: Monitor | None = None

    def start(self) -> None:
        if self._capture is not None:
            raise RuntimeError("screen capture is already running")

        capture = mss.mss()
        if self._monitor_index >= len(capture.monitors):
            capture.close()
            raise RuntimeError(
                f"monitor {self._monitor_index} is not available"
            )

        self._capture = capture
        self._monitor = capture.monitors[self._monitor_index]

    def capture_frame(self) -> ScreenFrame:
        if self._capture is None or self._monitor is None:
            raise RuntimeError("screen capture has not been started")

        screenshot = self._capture.grab(self._monitor)
        image = np.asarray(screenshot)[:, :, :3].copy()
        return ScreenFrame(
            image=image,
            offset_x=int(self._monitor["left"]),
            offset_y=int(self._monitor["top"]),
        )

    def close(self) -> None:
        capture = self._capture
        self._capture = None
        self._monitor = None
        if capture is not None:
            capture.close()
