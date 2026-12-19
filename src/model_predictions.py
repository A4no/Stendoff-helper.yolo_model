from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    class_name: str
    confidence: float


class ModelPredictions:
    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence: float = 0.25,
    ) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")

        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[1]
                / "model"
                / "final_model"
                / "best.pt"
            )

        self._model = YOLO(str(model_path))
        self._confidence = confidence
        self._device: int | str = 0 if torch.cuda.is_available() else "cpu"

    def predict(self, frame: np.ndarray) -> list[Detection]:
        predict_options = {"imgsz": 640}
        if self._device != "cpu":
            predict_options["quantize"] = 16

        results = self._model.predict(
            source=frame,
            conf=self._confidence,
            verbose=False,
            device=self._device,
            stream=False,
            **predict_options,
        )
        if not isinstance(results, list):
            raise TypeError("object-detection prediction must return a list")
        if not results:
            return []

        result = results[0]
        if not isinstance(result, Results):
            raise TypeError("the loaded model must return object detections")
        if result.boxes is None:
            return []

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = (
                int(value) for value in box.xyxy[0].tolist()
            )
            class_id = int(box.cls[0].item())
            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    class_name=str(result.names[class_id]),
                    confidence=float(box.conf[0].item()),
                )
            )

        return detections