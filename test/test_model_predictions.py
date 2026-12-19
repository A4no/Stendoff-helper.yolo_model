import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import main
from app.design import highest_confidence_target, target_class_for_team
from src.aim.fire import click_box_center
from src.model_predictions import Detection, ModelPredictions
from src.screen_record import ScreenRecorder


class FakeResults:
    def __init__(self, boxes: object, names: dict[int, str] | None = None) -> None:
        self.boxes = boxes
        self.names = names or {}


class ModelPredictionsTests(unittest.TestCase):
    def test_predict_returns_box_class_and_confidence(self) -> None:
        box = MagicMock()
        box.xyxy.__getitem__.return_value.tolist.return_value = [
            1.8,
            2.1,
            10.9,
            20.2,
        ]
        box.cls.__getitem__.return_value.item.return_value = 1
        box.conf.__getitem__.return_value.item.return_value = 0.92

        model = MagicMock()
        model.predict.return_value = [
            FakeResults(boxes=[box], names={1: "head_of_t"})
        ]
        frame = np.zeros((24, 24, 3), dtype=np.uint8)

        with (
            patch("src.model_predictions.YOLO", return_value=model),
            patch("src.model_predictions.torch.cuda.is_available", return_value=True),
            patch("src.model_predictions.Results", FakeResults),
        ):
            predictor = ModelPredictions("unused.pt")
            detections = predictor.predict(frame)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].box, (1, 2, 10, 20))
        self.assertEqual(detections[0].class_name, "head_of_t")
        self.assertEqual(detections[0].confidence, 0.92)
        self.assertIs(model.predict.call_args.kwargs["source"], frame)
        self.assertEqual(model.predict.call_args.kwargs["device"], 0)
        self.assertEqual(model.predict.call_args.kwargs["quantize"], 16)

    def test_predict_returns_empty_list_when_no_boxes(self) -> None:
        model = MagicMock()
        model.predict.return_value = [FakeResults(boxes=None)]

        with (
            patch("src.model_predictions.YOLO", return_value=model),
            patch("src.model_predictions.Results", FakeResults),
        ):
            predictor = ModelPredictions("unused.pt")
            detections = predictor.predict(np.zeros((24, 24, 3), dtype=np.uint8))

        self.assertEqual(detections, [])


class MainTargetSelectionTests(unittest.TestCase):
    def test_selects_opposing_class_for_each_team(self) -> None:
        self.assertEqual(target_class_for_team("CT"), "head_of_t")
        self.assertEqual(target_class_for_team("t"), "head_of_ct")

    def test_target_selection_ignores_other_classes(self) -> None:
        detections = [
            Detection((1, 2, 3, 4), "head", 0.99),
            Detection((5, 6, 7, 8), "head_of_t", 0.65),
            Detection((9, 10, 11, 12), "head_of_t", 0.91),
        ]

        self.assertEqual(
            highest_confidence_target(detections, "head_of_t"),
            detections[2],
        )
        self.assertIsNone(highest_confidence_target(detections, "head_of_ct"))

    def test_click_box_center_applies_offset(self) -> None:
        with patch("src.aim.fire.ctrl_left_click") as click:
            position = click_box_center(10, 20, 30, 60, 100, 200)

        self.assertEqual(position, (120, 240))
        click.assert_called_once_with(120, 240)

    def test_ctrl_click_moves_without_pyautogui_pause(self) -> None:
        from src.aim.fire import ctrl_left_click

        with (
            patch("src.aim.fire.pyautogui.moveTo") as move_to,
            patch("src.aim.fire.pyautogui.keyDown") as key_down,
            patch("src.aim.fire.pyautogui.click") as click,
            patch("src.aim.fire.pyautogui.keyUp") as key_up,
        ):
            ctrl_left_click(120, 240)

        move_to.assert_called_once_with(120, 240, duration=0, _pause=False)
        key_down.assert_called_once_with("ctrl", _pause=False)
        click.assert_called_once_with(button="left", _pause=False)
        key_up.assert_called_once_with("ctrl", _pause=False)

    def test_main_launches_app(self) -> None:
        with patch("main.App") as app_class:
            main.main()

        app_class.return_value.run.assert_called_once_with()


class ScreenRecorderTests(unittest.TestCase):
    def test_capture_returns_bgr_frame_and_monitor_offset(self) -> None:
        capture = MagicMock()
        capture.monitors = [
            {"left": 0, "top": 0},
            {"left": 120, "top": 45},
        ]
        capture.grab.return_value = np.zeros((3, 4, 4), dtype=np.uint8)

        with patch(
            "src.screen_record.screen_recorder.mss.mss",
            return_value=capture,
        ):
            recorder = ScreenRecorder()
            recorder.start()
            frame = recorder.capture_frame()
            recorder.close()

        self.assertEqual(frame.image.shape, (3, 4, 3))
        self.assertEqual((frame.offset_x, frame.offset_y), (120, 45))
        capture.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
