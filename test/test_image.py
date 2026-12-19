from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    model = YOLO(project_root / "model" / "final_model" / "best.pt")
    image_path = Path(r'test\images\Screenshot 2026-12-16 225412.png')
    model.predict(source=image_path, conf=0.25, show=True, save=True)


if __name__ == "__main__":
    main()