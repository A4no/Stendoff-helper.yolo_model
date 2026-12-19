from pathlib import Path
import cv2
from ultralytics import YOLO


def main() -> None:

    model = YOLO(Path(r'model\final_model\best.pt'))

    video_path = Path(r'test\videos\Screen_Recording_20261217_143357_Standoff 2.mp4')

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        results = model.predict(
            source=frame,
            conf=0.25,
            verbose=False
        )

        annotated_frame = results[0].plot()

        cv2.imshow("YOLO Video Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()