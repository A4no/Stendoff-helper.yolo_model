# Real-Time YOLO Screen Detection

> **Educational Disclaimer:** This project is created strictly for educational, research, and experimentation purposes—specifically to practice custom object detection pipelines, screen-capture integration, overlay rendering, and input-timing mechanics in Python. It is not intended for competitive play, ranked matches, or bypassing anti-cheat systems. Only run automated input tools in permitted local or offline testing environments.

A desktop Python application that pairs a team-selection UI (`app/design.py`) with primary-monitor capture and a custom Ultralytics YOLO model (`model/final_model/best.pt`). When active, it renders a transparent, click-through detection overlay and triggers rate-limited `Ctrl + left-click` actions on the highest-confidence opponent head target.

## Highlights

- **Team-aware targeting:** Switch between **Counter-Terrorist** (`head_of_t`) and **Terrorist** (`head_of_ct`) modes from the control UI.
- **Click-through overlay:** Displays all detections at once, highlighting the active opponent class in red and other detections in green.
- **Rate-limited input:** Enforces a `0.1s` minimum cooldown between `Ctrl + left-click` events.
- **Modular architecture:** Separates capture, inference, UI/overlay rendering, aiming helpers, and tests.

## Requirements

- **OS:** Windows 10 (version 2004+) or Windows 11
- **Python:** 3.10+
- **Model weights:** `model/final_model/best.pt`

## Installation

Set up a virtual environment and install dependencies from PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Ultralytics pulls in PyTorch and OpenCV. To enable GPU acceleration on NVIDIA hardware, install a CUDA-enabled PyTorch build that matches your driver from PyTorch Get Started.

Usage
Start the UI and overlay from the project root:

PowerShell
.\.venv\Scripts\Activate.ps1
python .\main.py
Select Counter-Terrorist or Terrorist.

Click Start to capture the primary monitor and open the overlay.

Click Stop to halt capture and tear down the overlay.

Programmatic API
Python
from src.aim import click_box_center
from src.model_predictions import ModelPredictions

predictor = ModelPredictions()
detections = predictor.predict(frame)

for det in detections:
    x1, y1, x2, y2 = det.box
    print(det.class_name, det.confidence, det.box)

# Optional: click a box center with screen offsets
click_box_center(x1, y1, x2, y2, offset_x=0, offset_y=0)
```
