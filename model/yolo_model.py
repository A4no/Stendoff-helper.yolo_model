from ultralytics import YOLO
from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    data_yaml_path = Path("Data/data.yaml")
    device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == 'cuda':
        device = 0
    else:
        device = 1
    model = YOLO("yolo26n.pt")

    results = model.train(
        data=data_yaml_path,  
        epochs=100,  
        imgsz=640,  
        batch=16,  
        device=device,  
        project="my_yolo_run",  
        name="exp1",  

    )
    print("Model fit successfull!")



if __name__ == "__main__":
  main()



