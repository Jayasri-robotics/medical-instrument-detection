"""Train the PPE model (run on a GPU, for example Google Colab T4).

pip install ultralytics roboflow
A free Roboflow API key is needed. It is asked for at run time, never stored here.
"""
from getpass import getpass

from roboflow import Roboflow
from ultralytics import YOLO

rf = Roboflow(api_key=getpass("Roboflow API key: "))
project = rf.workspace("cppe-nxmvw").project("medical-ppe-o6ot6")
dataset = project.version(3).download("yolov11")
data = f"{dataset.location}/data.yaml"

model = YOLO("yolo11s.pt")
model.train(data=data, epochs=100, patience=20, imgsz=640, batch=16, name="ppe_v2")

best = str(model.trainer.best)
print("Best weights:", best)
YOLO(best).val(data=data, split="test")
