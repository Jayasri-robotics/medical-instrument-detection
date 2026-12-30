
from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="dataset/data.yaml",
        epochs=1,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        project="runs/detect",
        name="dataset_test"
    )

if __name__ == "__main__":
    main()
