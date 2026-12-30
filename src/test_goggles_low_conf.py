
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = (
    "runs/detect/runs/detect/"
    "dataset_test/weights/best.pt"
)

TEST_IMAGES = "dataset/test/images"

def main():
    print("Loading trained YOLO model...")
    model = YOLO(MODEL_PATH)

    print("\nStarting low-confidence test...")
    print("Confidence: 0.10")
    print("Image size: 800")

    results = model.predict(
        source=TEST_IMAGES,
        conf=0.10,
        imgsz=800,
        device="cpu",
        save=True,
        save_txt=True,
        project="runs/detect",
        name="goggles_conf010_img800",
        exist_ok=True,
        verbose=False
    )

    class_counts = {
        "Coverall": 0,
        "Gloves": 0,
        "Goggles": 0,
        "Mask": 0
    }

    for result in results:
        if result.boxes is None:
            continue

        for class_id in result.boxes.cls.tolist():
            class_name = model.names[int(class_id)]
            class_counts[class_name] += 1

    print("\n========== DETECTION SUMMARY ==========")

    for class_name, count in class_counts.items():
        print(f"{class_name}: {count}")

    print("\nTotal detections:", sum(class_counts.values()))
    print("\nTest completed!")
    print("Results saved in:")
    print("runs/detect/goggles_conf010_img800")


if __name__ == "__main__":
    main()
