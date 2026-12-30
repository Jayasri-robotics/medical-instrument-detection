import cv2
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "runs/detect/runs/detect/ppe_train_30ep/weights/best.pt"

COLORS = {
    "Coverall": (0, 165, 255),
    "Gloves": (0, 200, 0),
    "Goggles": (255, 0, 0),
    "Mask": (0, 0, 255),
}

CONFIDENCE = 0.40
IMAGE_SIZE = 640

def detect_image(image_path):
    model = YOLO(MODEL_PATH)

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Image could not be opened.")
        return

    results = model.predict(
        image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False
    )

    output = image.copy()

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        color = COLORS[class_name]

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"{class_name} {confidence:.0%}"

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    output_dir = Path("runs/custom_ppe")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{Path(image_path).stem}_detected.jpg"

    cv2.imwrite(str(output_path), output)

    print("Detection completed.")
    print("Objects detected:", len(results[0].boxes))
    print("Saved output:", output_path)

    cv2.imshow("Medical PPE Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')
    detect_image(image_path)
