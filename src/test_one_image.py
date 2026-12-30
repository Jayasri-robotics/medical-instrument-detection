
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "runs/detect/runs/detect/"
    "dataset_test/weights/best.pt"
)

IMAGE_PATH = (
    ROOT / "dataset/test/images/"
    "103_png_jpg.rf.4d865157b53a4e6ed794237e33f0124d.jpg"
)

# Verify files
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

print("Model found:", MODEL_PATH)
print("Image found:", IMAGE_PATH)

# Load model
model = YOLO(str(MODEL_PATH))

# Predict
results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    imgsz=416,
    save=True,
    project=str(ROOT / "runs/detect"),
    name="single_image_test",
    exist_ok=True
)

# Display detections
print("\n========== PREDICTION RESULTS ==========")

for result in results:
    if len(result.boxes) == 0:
        print("No objects detected.")
        continue

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"{model.names[class_id]}: "
            f"{confidence:.2%}"
        )

print("\nTesting completed!")
print("Saved folder:", results[0].save_dir)
