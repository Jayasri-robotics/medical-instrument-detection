
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "runs/detect/runs/detect/"
    "dataset_test/weights/best.pt"
)

DATA_YAML = ROOT / "dataset/data.yaml"

# Check files
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_YAML.is_file():
    raise FileNotFoundError(f"Data YAML not found: {DATA_YAML}")

# Load model
print("Loading YOLO model...")
model = YOLO(str(MODEL_PATH))

# Official test validation
print("Starting test dataset validation...")

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=416,
    batch=4,
    conf=0.001,
    device="cpu",
    workers=0,
    plots=True,
    project=str(ROOT / "runs/detect"),
    name="official_test_validation",
    exist_ok=True
)

# Overall metrics
print("\n========== OVERALL METRICS ==========")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")

# Class-wise metrics
print("\n========== CLASS-WISE METRICS ==========")

for class_id, class_name in model.names.items():
    p, r, map50, map95 = metrics.box.class_result(class_id)

    print(f"\n{class_name}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"mAP50:     {map50:.4f}")
    print(f"mAP50-95:  {map95:.4f}")

print("\nValidation completed!")
print("Results saved at:", metrics.save_dir)
