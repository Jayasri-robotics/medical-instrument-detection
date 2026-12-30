
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "runs" / "detect" / "runs" / "detect"
    / "dataset_test" / "weights" / "best.pt"
)

DATA_YAML = ROOT / "dataset" / "data.yaml"

def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    model = YOLO(str(MODEL_PATH))

    print("\nStarting TEST validation at 640 resolution...")
    print("Same model | Same test split | Confidence: 0.001\n")

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=4,
        conf=0.001,
        device="cpu",
        workers=0,
        plots=False,
        project=str(ROOT / "runs" / "detect"),
        name="test_validation_640",
        exist_ok=True
    )

    print("\n========== 640 RESOLUTION RESULTS ==========")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")

    print("\nCLASS-WISE RESULTS")
    for i, name in enumerate(model.names.values()):
        print(f"\n{name}")
        print(f"  Precision : {metrics.box.p[i]:.4f}")
        print(f"  Recall    : {metrics.box.r[i]:.4f}")
        print(f"  mAP50     : {metrics.box.ap50[i]:.4f}")
        print(f"  mAP50-95  : {metrics.box.ap[i]:.4f}")

    print("\n640 validation completed.")

if __name__ == "__main__":
    main()
