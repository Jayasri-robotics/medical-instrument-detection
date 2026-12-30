from collections import Counter
from pathlib import Path
from ultralytics import YOLO


def main():
    # 1. Define paths
    # Note: Verify whether your weights are in 'runs/detect/dataset_test/weights/best.pt'
    # or the nested 'runs/detect/runs/detect/dataset_test/weights/best.pt'
    model_path = Path("runs/detect/dataset_test/weights/best.pt")
    fallback_model_path = Path("runs/detect/runs/detect/dataset_test/weights/best.pt")
    test_images_dir = Path("dataset/test/images")

    # Auto-resolve model path if the nested path was generated during training
    if not model_path.exists() and fallback_model_path.exists():
        model_path = fallback_model_path

    # 2. Safety checks before running inference
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find trained weights at '{model_path}'. "
            "Check your 'runs/' directory for 'best.pt'."
        )

    if not test_images_dir.exists() or not any(test_images_dir.iterdir()):
        raise FileNotFoundError(
            f"Test images directory '{test_images_dir}' does not exist or is empty."
        )

    # 3. Load trained YOLO model
    print(f"Loading model from: {model_path}")
    model = YOLO(str(model_path))

    # 4. Run batch prediction on the entire test folder
    # stream=True prevents out-of-memory issues on large test sets
    results = model.predict(
        source=str(test_images_dir),
        conf=0.25,
        save=True,
        project="runs/detect",
        name="batch_test_summary",
        exist_ok=True,
        stream=True,
        verbose=False,
    )

    # 5. Count detections per class across all images
    class_counts = Counter()
    images_processed = 0
    images_with_no_detections = 0

    for result in results:
        images_processed += 1
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            images_with_no_detections += 1
            continue

        # Extract class IDs and map them to class names (e.g., Mask, Gloves, Goggles, Coverall)
        for cls_id in boxes.cls.tolist():
            class_name = model.names[int(cls_id)]
            class_counts[class_name] += 1

    # 6. Print clean summary report
    print("\n" + "=" * 45)
    print("BATCH PREDICTION SUMMARY")
    print("=" * 45)
    print(f"Total images processed      : {images_processed}")
    print(f"Images with 0 detections    : {images_with_no_detections}")
    print(f"Total objects detected      : {sum(class_counts.values())}")
    print("-" * 45)
    print("Detections per Class:")

    # Ensure all model classes are listed, even if a class had 0 detections
    for cls_id, cls_name in model.names.items():
        count = class_counts.get(cls_name, 0)
        print(f"  - {cls_name:<15}: {count}")

    print("=" * 45)
    print("Annotated images saved to: runs/detect/batch_test_summary")


if __name__ == "__main__":
    main()