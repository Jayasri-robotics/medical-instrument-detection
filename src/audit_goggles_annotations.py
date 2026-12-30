
from pathlib import Path
import cv2
import csv
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"

CLASS_NAMES = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

SPLITS = ["train", "valid", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    RESULTS.mkdir(exist_ok=True)

    audit_rows = []
    sample_images = []
    total_goggles = 0
    total_goggles_images = 0

    for split in SPLITS:
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"

        split_boxes = 0
        split_images = 0
        invalid_boxes = 0
        small_boxes = 0

        for label_path in sorted(label_dir.glob("*.txt")):
            image_path = None
            for ext in IMAGE_EXTENSIONS:
                candidate = image_dir / (label_path.stem + ext)
                if candidate.exists():
                    image_path = candidate
                    break

            if image_path is None:
                continue

            try:
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                height, width = image.shape[:2]
            except Exception:
                continue

            goggles_in_image = 0

            for line_number, line in enumerate(
                label_path.read_text(errors="ignore").splitlines(), start=1
            ):
                parts = line.split()
                if len(parts) != 5:
                    continue

                try:
                    class_id = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    continue

                if class_id != 2:
                    continue

                split_boxes += 1
                goggles_in_image += 1

                valid = (
                    0 <= x <= 1 and 0 <= y <= 1
                    and 0 < w <= 1 and 0 < h <= 1
                    and x - w / 2 >= 0 and x + w / 2 <= 1
                    and y - h / 2 >= 0 and y + h / 2 <= 1
                )

                area = w * h
                if not valid:
                    invalid_boxes += 1
                if area < 0.01:
                    small_boxes += 1

                audit_rows.append({
                    "split": split,
                    "image": image_path.name,
                    "line": line_number,
                    "x_center": x,
                    "y_center": y,
                    "width": w,
                    "height": h,
                    "area": area,
                    "valid_box": valid
                })

            if goggles_in_image:
                split_images += 1
                if len(sample_images) < 30:
                    sample_images.append((split, image_path, label_path))

        total_goggles += split_boxes
        total_goggles_images += split_images

        print(f"\n{split.upper()}")
        print(f"Goggles boxes       : {split_boxes}")
        print(f"Images with Goggles : {split_images}")
        print(f"Small boxes (<1%)   : {small_boxes}")
        print(f"Invalid/outside box : {invalid_boxes}")

    csv_path = RESULTS / "goggles_annotation_audit.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if audit_rows:
            writer = csv.DictWriter(f, fieldnames=audit_rows[0].keys())
            writer.writeheader()
            writer.writerows(audit_rows)

    # Create a visual contact sheet of up to 30 annotated examples.
    if sample_images:
        tile_w, tile_h = 320, 240
        cols = 5
        rows = math.ceil(len(sample_images) / cols)
        sheet = 255 * (cv2.UMat(rows * tile_h, cols * tile_w, cv2.CV_8UC3).get())
        
        for index, (split, image_path, label_path) in enumerate(sample_images):
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            h, w = image.shape[:2]

            for line in label_path.read_text(errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    class_id = int(float(parts[0]))
                    x, y, bw, bh = map(float, parts[1:])
                except ValueError:
                    continue

                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)

                color = (0, 200, 0) if class_id == 2 else (180, 180, 180)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                name = CLASS_NAMES.get(class_id, str(class_id))
                cv2.putText(
                    image, name, (max(0, x1), max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

            tile = cv2.resize(image, (tile_w, tile_h))
            cv2.putText(
                tile, f"{split} | {image_path.name[:25]}",
                (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 0, 255), 1
            )

            r, c = divmod(index, cols)
            sheet[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = tile

        gallery_path = RESULTS / "goggles_annotation_samples.jpg"
        cv2.imwrite(str(gallery_path), sheet)
        print(f"\nVisual samples: {gallery_path}")

    print(f"\nTotal Goggles boxes: {total_goggles}")
    print(f"Images with Goggles: {total_goggles_images}")
    print(f"CSV report: {csv_path}")

if __name__ == "__main__":
    main()
