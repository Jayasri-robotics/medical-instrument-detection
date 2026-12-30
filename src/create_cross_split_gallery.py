
import csv
import cv2
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results" / "duplicate_split_details.csv"
OUTPUT_DIR = ROOT / "results" / "cross_split_visual_review"
INDEX_FILE = OUTPUT_DIR / "review_index.csv"

PANEL_W = 640
PANEL_H = 480
IMAGE_H = 420


def get_label_path(image_path):
    parts = list(image_path.parts)

    for i, part in enumerate(parts):
        if part.lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")

    return None


def draw_panel(row):
    image_path = Path(row["Image Path"])

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    label_path = get_label_path(image_path)

    image = cv2.imread(str(image_path))

    panel = np.full((PANEL_H, PANEL_W, 3), 255, dtype=np.uint8)

    title = f"Group {row['Duplicate Group']} | {row['Split']}"
    cv2.putText(
        panel, title, (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2
    )

    if image is None:
        cv2.putText(
            panel, "IMAGE NOT FOUND", (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )
        return panel, 0, "IMAGE MISSING"

    h, w = image.shape[:2]
    count = 0

    if label_path and label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id, xc, yc, bw, bh = map(float, values)

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(
                    image, (x1, y1), (x2, y2), (0, 180, 0), 2
                )
                cv2.putText(
                    image, f"Class {int(class_id)}",
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 180, 0), 1
                )
                count += 1

        label_status = "LABEL FOUND"
    else:
        label_status = "LABEL MISSING"

    scale = min(PANEL_W / w, IMAGE_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    x_offset = (PANEL_W - new_w) // 2
    y_offset = 45 + (IMAGE_H - new_h) // 2

    panel[y_offset:y_offset + new_h,
          x_offset:x_offset + new_w] = resized

    footer = f"Boxes: {count} | {label_status}"
    cv2.putText(
        panel, footer, (12, PANEL_H - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1
    )

    return panel, count, label_status


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    groups = {}

    with open(INPUT, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["Group Status"] != "CROSS-SPLIT DUPLICATE":
                continue

            group_id = row["Duplicate Group"]

            # Group 2 was already visually inspected.
            if group_id == "2":
                continue

            groups.setdefault(group_id, []).append(row)

    index_rows = []

    for group_id, rows in sorted(
        groups.items(), key=lambda item: int(item[0])
    ):
        panels = []

        for row in rows:
            panel, count, status = draw_panel(row)
            panels.append(panel)

            index_rows.append({
                "Group": group_id,
                "Split": row["Split"],
                "Image": row["Image Name"],
                "Bounding Boxes": count,
                "Status": status
            })

        # Place all images in this group side-by-side.
        comparison = np.hstack(panels)

        output_file = OUTPUT_DIR / f"group_{int(group_id):02d}.jpg"
        cv2.imwrite(str(output_file), comparison)

        print("Created:", output_file.name)

    with open(INDEX_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Group", "Split", "Image",
                "Bounding Boxes", "Status"
            ]
        )
        writer.writeheader()
        writer.writerows(index_rows)

    print("\nVisual gallery completed.")
    print("Groups generated:", len(groups))
    print("Review index:", INDEX_FILE)
    print("Images saved in:", OUTPUT_DIR)
    print("Original dataset was NOT modified.")


if __name__ == "__main__":
    main()
