from pathlib import Path
import csv
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "tiny_box_exact_audit.csv"

CLASSES = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

# A box is counted as tiny ONCE if any condition is true.
AREA_LIMIT = 0.005
WIDTH_LIMIT = 0.01
HEIGHT_LIMIT = 0.01

stats = defaultdict(lambda: {
    "total_boxes": 0,
    "tiny_boxes": 0,
    "area_condition": 0,
    "width_condition": 0,
    "height_condition": 0,
    "invalid_lines": 0
})

for split in ["train", "valid", "test"]:
    label_dir = DATASET / split / "labels"

    for label_file in label_dir.glob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])

                if class_id not in CLASSES:
                    raise ValueError("Unknown class")

                if not all(0 <= v <= 1 for v in (x, y, w, h)):
                    raise ValueError("Invalid normalized coordinate")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box dimensions")

                name = CLASSES[class_id]
                key = (split, name)
                stats[key]["total_boxes"] += 1

                area_hit = w * h < AREA_LIMIT
                width_hit = w < WIDTH_LIMIT
                height_hit = h < HEIGHT_LIMIT

                if area_hit or width_hit or height_hit:
                    stats[key]["tiny_boxes"] += 1

                if area_hit:
                    stats[key]["area_condition"] += 1
                if width_hit:
                    stats[key]["width_condition"] += 1
                if height_hit:
                    stats[key]["height_condition"] += 1

            except (ValueError, TypeError):
                stats[(split, "INVALID")]["invalid_lines"] += 1

rows = []

for split in ["train", "valid", "test"]:
    for class_name in list(CLASSES.values()):
        s = stats[(split, class_name)]
        rows.append({
            "split": split,
            "class": class_name,
            **s
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== EXACT TINY BOX AUDIT ==========")
for row in rows:
    print(
        f"{row['split']:5} | {row['class']:10} | "
        f"Total: {row['total_boxes']:5} | "
        f"Tiny: {row['tiny_boxes']:5} | "
        f"Area: {row['area_condition']:4} | "
        f"Width: {row['width_condition']:4} | "
        f"Height: {row['height_condition']:4}"
    )

print("\nCSV saved:", OUTPUT)
print("Tiny rule: area < 0.005 OR width < 0.01 OR height < 0.01")
print("Each box is counted only once in tiny_boxes.")
