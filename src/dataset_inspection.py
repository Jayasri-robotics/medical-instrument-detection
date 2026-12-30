
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("dataset")

SPLITS = ["train", "valid", "test"]

NUM_CLASSES = 4

class_counts = Counter()
total_boxes = 0
empty_labels = 0
invalid_labels = []

print("=" * 55)
print("MEDICAL PPE DATASET ANNOTATION INSPECTION")
print("=" * 55)

for split in SPLITS:

    label_dir = DATASET_DIR / split / "labels"

    print(f"\nChecking: {split.upper()}")

    for label_file in label_dir.glob("*.txt"):

        lines = label_file.read_text().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line_number, line in enumerate(lines, start=1):

            parts = line.split()

            if len(parts) != 5:
                invalid_labels.append(
                    f"{label_file}: line {line_number}: invalid columns"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, width, height = map(float, parts[1:])
            except ValueError:
                invalid_labels.append(
                    f"{label_file}: line {line_number}: invalid values"
                )
                continue

            if not 0 <= class_id < NUM_CLASSES:
                invalid_labels.append(
                    f"{label_file}: line {line_number}: invalid class ID"
                )
                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < width <= 1
                and 0 < height <= 1
            ):
                invalid_labels.append(
                    f"{label_file}: line {line_number}: invalid coordinates"
                )
                continue

            class_counts[class_id] += 1
            total_boxes += 1

print("\n" + "=" * 55)
print("ANNOTATION SUMMARY")
print("=" * 55)

class_names = [
    "Coverall",
    "Gloves",
    "Goggles",
    "Mask"
]

for class_id, name in enumerate(class_names):
    print(f"{name}: {class_counts[class_id]} objects")

print(f"\nTotal bounding boxes: {total_boxes}")
print(f"Empty label files: {empty_labels}")
print(f"Invalid annotations: {len(invalid_labels)}")

if invalid_labels:
    print("\nFirst 10 issues:")
    for issue in invalid_labels[:10]:
        print(issue)

print("\nInspection completed.")
