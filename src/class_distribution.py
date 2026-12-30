from pathlib import Path
from collections import Counter

root = Path("dataset")
classes = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

total = Counter()
images_with_class = Counter()
splits = ["train", "valid", "test"]

print("=" * 65)
print("MEDICAL PPE CLASS DISTRIBUTION")
print("=" * 65)

for split in splits:
    labels_dir = root / split / "labels"
    split_counts = Counter()
    split_images = Counter()

    for label_file in labels_dir.glob("*.txt"):
        found = set()

        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue

            try:
                class_id = int(parts[0])
            except ValueError:
                continue

            if class_id in classes:
                split_counts[class_id] += 1
                found.add(class_id)

        for class_id in found:
            split_images[class_id] += 1

    print(f"\n{split.upper()}")
    for class_id, name in classes.items():
        print(
            f"{name:12} | "
            f"Annotations: {split_counts[class_id]:5} | "
            f"Images: {split_images[class_id]:5}"
        )
        total[class_id] += split_counts[class_id]
        images_with_class[class_id] += split_images[class_id]

print("\n" + "=" * 65)
print("OVERALL TOTAL")
print("=" * 65)

for class_id, name in classes.items():
    print(
        f"{name:12} | "
        f"Annotations: {total[class_id]:5} | "
        f"Images: {images_with_class[class_id]:5}"
    )

print("=" * 65)
