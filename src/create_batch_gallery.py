import csv
import cv2
import math
from pathlib import Path

ROOT = Path(".")
INDEX = ROOT / "results" / "cross_split_visual_review" / "review_index.csv"
OUTPUT = ROOT / "results" / "medical_ppe_batch_gallery.jpg"

groups = {}

with open(INDEX, "r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    for row in reader:
        group_id = row["Group"].strip()
        split = row["Split"].strip()
        filename = row["Image"].strip()

        image_path = ROOT / "dataset" / split / "images" / filename

        if image_path.exists():
            groups.setdefault(group_id, []).append(
                (split, filename, image_path)
            )

group_ids = sorted(groups.keys(), key=lambda x: int(x))

card_w = 660
card_h = 280
gap = 15
columns = 2
rows = math.ceil(len(group_ids) / columns)

gallery = 245 * __import__("numpy").ones(
    (rows * (card_h + gap) + gap,
     columns * (card_w + gap) + gap, 3),
    dtype="uint8"
)

for index, group_id in enumerate(group_ids):
    col = index % columns
    row = index // columns

    x = gap + col * (card_w + gap)
    y = gap + row * (card_h + gap)

    cv2.rectangle(
        gallery, (x, y), (x + card_w, y + card_h),
        (255, 255, 255), -1
    )

    cv2.putText(
        gallery, f"GROUP {group_id}",
        (x + 12, y + 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
    )

    items = groups[group_id]

    for j, (split, filename, image_path) in enumerate(items[:2]):
        img = cv2.imread(str(image_path))

        if img is None:
            continue

        img = cv2.resize(img, (315, 210))

        ix = x + 10 + j * 325
        iy = y + 48

        gallery[iy:iy+210, ix:ix+315] = img

        cv2.putText(
            gallery, split.upper(),
            (ix + 5, iy + 205),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
        )

    if len(items) == 1:
        cv2.putText(
            gallery, "Only one active copy",
            (x + 350, y + 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT), gallery)

print("MEDICAL PPE BATCH GALLERY CREATED")
print("Groups displayed:", len(group_ids))
print("Saved at:", OUTPUT)
