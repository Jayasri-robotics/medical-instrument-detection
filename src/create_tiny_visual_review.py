from pathlib import Path
import cv2
import random
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "tiny_visual_review"

CLASSES = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

AREA_LIMIT = 0.005
WIDTH_LIMIT = 0.01
HEIGHT_LIMIT = 0.01
SAMPLES_PER_CLASS = 20

random.seed(42)
OUTPUT.mkdir(parents=True, exist_ok=True)

# Collect tiny annotations, one candidate per image and class.
candidates = {name: [] for name in CLASSES.values()}

for split in ["train", "valid", "test"]:
    label_dir = DATASET / split / "labels"
    image_dir = DATASET / split / "images"

    for label_file in label_dir.glob("*.txt"):
        image_path = None

        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            candidate_path = image_dir / (label_file.stem + ext)
            if candidate_path.exists():
                image_path = candidate_path
                break

        if image_path is None:
            continue

        try:
            lines = label_file.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue

            try:
                class_id = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                continue

            if class_id not in CLASSES or w <= 0 or h <= 0:
                continue

            if w * h < AREA_LIMIT or w < WIDTH_LIMIT or h < HEIGHT_LIMIT:
                name = CLASSES[class_id]
                candidates[name].append({
                    "split": split,
                    "image": image_path,
                    "label": label_file,
                    "box": (x, y, w, h)
                })

for class_name, items in candidates.items():
    # Sample unique images to avoid repeated views of one image.
    unique = {}
    for item in items:
        unique.setdefault(str(item["image"]), item)

    selected = list(unique.values())
    random.shuffle(selected)
    selected = selected[:SAMPLES_PER_CLASS]

    class_dir = OUTPUT / class_name
    class_dir.mkdir(parents=True, exist_ok=True)

    tiles = []

    for index, item in enumerate(selected, start=1):
        image = cv2.imread(str(item["image"]))
        if image is None:
            continue

        height, width = image.shape[:2]
        x, y, w, h = item["box"]

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        caption = f"{class_name} | {item['split']} | sample {index}"
        cv2.putText(
            image, caption, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )

        output_file = class_dir / f"sample_{index:02d}.jpg"
        cv2.imwrite(str(output_file), image)

        # Resize for contact sheet.
        tile = cv2.resize(image, (320, 240))
        tiles.append(tile)

    if tiles:
        columns = 4
        rows = math.ceil(len(tiles) / columns)
        sheet = cv2.copyMakeBorder(
            cv2.vconcat([
                cv2.hconcat(
                    tiles[r * columns:(r + 1) * columns]
                    + [tiles[0]] * (columns - len(tiles[r * columns:(r + 1) * columns]))
                )
                for r in range(rows)
            ]),
            10, 10, 10, 10,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)
        )
        cv2.imwrite(str(OUTPUT / f"{class_name}_contact_sheet.jpg"), sheet)

    print(f"{class_name}: {len(selected)} images saved")

print("\nReview folder:", OUTPUT)
print("Original dataset was not modified.")
