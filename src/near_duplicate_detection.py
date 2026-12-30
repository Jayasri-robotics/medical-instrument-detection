from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path("dataset")
OUTPUT = Path("results")
OUTPUT.mkdir(exist_ok=True)

SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLD = 8  # Lower distance = more visually similar

def calculate_hash(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(image))
    low = dct[:8, :8].flatten()[1:]
    median = np.median(low)
    bits = low > median

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value

def get_rotation_hashes(path):
    image = cv2.imread(str(path))
    if image is None:
        return None

    hashes = []
    for rotation in range(4):
        rotated = np.rot90(image, rotation)
        rotated = np.ascontiguousarray(rotated)
        hashes.append(calculate_hash(rotated))
    return hashes

def distance(hash_a, hash_b):
    return (hash_a ^ hash_b).bit_count()

images = []
unreadable = []

for split in SPLITS:
    folder = ROOT / split / "images"
    if not folder.exists():
        continue

    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            hashes = get_rotation_hashes(path)
            if hashes is None:
                unreadable.append(str(path))
            else:
                images.append({
                    "path": str(path),
                    "split": split,
                    "hashes": hashes
                })

print("=" * 65)
print("NEAR-DUPLICATE IMAGE DETECTION")
print("=" * 65)
print(f"Readable images: {len(images)}")
print(f"Unreadable images: {len(unreadable)}")
print("Comparing images. Please wait...")

pairs = []
total = len(images)
checked = 0

for i in range(total):
    hashes_a = images[i]["hashes"]

    for j in range(i + 1, total):
        hashes_b = images[j]["hashes"]

        best_distance = min(
            distance(a, b)
            for a in hashes_a
            for b in hashes_b
        )

        if best_distance <= THRESHOLD:
            pairs.append({
                "image_1": images[i]["path"],
                "split_1": images[i]["split"],
                "image_2": images[j]["path"],
                "split_2": images[j]["split"],
                "hash_distance": best_distance
            })

    checked += 1
    if checked % 200 == 0 or checked == total:
        print(f"Processed {checked}/{total} images")

report = OUTPUT / "near_duplicate_candidates.csv"

with report.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_1", "split_1",
            "image_2", "split_2",
            "hash_distance"
        ]
    )
    writer.writeheader()
    writer.writerows(pairs)

unreadable_report = OUTPUT / "near_duplicate_unreadable.csv"
with unreadable_report.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["unreadable_image"])
    for path in unreadable:
        writer.writerow([path])

print("\n" + "=" * 65)
print("NEAR-DUPLICATE SCAN COMPLETED")
print("=" * 65)
print(f"Images scanned: {total}")
print(f"Candidate pairs: {len(pairs)}")
print(f"Unreadable images: {len(unreadable)}")
print(f"Candidate report: {report}")
print(f"Unreadable report: {unreadable_report}")
print("\nNo images were moved or deleted.")
