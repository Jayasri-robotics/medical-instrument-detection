
import hashlib
import csv
from pathlib import Path
from collections import defaultdict

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "duplicate_images_report.csv"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# ==========================================
# SHA-256 HASH FUNCTION
# ==========================================

def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ==========================================
# SCAN DATASET
# ==========================================

print("=" * 55)
print("MEDICAL PPE DUPLICATE IMAGE DETECTION")
print("=" * 55)

hash_groups = defaultdict(list)

total_images = 0

print("\nScanning dataset...")

for image_path in DATASET_DIR.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    total_images += 1

    try:

        image_hash = calculate_hash(image_path)

        hash_groups[image_hash].append(image_path)

    except Exception as error:

        print("Error reading:", image_path.name)
        print(error)


# ==========================================
# FIND DUPLICATES
# ==========================================

duplicate_groups = []

for image_hash, paths in hash_groups.items():

    if len(paths) > 1:

        duplicate_groups.append({
            "hash": image_hash,
            "paths": sorted(paths, key=lambda p: str(p).lower())
        })


# ==========================================
# GENERATE CSV REPORT
# ==========================================

duplicate_count = 0

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Duplicate Group",
        "SHA256 Hash",
        "Image Name",
        "Image Path",
        "Recommendation"
    ])

    for group_number, group in enumerate(
        duplicate_groups, start=1
    ):

        paths = group["paths"]

        duplicate_count += len(paths) - 1

        for index, path in enumerate(paths):

            relative_path = path.relative_to(BASE_DIR)

            recommendation = (
                "KEEP"
                if index == 0
                else "REVIEW AS DUPLICATE"
            )

            writer.writerow([
                group_number,
                group["hash"],
                path.name,
                str(relative_path),
                recommendation
            ])


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("DUPLICATE DETECTION COMPLETED")
print("=" * 55)

print("Total images scanned:", total_images)

print("Unique image contents:", len(hash_groups))

print("Duplicate groups:", len(duplicate_groups))

print("Extra duplicate copies:", duplicate_count)

print("\nReport saved at:")
print(REPORT_PATH)

print("\nOriginal dataset was NOT modified.")
print("No images were deleted.")

print("=" * 55)
