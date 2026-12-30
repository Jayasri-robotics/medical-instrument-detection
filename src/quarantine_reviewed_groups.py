
import csv
import shutil
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results" / "near_duplicate_groups_distance_0_4.csv"
REVIEW_DIR = ROOT / "dataset_review_removed" / "near_duplicate_nonmedical_groups"

PREVIEW_CSV = ROOT / "results" / "nonmedical_groups_quarantine_preview.csv"
MANIFEST_CSV = ROOT / "results" / "nonmedical_groups_quarantine_manifest.csv"

# Unique Group IDs from your reviewed list
GROUP_IDS = sorted(set([
    1, 3, 4, 5, 1, 18, 36, 52, 85, 125, 163,
    1, 18, 36, 52, 91, 126, 166,
    3, 20, 37, 53, 92, 127, 169,
    4, 22, 38, 57, 96, 128, 170,
    24, 39, 58, 98, 129, 172,
    5, 26, 39, 59, 99, 130, 180,
    9, 27, 40, 60, 100, 131, 181,
    10, 28, 41, 61, 101, 134, 205,
    11, 29, 72, 68, 109, 136, 274,
    30, 72, 73, 110, 138, 275,
    12, 31, 43, 79, 112, 139, 277,
    14, 32, 44, 75, 118, 149, 278,
    33, 49, 77, 119, 150, 279,
    15, 34, 50, 79, 120, 161, 286,
    39, 51, 82, 122, 162, 288,
    290, 291, 299,
    292,
    293, 301,
    294, 302,
    295, 303,
    296, 304,
    297, 307
]))

parser = argparse.ArgumentParser()
parser.add_argument(
    "--move",
    action="store_true",
    help="Actually move images and labels into quarantine"
)
args = parser.parse_args()

if not INPUT.exists():
    raise FileNotFoundError(f"Group CSV not found: {INPUT}")

records = []

with INPUT.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    required = {"group_id", "image_path"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise ValueError(
            f"Required columns missing. Found: {reader.fieldnames}"
        )

    for row in reader:
        if int(row["group_id"]) not in GROUP_IDS:
            continue

        image = Path(row["image_path"]).resolve()

        # Only allow source images inside the active dataset
        try:
            relative = image.relative_to((ROOT / "dataset").resolve())
        except ValueError:
            raise ValueError(f"Image is outside active dataset: {image}")

        # Matching YOLO label path
        if "images" not in relative.parts:
            raise ValueError(f"Unexpected image folder: {image}")

        label_parts = list(relative.parts)
        label_parts[label_parts.index("images")] = "labels"

        label_relative = Path(*label_parts).with_suffix(".txt")
        label = (ROOT / "dataset" / label_relative).resolve()

        split = row.get("split", "unknown")

        destination_image = (
            REVIEW_DIR / f"group_{int(row['group_id']):03d}" /
            split / "images" / image.name
        )

        destination_label = (
            REVIEW_DIR / f"group_{int(row['group_id']):03d}" /
            split / "labels" / label.name
        )

        records.append({
            "group_id": int(row["group_id"]),
            "split": split,
            "image": image,
            "label": label,
            "destination_image": destination_image,
            "destination_label": destination_label
        })

found_groups = {r["group_id"] for r in records}
missing_groups = sorted(set(GROUP_IDS) - found_groups)

if missing_groups:
    print("WARNING: These Group IDs were not found in the CSV:")
    print(missing_groups)

# Check for missing images and destination collisions
problems = []
for r in records:
    if not r["image"].is_file():
        problems.append(f"Missing image: {r['image']}")

    if r["destination_image"].exists():
        problems.append(f"Destination already exists: {r['destination_image']}")

    if r["label"].exists() and r["destination_label"].exists():
        problems.append(f"Label destination already exists: {r['destination_label']}")

# Save preview
with PREVIEW_CSV.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "group_id", "split", "image_exists", "label_exists",
        "image_path", "label_path"
    ])

    for r in records:
        writer.writerow([
            r["group_id"],
            r["split"],
            r["image"].is_file(),
            r["label"].is_file(),
            r["image"],
            r["label"]
        ])

print("\nNON-MEDICAL GROUP QUARANTINE")
print("----------------------------")
print("Unique selected groups:", len(GROUP_IDS))
print("Groups found:", len(found_groups))
print("Images listed:", len(records))
print("Images existing:", sum(r["image"].is_file() for r in records))
print("Matching labels existing:", sum(r["label"].is_file() for r in records))
print("Groups not found:", missing_groups)
print("Problems:", len(problems))
print("Preview:", PREVIEW_CSV)

if problems:
    print("\nSTOPPED: Resolve these issues before moving anything.")
    for problem in problems[:30]:
        print("-", problem)
    raise SystemExit(1)

if not args.move:
    print("\nDRY RUN ONLY. No files were moved.")
    print("Review the preview CSV before continuing.")
    print("When ready, run:")
    print("python src\\quarantine_reviewed_groups.py --move")
    raise SystemExit(0)

# Actual move operation
moved_images = 0
moved_labels = 0

with MANIFEST_CSV.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "group_id", "split", "file_type",
        "original_path", "quarantine_path"
    ])

    for r in records:
        r["destination_image"].parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.move(str(r["image"]), str(r["destination_image"]))
        moved_images += 1

        writer.writerow([
            r["group_id"], r["split"], "image",
            r["image"], r["destination_image"]
        ])

        if r["label"].is_file():
            r["destination_label"].parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.move(str(r["label"]), str(r["destination_label"]))
            moved_labels += 1

            writer.writerow([
                r["group_id"], r["split"], "label",
                r["label"], r["destination_label"]
            ])

print("\nQUARANTINE COMPLETED")
print("--------------------")
print("Images moved:", moved_images)
print("Labels moved:", moved_labels)
print("Quarantine folder:", REVIEW_DIR)
print("Manifest:", MANIFEST_CSV)
print("Original dataset_backup was not modified.")
