
import cv2
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Preliminary screening thresholds.
# These are not universal medical-image quality standards.
BLUR_LOW = 50
BLUR_MEDIUM = 150
CONTRAST_LOW = 15
CONTRAST_MEDIUM = 25
MIN_WIDTH = 320
MIN_HEIGHT = 320

all_results = []
summary = []

def classify_image(width, height, sharpness, brightness, contrast):

    reasons = []

    if width < MIN_WIDTH or height < MIN_HEIGHT:
        reasons.append("Low resolution")

    if sharpness < BLUR_LOW:
        reasons.append("Very low sharpness")
    elif sharpness < BLUR_MEDIUM:
        reasons.append("Moderate sharpness")

    if contrast < CONTRAST_LOW:
        reasons.append("Very low contrast")
    elif contrast < CONTRAST_MEDIUM:
        reasons.append("Low contrast")

    if brightness < 30:
        reasons.append("Too dark")
    elif brightness > 225:
        reasons.append("Too bright")

    if (
        width < MIN_WIDTH
        or height < MIN_HEIGHT
        or sharpness < BLUR_LOW
        or contrast < CONTRAST_LOW
        or brightness < 30
        or brightness > 225
    ):
        category = "Low Quality"

    elif (
        sharpness < BLUR_MEDIUM
        or contrast < CONTRAST_MEDIUM
    ):
        category = "Medium Quality"

    else:
        category = "High Quality"

    return category, "; ".join(reasons) if reasons else "No basic quality flags"


print("\n============================================")
print(" COMPLETE MEDICAL PPE DATASET QUALITY REPORT")
print("============================================")

for split in SPLITS:

    image_dir = DATASET_DIR / split / "images"

    if not image_dir.exists():
        print(f"\n{split}: Folder not found")
        continue

    image_files = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    split_results = []
    unreadable_count = 0

    for image_path in image_files:

        image = cv2.imread(str(image_path))

        if image is None:
            unreadable_count += 1

            result = [
                split,
                image_path.name,
                0, 0, 0, 0, 0,
                "Unreadable",
                "Image could not be opened"
            ]

            all_results.append(result)
            split_results.append(result)
            continue

        height, width = image.shape[:2]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        sharpness = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        brightness = gray.mean()
        contrast = gray.std()

        category, reason = classify_image(
            width,
            height,
            sharpness,
            brightness,
            contrast
        )

        result = [
            split,
            image_path.name,
            width,
            height,
            round(sharpness, 2),
            round(brightness, 2),
            round(contrast, 2),
            category,
            reason
        ]

        all_results.append(result)
        split_results.append(result)

    counts = Counter(row[7] for row in split_results)

    print(f"\n{split.upper()} DATASET")
    print("--------------------------------------------")
    print(f"Total images   : {len(image_files)}")
    print(f"High Quality   : {counts['High Quality']}")
    print(f"Medium Quality : {counts['Medium Quality']}")
    print(f"Low Quality    : {counts['Low Quality']}")
    print(f"Unreadable     : {counts['Unreadable']}")

    summary.append([
        split,
        len(image_files),
        counts["High Quality"],
        counts["Medium Quality"],
        counts["Low Quality"],
        counts["Unreadable"]
    ])

# Save detailed image report
report_path = RESULTS_DIR / "full_dataset_quality_report.csv"

with open(report_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Image Name",
        "Width",
        "Height",
        "Sharpness",
        "Brightness",
        "Contrast",
        "Quality Category",
        "Review Reason"
    ])

    writer.writerows(all_results)

# Save split-wise summary
summary_path = RESULTS_DIR / "quality_summary.csv"

with open(summary_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Total Images",
        "High Quality",
        "Medium Quality",
        "Low Quality",
        "Unreadable"
    ])

    writer.writerows(summary)

print("\n============================================")
print(" QUALITY ANALYSIS COMPLETED")
print("============================================")
print(f"Total images analysed: {len(all_results)}")
print(f"\nDetailed report: {report_path}")
print(f"Summary report : {summary_path}")

print("\nNOTE:")
print("Categories are preliminary screening results.")
print("Visual inspection is required before excluding images.")
print("Original dataset files were not modified.")
