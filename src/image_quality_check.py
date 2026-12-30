
import cv2
import csv
from pathlib import Path
import statistics

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

SPLITS = ["train", "valid", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

all_results = []

print("\n========================================")
print(" MEDICAL PPE IMAGE QUALITY CHECK")
print("========================================")

for split in SPLITS:

    image_dir = DATASET_DIR / split / "images"

    if not image_dir.exists():
        print(f"\n{split}: Image folder not found!")
        continue

    image_files = sorted(
        file for file in image_dir.iterdir()
        if file.suffix.lower() in IMAGE_EXTENSIONS
    )

    scores = []

    for image_path in image_files:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur_score = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        scores.append(blur_score)

        all_results.append([
            split,
            image_path.name,
            image.shape[1],
            image.shape[0],
            round(blur_score, 2)
        ])

    if not scores:
        continue

    print(f"\n{split.upper()} DATASET")
    print("----------------------------------------")
    print(f"Total images       : {len(scores)}")
    print(f"Average sharpness  : {statistics.mean(scores):.2f}")
    print(f"Lowest score       : {min(scores):.2f}")
    print(f"Highest score      : {max(scores):.2f}")

    lowest_images = sorted(
        [
            result for result in all_results
            if result[0] == split
        ],
        key=lambda item: item[4]
    )[:5]

    print("\n5 images with lowest sharpness scores:")

    for item in lowest_images:
        print(f"{item[1]}  | Score: {item[4]}")

report_path = RESULTS_DIR / "image_quality_report.csv"

with open(report_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Image Name",
        "Width",
        "Height",
        "Sharpness Score"
    ])

    writer.writerows(all_results)

print("\n========================================")
print(" IMAGE QUALITY CHECK COMPLETED")
print("========================================")
print(f"Images checked: {len(all_results)}")
print(f"Report saved: {report_path}")
