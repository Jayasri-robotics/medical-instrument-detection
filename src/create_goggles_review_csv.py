import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "goggles_manual_review.csv"

rows = [
    ["Image 1", "117", "train", "4", "Unclear", "Review each box boundary"],
    ["Image 2", "133", "train", "4", "Unclear", "Eye protection regions appear plausible"],
    ["Image 3", "144", "train", "1", "Unclear", "Eye protection region needs verification"],
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "sample", "image_id", "split", "goggles_boxes",
        "decision", "notes"
    ])
    writer.writerows(rows)

print("Review CSV created:", OUTPUT)
print("Dataset labels were NOT modified.")
