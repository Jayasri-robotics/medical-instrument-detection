
import csv
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "results" / "duplicate_images_report.csv"
OUTPUT_GROUPS = PROJECT_DIR / "results" / "duplicate_split_summary.csv"
OUTPUT_DETAILS = PROJECT_DIR / "results" / "duplicate_split_details.csv"


def find_split(image_path):
    parts = [part.lower() for part in Path(image_path).parts]

    for split in ("train", "valid", "test"):
        if split in parts:
            return split

    return "unknown"


def main():
    if not INPUT_FILE.exists():
        print("ERROR: Duplicate report not found:")
        print(INPUT_FILE)
        return

    groups = defaultdict(list)

    with open(INPUT_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {"Duplicate Group", "Image Name", "Image Path"}
        if not required.issubset(reader.fieldnames or []):
            print("ERROR: Required columns are missing.")
            print("Found columns:", reader.fieldnames)
            return

        for row in reader:
            group_id = row["Duplicate Group"]
            image_path = row["Image Path"]
            split = find_split(image_path)

            groups[group_id].append({
                "image_name": row["Image Name"],
                "image_path": image_path,
                "split": split
            })

    group_rows = []
    detail_rows = []

    cross_split_count = 0
    same_split_count = 0
    unknown_count = 0
    split_patterns = Counter()

    for group_id, images in sorted(
        groups.items(), key=lambda item: int(item[0])
    ):
        splits = sorted(set(image["split"] for image in images))
        known_splits = [s for s in splits if s != "unknown"]

        if "unknown" in splits:
            status = "CHECK PATH"
            unknown_count += 1
        elif len(known_splits) > 1:
            status = "CROSS-SPLIT DUPLICATE"
            cross_split_count += 1
            split_patterns[" + ".join(known_splits)] += 1
        else:
            status = "SAME-SPLIT DUPLICATE"
            same_split_count += 1

        group_rows.append({
            "Duplicate Group": group_id,
            "Total Copies": len(images),
            "Splits Found": " + ".join(splits),
            "Split Count": len(known_splits),
            "Status": status,
            "Image Names": " | ".join(
                image["image_name"] for image in images
            )
        })

        for image in images:
            detail_rows.append({
                "Duplicate Group": group_id,
                "Image Name": image["image_name"],
                "Split": image["split"],
                "Image Path": image["image_path"],
                "Group Status": status,
                "All Group Splits": " + ".join(splits)
            })

    OUTPUT_GROUPS.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_GROUPS, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Duplicate Group",
                "Total Copies",
                "Splits Found",
                "Split Count",
                "Status",
                "Image Names"
            ]
        )
        writer.writeheader()
        writer.writerows(group_rows)

    with open(OUTPUT_DETAILS, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Duplicate Group",
                "Image Name",
                "Split",
                "Image Path",
                "Group Status",
                "All Group Splits"
            ]
        )
        writer.writeheader()
        writer.writerows(detail_rows)

    print("\n" + "=" * 55)
    print("DUPLICATE SPLIT ANALYSIS")
    print("=" * 55)
    print("Duplicate groups:", len(groups))
    print("Cross-split groups:", cross_split_count)
    print("Same-split groups:", same_split_count)
    print("Groups needing path check:", unknown_count)

    print("\nCross-split patterns:")
    if split_patterns:
        for pattern, count in sorted(split_patterns.items()):
            print(f"{pattern}: {count} groups")
    else:
        print("No cross-split duplicates found.")

    print("\nReports saved:")
    print(OUTPUT_GROUPS)
    print(OUTPUT_DETAILS)

    print("\nOriginal dataset was NOT modified.")
    print("No images or labels were deleted.")


if __name__ == "__main__":
    main()
