
import csv
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results" / "duplicate_split_details.csv"
OUTPUT = ROOT / "results" / "duplicate_label_audit.csv"


def get_label_path(image_path):
    path = Path(image_path)
    parts = list(path.parts)

    for i, part in enumerate(parts):
        if part.lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")

    return None


def file_hash(path):
    if not path or not path.exists():
        return "MISSING"

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    groups = defaultdict(list)

    with open(INPUT, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["Group Status"] != "CROSS-SPLIT DUPLICATE":
                continue

            image_path = Path(row["Image Path"])
            label_path = get_label_path(image_path)

            groups[row["Duplicate Group"]].append({
                "split": row["Split"],
                "image": row["Image Name"],
                "image_path": str(image_path),
                "label_path": str(label_path) if label_path else "",
                "label_hash": file_hash(label_path)
            })

    output_rows = []

    for group_id, items in sorted(
        groups.items(), key=lambda x: int(x[0])
    ):
        hashes = [item["label_hash"] for item in items]

        if "MISSING" in hashes:
            status = "MISSING LABEL - CHECK"
        elif len(set(hashes)) == 1:
            status = "LABELS IDENTICAL"
        else:
            status = "LABELS DIFFER - REVIEW"

        for item in items:
            output_rows.append({
                "Duplicate Group": group_id,
                "Split": item["split"],
                "Image Name": item["image"],
                "Label Path": item["label_path"],
                "Label SHA256": item["label_hash"],
                "Group Label Status": status
            })

    with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Duplicate Group",
                "Split",
                "Image Name",
                "Label Path",
                "Label SHA256",
                "Group Label Status"
            ]
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 55)
    print("DUPLICATE LABEL AUDIT")
    print("=" * 55)

    statuses = {}

    for row in output_rows:
        statuses[row["Group Label Status"]] = (
            statuses.get(row["Group Label Status"], 0) + 1
        )

    for status, count in statuses.items():
        print(f"{status}: {count} image entries")

    print("\nReport saved:", OUTPUT)
    print("No images or labels were modified.")


if __name__ == "__main__":
    main()
