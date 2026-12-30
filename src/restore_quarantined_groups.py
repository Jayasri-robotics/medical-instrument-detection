
import csv
import shutil
from pathlib import Path

PROJECT = Path(r"C:\Users\DELL\Combined_Medical_Object_Detection")
MANIFEST = PROJECT / "results" / "nonmedical_groups_quarantine_manifest.csv"

def main():
    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print("Manifest entries:", len(rows))

    # Check every source and destination before restoring anything.
    problems = []

    for row in rows:
        source = Path(row["quarantine_path"])
        destination = Path(row["original_path"])

        if not source.is_file():
            problems.append(f"Missing quarantine file: {source}")
        if destination.exists():
            problems.append(f"Original path already exists: {destination}")

    if problems:
        print("\nRESTORE STOPPED. Problems found:")
        for problem in problems[:20]:
            print("-", problem)
        print("No files were restored.")
        return

    print("Pre-check passed. No conflicts found.")
    confirm = input("Type RESTORE to restore all files: ")

    if confirm != "RESTORE":
        print("Cancelled. No files restored.")
        return

    restored = 0

    for row in rows:
        source = Path(row["quarantine_path"])
        destination = Path(row["original_path"])

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        restored += 1

    print(f"\nRESTORE COMPLETED: {restored} files restored.")
    print("Images and labels restored to their original folders.")

if __name__ == "__main__":
    main()
