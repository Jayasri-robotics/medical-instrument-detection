from pathlib import Path
import re

root = Path("dataset")
ids = {"117", "133", "144"}
for img in root.rglob("*"):
    if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    if not any(re.search(rf"(?<!\d){i}(?!\d)", img.stem) for i in ids):
        continue
    label = root / img.parent.parent.name / "labels" / (img.stem + ".txt")
    boxes = [x for x in label.read_text().splitlines() if x.split()[0] == "2"] if label.exists() else []
    print(f"{img} | Goggles boxes: {len(boxes)} | Label exists: {label.exists()}")
