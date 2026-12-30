
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = ["Coverall", "Gloves", "Goggles", "Mask"]
SPLITS = ["train", "valid", "test"]

stats = defaultdict(lambda: {
    "count": 0,
    "small": 0,
    "medium": 0,
    "large": 0,
    "invalid": 0
})

for split in SPLITS:
    label_dir = ROOT / "dataset" / split / "labels"

    if not label_dir.exists():
        print(f"Missing folder: {label_dir}")
        continue

    for file in label_dir.glob("*.txt"):
        for line_number, line in enumerate(
            file.read_text(encoding="utf-8").splitlines(), 1
        ):
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                cls = int(float(parts[0]))
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                continue

            if cls not in range(len(CLASS_NAMES)):
                continue

            if not (0 < w <= 1 and 0 < h <= 1):
                stats[(split, cls)]["invalid"] += 1
                continue

            area = w * h
            s = stats[(split, cls)]
            s["count"] += 1

            if area < 0.01:
                s["small"] += 1
            elif area < 0.10:
                s["medium"] += 1
            else:
                s["large"] += 1

print("\nBOUNDING BOX SIZE ANALYSIS")
print("=" * 75)

for split in SPLITS:
    print(f"\n{split.upper()}")
    print(f"{'Class':<12} {'Total':>8} {'Small':>8} "
          f"{'Medium':>8} {'Large':>8} {'Invalid':>8}")

    for cls, name in enumerate(CLASS_NAMES):
        s = stats[(split, cls)]
        print(
            f"{name:<12} {s['count']:>8} "
            f"{s['small']:>8} {s['medium']:>8} "
            f"{s['large']:>8} {s['invalid']:>8}"
        )
