from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
classes = {"Coverall": 0, "Gloves": 1, "Goggles": 2, "Mask": 3}

for split in ["train", "valid", "test"]:
    image_dir = ROOT / "dataset" / split / "images"
    label_dir = ROOT / "dataset" / split / "labels"

    for image_id in ["117", "133", "144"]:
        matches = list(image_dir.glob(f"{image_id}_*"))
        for image in matches:
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                continue

            goggles = 0
            for line in label.read_text().splitlines():
                p = line.split()
                if len(p) == 5 and int(float(p[0])) == 2:
                    goggles += 1

            print(f"{split} | {image.name} | Goggles boxes: {goggles} | Label: {label.name}")
