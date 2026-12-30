"""Train the instrument detector (run on a GPU, for example Google Colab).

Extract kvasir-instrument.zip (and the .tar.gz files inside it) into ./raw first.
"""
import json
import random
import shutil
from pathlib import Path

from ultralytics import YOLO


def find(name):
    return next(Path("raw").rglob(name))


def ids(name):
    return [Path(x.strip()).stem for x in find(name).read_text().splitlines() if x.strip()]


boxes = json.loads(find("bboxes.json").read_text())
images = {p.stem: p for p in Path("raw").rglob("*.jpg")}
train, test = ids("train.txt"), ids("test.txt")
random.seed(0)
random.shuffle(train)
n = len(train) // 10

for split, keys in {"val": train[:n], "train": train[n:], "test": test}.items():
    image_dir, label_dir = Path("data/images") / split, Path("data/labels") / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        entry = boxes[key]
        w, h = entry["width"], entry["height"]
        rows = [f"0 {(b['xmin'] + b['xmax']) / 2 / w} {(b['ymin'] + b['ymax']) / 2 / h} "
                f"{(b['xmax'] - b['xmin']) / w} {(b['ymax'] - b['ymin']) / h}"
                for b in entry["bbox"]]
        shutil.copy(images[key], image_dir / f"{key}.jpg")
        (label_dir / f"{key}.txt").write_text("\n".join(rows))

Path("data.yaml").write_text(
    f"path: {Path('data').resolve().as_posix()}\ntrain: images/train\n"
    "val: images/val\ntest: images/test\nnames: [instrument]\n")

model = YOLO("yolo11n.pt")
model.train(data="data.yaml", epochs=50, imgsz=640)
YOLO(model.trainer.best).val(data="data.yaml", split="test")
