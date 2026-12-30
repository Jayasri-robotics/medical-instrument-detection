"""Make a test video (endo.mp4) from a Kvasir-Instrument test image.

The motion is SYNTHETIC: a slow drift plus an added 8 Hz shake.

Usage: python make_test_video.py <kvasir-instrument.zip> [image number]
"""
import math
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

FPS, SECONDS = 30, 10
SHAKE_HZ, SHAKE_PX = 8.0, 20


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python make_test_video.py <kvasir-instrument.zip>")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(sys.argv[1]) as z:
            z.extractall(root)
        for t in list(root.rglob("*.tar.gz")):
            with tarfile.open(t) as tf:
                tf.extractall(t.parent, filter="data")
        images = {p.stem: p for p in root.rglob("*.jpg")}
        split = next(root.rglob("test.txt")).read_text().split()
        paths = [images[Path(n).stem] for n in split[:20]]
        if len(sys.argv) < 3:
            # no number given: save a numbered sheet so you can pick one
            tiles = []
            for i, path in enumerate(paths, 1):
                tile = cv2.resize(cv2.imread(str(path)), (320, 256))
                cv2.putText(tile, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 255), 3)
                tiles.append(tile)
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
            rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
            cv2.imwrite("candidates.jpg", np.vstack(rows))
            print("Saved candidates.jpg. Run again with the image number at the end.")
            return
        best = cv2.imread(str(paths[int(sys.argv[2]) - 1]))
        model = YOLO("models/instrument_best.pt")
        boxes = model.predict(best, verbose=False)[0].boxes
        if not len(boxes):
            sys.exit("No tool detected in that image. Try another number.")
        best_conf = float(boxes.conf.max())

    h, w = best.shape[:2]
    # black margin so the picture (and the tool box) is never cut while moving
    pad = int(0.05 * w) + SHAKE_PX + 10
    big = cv2.copyMakeBorder(best, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    h, w_out = big.shape[:2]
    out = cv2.VideoWriter("endo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w_out, h))
    for i in range(FPS * SECONDS):
        t = i / FPS
        phase = 2 * math.pi * SHAKE_HZ * t
        dx = 0.05 * w * math.sin(2 * math.pi * 0.3 * t) + SHAKE_PX * math.sin(phase)
        dy = 0.04 * h * math.sin(2 * math.pi * 0.2 * t) + SHAKE_PX * math.cos(phase)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        out.write(cv2.warpAffine(big, m, (w_out, h)))
    out.release()
    print(f"Saved endo.mp4 (detection confidence {best_conf:.2f})")


if __name__ == "__main__":
    main()
