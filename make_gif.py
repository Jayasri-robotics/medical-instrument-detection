"""Make a side-by-side GIF: raw path (left) and filtered path (right).

Run after track_instrument.py on endo.mp4. Reads endo.mp4 and path.csv, saves tracking_demo.gif.
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TRAIL, STEP, WIDTH = 30, 4, 320
MODEL = "models/instrument_best.pt"

with open("path.csv", newline="") as f:
    rows = {int(r["frame"]): r for r in csv.DictReader(f)}


def panel(small, scale, n, prefix, colour, label):
    img = small.copy()

    def point(i):
        return (int(float(rows[i][prefix + "_x"]) * scale),
                int(float(rows[i][prefix + "_y"]) * scale))

    for i in range(max(1, n - TRAIL), n + 1):
        if i in rows and i - 1 in rows:
            cv2.line(img, point(i - 1), point(i), colour, 2)
    if n in rows:
        cv2.circle(img, point(n), 5, colour, -1)
    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


model = None
if Path(MODEL).exists():
    from ultralytics import YOLO
    model = YOLO(MODEL)

cap = cv2.VideoCapture("endo.mp4")
frames, n = [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if n % STEP == 0:
        scale = WIDTH / frame.shape[1]
        small = cv2.resize(frame, (WIDTH, int(frame.shape[0] * scale)))
        if model is not None:
            boxes = model.predict(frame, conf=0.4, verbose=False)[0].boxes
            if len(boxes):
                x1, y1, x2, y2 = (boxes.xyxy[int(boxes.conf.argmax())] * scale).tolist()
                cv2.rectangle(small, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), 2)
        both = np.hstack([panel(small, scale, n, "raw", (0, 0, 255), "Raw"),
                          panel(small, scale, n, "filtered", (0, 255, 0), "Filtered")])
        frames.append(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
    n += 1
cap.release()
if not frames:
    raise SystemExit("endo.mp4 not found or empty")
# One shared palette with pure red, green and box colour, so thin lines keep their colour in the GIF
base = Image.fromarray(np.vstack(frames[::10])).quantize(colors=250)
colours = base.getpalette()[:250 * 3]
colours += [255, 0, 0, 0, 255, 0, 0, 200, 255, 255, 255, 255]
palette = Image.new("P", (1, 1))
palette.putpalette(colours)
images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
images[0].save("tracking_demo.gif", save_all=True, append_images=images[1:], duration=133, loop=0)
print(f"Saved tracking_demo.gif ({len(images)} frames)")
