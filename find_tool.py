"""Find the moments in a video where the model sees an instrument.

Usage:  python find_tool.py <video>
Output: found.jpg (frames with boxes, labelled with the time in seconds)
"""
import sys

import cv2
import numpy as np
from ultralytics import YOLO

STEP = 3  # check one frame every STEP seconds

cap = cv2.VideoCapture(sys.argv[1])
if not cap.isOpened():
    sys.exit(f"Cannot open video: {sys.argv[1]}")
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)
model = YOLO("models/instrument_best.pt")

hits = []
for t in range(0, int(duration), STEP):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, conf=0.25, verbose=False)[0]
    if len(result.boxes):
        hits.append((float(result.boxes.conf.max()), t, result.plot()))

print(f"Video length: {duration:.0f} s. Tool seen at {len(hits)} checked times.")
if not hits:
    sys.exit("The model did not see a tool at any checked time.")

best = sorted(sorted(hits, key=lambda h: h[0], reverse=True)[:20], key=lambda h: h[1])
tiles = []
for conf, t, image in best:
    tile = cv2.resize(image, (384, 216))
    cv2.putText(tile, f"{t}s {conf:.2f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2)
    tiles.append(tile)
tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
cv2.imwrite("found.jpg", np.vstack(
    [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
print("Saved found.jpg")
