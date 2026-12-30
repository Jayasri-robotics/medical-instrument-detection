"""Track a surgical instrument in an endoscopy video.
Red = raw path of the box centre, green = notch-filtered path.

Usage:  python track_instrument.py <video> [start_seconds] [duration_seconds]
Output: tracked.mp4 and path.csv
"""
import csv
import math
import sys

import cv2
from ultralytics import YOLO

MODEL = "models/instrument_best.pt"
NOTCH_HZ = 8.0   # frequency to suppress
Q = 1.0          # higher = narrower notch
CONF = 0.4
TRAIL = 60       # number of frames drawn


class Notch:
    """Second-order notch filter for one coordinate."""

    def __init__(self, f0, fs, q, first):
        w = 2 * math.pi * f0 / fs
        alpha = math.sin(w) / (2 * q)
        a0 = 1 + alpha
        self.b0 = self.b2 = 1 / a0
        self.b1 = self.a1 = -2 * math.cos(w) / a0
        self.a2 = (1 - alpha) / a0
        # start "settled" at the first value so the path does not jump
        self.x1 = self.x2 = self.y1 = self.y2 = first

    def step(self, x):
        y = (self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
             - self.a1 * self.y1 - self.a2 * self.y2)
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y


def draw(frame, points, colour):
    for p, q in zip(points, points[1:]):
        if p and q:  # None marks a gap where the tool was lost
            cv2.line(frame, p, q, colour, 2)


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python track_instrument.py <video>")
    cap = cv2.VideoCapture(sys.argv[1])
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {sys.argv[1]}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if NOTCH_HZ >= fps / 2:
        sys.exit(f"Video is {fps:.0f} fps; NOTCH_HZ must be below {fps / 2:.1f}")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter("tracked.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0
    length = float(sys.argv[3]) if len(sys.argv) > 3 else None
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    limit = int(length * fps) if length else float("inf")

    model = YOLO(MODEL)
    raw, smooth, rows = [], [], []
    filters = None
    n = found = 0

    while n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = model.predict(frame, conf=CONF, verbose=False)[0].boxes
        if len(boxes):
            i = int(boxes.conf.argmax())  # follow the most confident tool
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if filters is None:
                filters = (Notch(NOTCH_HZ, fps, Q, cx), Notch(NOTCH_HZ, fps, Q, cy))
            fx, fy = filters[0].step(cx), filters[1].step(cy)
            raw.append((int(cx), int(cy)))
            smooth.append((int(fx), int(fy)))
            rows.append([n, cx, cy, fx, fy])
            found += 1
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), 2)
        else:
            filters = None
            raw.append(None)
            smooth.append(None)

        draw(frame, raw[-TRAIL:], (0, 0, 255))
        draw(frame, smooth[-TRAIL:], (0, 255, 0))
        out.write(frame)
        n += 1
        if n % 25 == 0:
            print(f"{n} frames done")

    cap.release()
    out.release()
    with open("path.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "raw_x", "raw_y", "filtered_x", "filtered_y"])
        writer.writerows(rows)
    print(f"Tool found in {found} of {n} frames. Saved tracked.mp4 and path.csv")


if __name__ == "__main__":
    main()
