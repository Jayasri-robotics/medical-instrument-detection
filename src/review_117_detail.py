from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
stem = "117_png_jpg.rf.4b70bc23a489c327f7e2138588f18cda"

img = cv2.imread(str(ROOT / "dataset/train/images" / f"{stem}.jpg"))
label = ROOT / "dataset/train/labels" / f"{stem}.txt"

if img is None or not label.exists():
    raise SystemExit("Image or label not found")

h, w = img.shape[:2]
crops = []

for line in label.read_text().splitlines():
    p = line.split()
    if len(p) != 5 or int(float(p[0])) != 2:
        continue

    _, x, y, bw, bh = p
    x, y, bw, bh = map(float, (x, y, bw, bh))

    x1, y1 = int((x-bw/2)*w), int((y-bh/2)*h)
    x2, y2 = int((x+bw/2)*w), int((y+bh/2)*h)

    px, py = max(60, int((x2-x1)*3)), max(60, int((y2-y1)*3))
    left, top = max(0, x1-px), max(0, y1-py)
    right, bottom = min(w, x2+px), min(h, y2+py)

    crop = img[top:bottom, left:right].copy()
    cv2.rectangle(crop, (x1-left, y1-top), (x2-left, y2-top), (0,255,0), 2)
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    crops.append(crop)

cell_w, cell_h = 600, 420
sheet = np.full((cell_h*2, cell_w*2, 3), 255, dtype=np.uint8)

for i, crop in enumerate(crops):
    ch, cw = crop.shape[:2]
    scale = min((cell_w-20)/cw, (cell_h-50)/ch)
    crop = cv2.resize(crop, (int(cw*scale), int(ch*scale)))
    x, y = (i%2)*cell_w, (i//2)*cell_h
    rh, rw = crop.shape[:2]
    sheet[y+40:y+40+rh, x+(cell_w-rw)//2:x+(cell_w-rw)//2+rw] = crop
    cv2.putText(sheet, f"Goggles Box {i+1}", (x+12,y+25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

out = ROOT / "results" / "117_detailed_review.jpg"
cv2.imwrite(str(out), sheet)
print("Saved:", out)
print("Goggles boxes:", len(crops))
