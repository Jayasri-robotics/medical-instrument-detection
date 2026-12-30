from pathlib import Path
import cv2
import math

ROOT = Path(__file__).resolve().parent.parent
folder = ROOT / "results" / "goggles_box_crops"
output = ROOT / "results" / "goggles_contact_sheet.jpg"

files = sorted(folder.glob("*.jpg"))
if not files:
    raise SystemExit("No crop images found!")

cell_w, cell_h = 360, 280
cols = 3
rows = math.ceil(len(files) / cols)

sheet = 255 * __import__("numpy").ones(
    (rows * cell_h, cols * cell_w, 3), dtype="uint8"
)

for i, path in enumerate(files):
    img = cv2.imread(str(path))
    if img is None:
        continue

    img.thumbnail if False else None
    h, w = img.shape[:2]
    scale = min((cell_w - 20) / w, (cell_h - 55) / h)
    resized = cv2.resize(img, (int(w*scale), int(h*scale)))

    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    rh, rw = resized.shape[:2]
    sheet[y+40:y+40+rh, x+(cell_w-rw)//2:x+(cell_w-rw)//2+rw] = resized

    label = path.stem.replace("_png_jpg.rf.", " | ").replace("_goggles_", " | Box ")
    cv2.putText(sheet, label[-48:], (x+8, y+25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

cv2.imwrite(str(output), sheet)
print("Contact sheet saved:", output)
print("Total crops:", len(files))
