from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent

stem = "117_png_jpg.rf.4b70bc23a489c327f7e2138588f18cda"

image_path = ROOT / "dataset/train/images" / f"{stem}.jpg"
label_path = ROOT / "dataset/train/labels" / f"{stem}.txt"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

if not label_path.exists():
    raise FileNotFoundError(f"Label not found: {label_path}")

h, w = image.shape[:2]

for line in label_path.read_text().splitlines():
    parts = line.split()
    class_id = int(parts[0])
    xc, yc, bw, bh = map(float, parts[1:5])

    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)
    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)

    color = (0, 255, 0) if class_id == 2 else (180, 180, 180)
    name = "GOGGLES" if class_id == 2 else f"CLASS {class_id}"

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, name, (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

output = ROOT / "results/goggles_117_overlay.jpg"
cv2.imwrite(str(output), image)
print(f"Saved successfully: {output}")
