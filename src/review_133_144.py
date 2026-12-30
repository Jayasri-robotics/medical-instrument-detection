from pathlib import Path
import cv2

root = Path(__file__).resolve().parent.parent

samples = {
    "133": "133_png_jpg.rf.6f75b2d55377a0465063b7009ada7489",
    "144": "144_png_jpg.rf.647ab9ecc725b50d89966b68e24b402f"
}

out = root / "results"
out.mkdir(exist_ok=True)

for sid, stem in samples.items():
    img = cv2.imread(str(root / "dataset/train/images" / (stem + ".jpg")))
    label = root / "dataset/train/labels" / (stem + ".txt")

    if img is None or not label.exists():
        print("Missing:", sid)
        continue

    h, w = img.shape[:2]
    boxes = []

    for line in label.read_text().splitlines():
        p = line.split()
        if len(p) != 5 or int(float(p[0])) != 2:
            continue

        x, y, bw, bh = map(float, p[1:])
        x1, y1 = int((x-bw/2)*w), int((y-bh/2)*h)
        x2, y2 = int((x+bw/2)*w), int((y+bh/2)*h)

        pad_x, pad_y = max(60, x2-x1), max(60, y2-y1)
        crop = img[max(0,y1-pad_y):min(h,y2+pad_y),
                   max(0,x1-pad_x):min(w,x2+pad_x)].copy()

        cv2.rectangle(crop,
                      (max(0,x1-max(0,x1-pad_x)), max(0,y1-max(0,y1-pad_y))),
                      (min(w,x2)-max(0,x1-pad_x), min(h,y2)-max(0,y1-pad_y)),
                      (0,255,0), 2)
        boxes.append(crop)

    if boxes:
        path = out / f"{sid}_box_crops"
        path.mkdir(exist_ok=True)
        for i, crop in enumerate(boxes, 1):
            cv2.imwrite(str(path / f"box_{i}.jpg"), crop)

    print(f"Image {sid}: {len(boxes)} Goggles crops saved")

print("Finished")
