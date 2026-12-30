
import cv2
import random
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

# ==========================================
# CLASS INFORMATION
# ==========================================

CLASS_NAMES = [
    "Coverall",
    "Gloves",
    "Goggles",
    "Mask"
]

# Colors for each class (BGR format)
CLASS_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 165, 255),
    (255, 0, 255)
]

# ==========================================
# SELECT DATASET SPLIT
# ==========================================

SPLIT = "train"

IMAGE_DIR = DATASET_DIR / SPLIT / "images"
LABEL_DIR = DATASET_DIR / SPLIT / "labels"

# ==========================================
# FIND IMAGE FILES
# ==========================================

image_extensions = [
    ".jpg", ".jpeg", ".png", ".bmp"
]

images = sorted([
    file for file in IMAGE_DIR.iterdir()
    if file.suffix.lower() in image_extensions
])

if not images:
    raise FileNotFoundError(
        f"No images found in {IMAGE_DIR}"
    )

# ==========================================
# SELECT ONE IMAGE WITH ANNOTATIONS
# ==========================================

selected_image = None
selected_label = None

for image_path in images:

    label_path = LABEL_DIR / (image_path.stem + ".txt")

    if not label_path.exists():
        continue

    if label_path.stat().st_size == 0:
        continue

    selected_image = image_path
    selected_label = label_path
    break

if selected_image is None:
    raise FileNotFoundError(
        "No image with non-empty annotations found."
    )

# ==========================================
# LOAD IMAGE
# ==========================================

image = cv2.imread(str(selected_image))

if image is None:
    raise ValueError("Unable to load selected image.")

image_height, image_width = image.shape[:2]

print("Selected image:", selected_image.name)
print("Image dimensions:", image_width, "x", image_height)

# ==========================================
# READ YOLO ANNOTATIONS
# ==========================================

with open(selected_label, "r") as file:

    annotations = file.readlines()

box_count = 0

for line in annotations:

    values = line.strip().split()

    if len(values) != 5:
        print("Skipping invalid annotation:", line)
        continue

    try:
        class_id = int(values[0])

        x_center, y_center, box_width, box_height = map(
            float, values[1:]
        )

    except ValueError:
        print("Skipping invalid values:", line)
        continue

    if not 0 <= class_id < len(CLASS_NAMES):
        print("Skipping invalid class ID:", class_id)
        continue

    # ======================================
    # CONVERT YOLO COORDINATES TO PIXELS
    # ======================================

    x_center *= image_width
    y_center *= image_height

    box_width *= image_width
    box_height *= image_height

    x1 = int(x_center - box_width / 2)
    y1 = int(y_center - box_height / 2)

    x2 = int(x_center + box_width / 2)
    y2 = int(y_center + box_height / 2)

    # Keep coordinates inside image boundaries
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))

    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))

    # ======================================
    # DRAW BOUNDING BOX
    # ======================================

    color = CLASS_COLORS[class_id]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # ======================================
    # DISPLAY CLASS NAME
    # ======================================

    class_name = CLASS_NAMES[class_id]

    cv2.putText(
        image,
        class_name,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    box_count += 1

# ==========================================
# SAVE RESULT
# ==========================================

output_path = RESULT_DIR / "annotation_preview.jpg"

success = cv2.imwrite(
    str(output_path),
    image
)

if not success:
    raise RuntimeError("Unable to save annotated image.")

# ==========================================
# DISPLAY INFORMATION
# ==========================================

print("\n" + "=" * 45)
print("ANNOTATION VISUALIZATION COMPLETED")
print("=" * 45)

print("Image:", selected_image.name)
print("Annotations:", box_count)
print("Saved at:", output_path)

# Display image
cv2.imshow(
    "Medical PPE - Annotation Verification",
    image
)

cv2.waitKey(0)
cv2.destroyAllWindows()
