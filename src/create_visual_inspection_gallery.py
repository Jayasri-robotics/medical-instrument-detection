
import pandas as pd
import cv2
import html
from pathlib import Path
from urllib.parse import quote

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "results" / "full_dataset_quality_report.csv"
DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "results" / "inspection_gallery"
THUMB_DIR = OUTPUT_DIR / "thumbnails"

THUMB_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("MEDICAL PPE VISUAL INSPECTION GALLERY")
print("=" * 55)

# ==========================================
# LOAD QUALITY REPORT
# ==========================================

df = pd.read_csv(CSV_PATH)

print("\nTotal records:", len(df))

# ==========================================
# FIND DATASET IMAGES
# ==========================================

print("\nIndexing dataset images...")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_index = {}

for path in DATASET_DIR.rglob("*"):

    if path.is_file() and path.suffix.lower() in extensions:

        relative_parts = [
            part.lower() for part in path.relative_to(DATASET_DIR).parts
        ]

        for split in ["train", "valid", "test"]:

            if split in relative_parts:
                image_index[(split, path.name)] = path
                break

print("Images indexed:", len(image_index))

# ==========================================
# GENERATE THUMBNAILS
# ==========================================

cards = []

processed = 0
missing = 0

for index, row in df.iterrows():

    split = str(row["Split"]).lower()
    filename = str(row["Image Name"])

    source = image_index.get((split, filename))

    if source is None:
        missing += 1
        continue

    image = cv2.imread(str(source))

    if image is None:
        missing += 1
        continue

    height, width = image.shape[:2]

    scale = min(240 / width, 180 / height)

    new_size = (
        max(1, int(width * scale)),
        max(1, int(height * scale))
    )

    thumbnail = cv2.resize(image, new_size)

    thumb_name = f"{index}_{source.stem}.jpg"

    thumb_path = THUMB_DIR / thumb_name

    cv2.imwrite(str(thumb_path), thumbnail)

    quality = str(row["Quality Category"])

    sharpness = float(row["Sharpness"])
    brightness = float(row["Brightness"])
    contrast = float(row["Contrast"])

    reason = str(row["Review Reason"])

    card = f"""
    <div class="card"
         data-quality="{html.escape(quality)}"
         data-split="{html.escape(split)}">

        <img src="thumbnails/{quote(thumb_name)}"
             loading="lazy">

        <h4>{html.escape(filename)}</h4>

        <p><b>Split:</b> {html.escape(split)}</p>

        <p><b>Quality:</b> {html.escape(quality)}</p>

        <p><b>Sharpness:</b> {sharpness:.2f}</p>

        <p><b>Brightness:</b> {brightness:.2f}</p>

        <p><b>Contrast:</b> {contrast:.2f}</p>

        <p><b>Review:</b> {html.escape(reason)}</p>

    </div>
    """

    cards.append(card)

    processed += 1

    if processed % 200 == 0:
        print("Processed:", processed)

# ==========================================
# GENERATE HTML GALLERY
# ==========================================

page = f"""
<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<title>Medical PPE Dataset Inspection</title>

<style>

body {{
    font-family: Arial, sans-serif;
    margin: 20px;
    background: #f4f4f4;
}}

h2 {{
    color: #222;
}}

.controls {{
    position: sticky;
    top: 0;
    background: white;
    padding: 15px;
    z-index: 10;
    border-radius: 8px;
    margin-bottom: 20px;
}}

input, select {{
    padding: 10px;
    margin: 5px;
}}

.gallery {{
    display: grid;
    grid-template-columns:
    repeat(auto-fill, minmax(260px, 1fr));
    gap: 15px;
}}

.card {{
    background: white;
    padding: 12px;
    border-radius: 8px;
    overflow-wrap: anywhere;
    box-shadow: 0 2px 5px #ddd;
}}

.card img {{
    width: 100%;
    height: 180px;
    object-fit: contain;
    background: #eee;
}}

.card h4 {{
    font-size: 13px;
}}

.card p {{
    font-size: 12px;
}}

</style>

</head>

<body>

<h2>Medical PPE Dataset - Visual Inspection</h2>

<p>Total records: {len(df)}</p>

<p>Images displayed: {processed}</p>

<p>Missing/unreadable: {missing}</p>

<div class="controls">

<input
    id="search"
    placeholder="Search image name..."
    oninput="filterCards()"
>

<select id="quality" onchange="filterCards()">

<option value="All">All Quality Categories</option>

<option value="High">High</option>

<option value="Medium">Medium</option>

<option value="Low">Low</option>

</select>

<select id="split" onchange="filterCards()">

<option value="All">All Splits</option>

<option value="train">Train</option>

<option value="valid">Valid</option>

<option value="test">Test</option>

</select>

</div>

<div class="gallery" id="gallery">

{''.join(cards)}

</div>

<script>

function filterCards() {{

    let search = document
        .getElementById("search")
        .value.toLowerCase();

    let quality = document
        .getElementById("quality").value;

    let split = document
        .getElementById("split").value;

    document.querySelectorAll(".card").forEach(card => {{

        let matchSearch =
            card.innerText.toLowerCase().includes(search);

        let matchQuality =
            quality === "All" ||
            card.dataset.quality === quality;

        let matchSplit =
            split === "All" ||
            card.dataset.split === split;

        card.style.display =
            matchSearch && matchQuality && matchSplit
            ? "" : "none";

    }});

}}

</script>

</body>

</html>
"""

# ==========================================
# SAVE GALLERY
# ==========================================

OUTPUT_FILE = OUTPUT_DIR / "index.html"

OUTPUT_FILE.write_text(
    page,
    encoding="utf-8"
)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 55)

print("GALLERY GENERATION COMPLETED")

print("=" * 55)

print("Total records:", len(df))

print("Images displayed:", processed)

print("Missing/unreadable:", missing)

print("\nGallery location:")
print(OUTPUT_FILE)

print("\nOriginal dataset files were not modified.")
