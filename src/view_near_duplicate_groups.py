
import csv
import html
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results" / "near_duplicate_groups_distance_0_4.csv"
OUTPUT = ROOT / "results" / "near_duplicate_review.html"

groups = defaultdict(list)

with INPUT.open("r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        groups[row["group_id"]].append({
            "path": Path(row["image_path"]),
            "split": row["split"],
        })

parts = []

parts.append("""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Near Duplicate Group Review</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #f3f4f6;
    margin: 20px;
}
h1 { text-align: center; }
.group {
    background: white;
    padding: 18px;
    margin: 20px 0;
    border-radius: 10px;
    border: 1px solid #ddd;
}
.images {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 15px;
}
.image-card {
    border: 1px solid #ccc;
    padding: 10px;
    border-radius: 8px;
    overflow-wrap: anywhere;
}
.image-card img {
    width: 100%;
    height: 220px;
    object-fit: contain;
    background: #eee;
}
.filename {
    font-size: 12px;
    margin-top: 8px;
}
.split {
    font-weight: bold;
    color: #2563eb;
}
.missing {
    color: #b91c1c;
    padding: 30px 5px;
}
</style>
</head>
<body>
<h1>Near-Duplicate Review</h1>
<p>Distance threshold: 0–4 | Visual confirmation required</p>
""")

for group_id, images in sorted(
    groups.items(), key=lambda item: int(item[0])
):
    parts.append(
        f'<section class="group"><h2>Group {html.escape(group_id)} '
        f'— {len(images)} images</h2><div class="images">'
    )

    for item in images:
        path = item["path"]

        parts.append('<div class="image-card">')

        if path.exists():
            image_url = path.resolve().as_uri()
            parts.append(
                f'<img src="{html.escape(image_url, quote=True)}" '
                f'alt="Dataset image">'
            )
        else:
            parts.append(
                '<div class="missing">Image file not found</div>'
            )

        parts.append(
            f'<div class="filename">{html.escape(path.name)}</div>'
            f'<div class="split">{html.escape(item["split"])}</div>'
        )
        parts.append('</div>')

    parts.append('</div></section>')

parts.append("</body></html>")

OUTPUT.write_text("\n".join(parts), encoding="utf-8")

print("HTML REVIEWER CREATED")
print("---------------------")
print("Groups:", len(groups))
print("File:", OUTPUT)
