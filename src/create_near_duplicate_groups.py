
import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "near_duplicate_candidates.csv"
OUTPUT_MEMBERS = ROOT / "results" / "near_duplicate_groups_distance_0_4.csv"
OUTPUT_SUMMARY = ROOT / "results" / "near_duplicate_group_summary_distance_0_4.csv"

MAX_DISTANCE = 4


def find_column(headers, options):
    lookup = {h.strip().lower(): h for h in headers}
    for option in options:
        if option in lookup:
            return lookup[option]
    return None


def resolve_image_path(value):
    path = Path(value.strip())

    if path.is_absolute() and path.exists():
        return path.resolve()

    candidate = (ROOT / path).resolve()
    if candidate.exists():
        return candidate

    # Fallback: locate by filename inside dataset folders
    matches = list((ROOT / "dataset").rglob(path.name))
    if matches:
        return matches[0].resolve()

    return candidate


# Union-Find: connect related image pairs
parent = {}
rank = {}


def add(x):
    if x not in parent:
        parent[x] = x
        rank[x] = 0


def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]


def union(a, b):
    ra, rb = find(a), find(b)
    if ra == rb:
        return

    if rank[ra] < rank[rb]:
        ra, rb = rb, ra

    parent[rb] = ra

    if rank[ra] == rank[rb]:
        rank[ra] += 1


if not INPUT.exists():
    raise FileNotFoundError(f"CSV not found: {INPUT}")

with INPUT.open("r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    headers = reader.fieldnames or []

    col_a = find_column(headers, ["image_1", "image1", "file_1", "path_1"])
    col_b = find_column(headers, ["image_2", "image2", "file_2", "path_2"])
    col_d = find_column(headers, ["hash_distance", "distance", "hamming_distance"])

    if not all([col_a, col_b, col_d]):
        raise ValueError(
            "CSV columns not recognized. Found columns: " + str(headers)
        )

    accepted_pairs = []
    pair_distances = defaultdict(list)

    for row in reader:
        try:
            distance = int(float(row[col_d]))
        except (ValueError, TypeError):
            continue

        if distance > MAX_DISTANCE:
            continue

        a = str(resolve_image_path(row[col_a]))
        b = str(resolve_image_path(row[col_b]))

        if a == b:
            continue

        add(a)
        add(b)
        union(a, b)

        pair = tuple(sorted((a, b)))
        pair_distances[pair].append(distance)

        accepted_pairs.append((a, b, distance))


# Build connected groups
components = defaultdict(set)

for image in parent:
    components[find(image)].add(image)

groups = [
    sorted(images)
    for images in components.values()
    if len(images) >= 2
]

groups.sort(key=lambda group: (-len(group), group[0]))

# Map each image to its group
image_group = {}
for group_id, images in enumerate(groups, start=1):
    for image in images:
        image_group[image] = group_id

# Count unique accepted pairs in each group
group_pairs = defaultdict(list)

for (a, b), distances in pair_distances.items():
    group_id = image_group.get(a)
    if group_id is not None and image_group.get(b) == group_id:
        group_pairs[group_id].append(min(distances))

# Save one row per image
with OUTPUT_MEMBERS.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow([
        "group_id", "image_count", "split", "image_path"
    ])

    for group_id, images in enumerate(groups, start=1):
        for image in images:
            path = Path(image)
            split = next(
                (part for part in path.parts
                 if part.lower() in ("train", "valid", "test")),
                "unknown"
            )
            writer.writerow([
                group_id, len(images), split, image
            ])

# Save one row per group
with OUTPUT_SUMMARY.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow([
        "group_id", "image_count", "candidate_pair_count",
        "minimum_hash_distance"
    ])

    for group_id, images in enumerate(groups, start=1):
        distances = group_pairs[group_id]
        writer.writerow([
            group_id,
            len(images),
            len(distances),
            min(distances) if distances else ""
        ])

print("\nNEAR-DUPLICATE GROUPING COMPLETED")
print("--------------------------------")
print("Distance filter: 0 to 4")
print("Accepted candidate pairs:", len(pair_distances))
print("Candidate groups:", len(groups))
print("Images inside groups:", len(image_group))
print("Images not in any group:", "Not calculated (not in pair CSV)")
print("\nLargest groups:")
for group_id, images in enumerate(groups[:15], start=1):
    print(f"Group {group_id}: {len(images)} images")

print("\nSaved:")
print(OUTPUT_MEMBERS)
print(OUTPUT_SUMMARY)
print("\nNo images were moved or deleted.")
