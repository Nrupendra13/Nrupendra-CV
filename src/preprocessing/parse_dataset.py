import os
import xml.etree.ElementTree as ET
import json
import shutil
import random
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
RAW2_DIR   = r"C:\Users\nsk05\data\raw2"
OUTPUT_DIR = r"C:\Users\nsk05\anpr_project\data\processed"
SPLITS     = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED       = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ── XML parser ────────────────────────────────────────────────────────────────
def parse_xml(xml_path: str):
    """
    Returns list of dicts:
    {plate_text, xmin, ymin, xmax, ymax, img_width, img_height}
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size  = root.find("size")
        img_w = int(size.find("width").text)
        img_h = int(size.find("height").text)

        annotations = []
        for obj in root.findall("object"):
            name = obj.find("name").text.strip().upper()

            # Skip non-plate labels (dog, person, cat etc from classes.txt)
            if not is_valid_plate(name):
                continue

            bbox = obj.find("bndbox")
            xmin = int(float(bbox.find("xmin").text))
            ymin = int(float(bbox.find("ymin").text))
            xmax = int(float(bbox.find("xmax").text))
            ymax = int(float(bbox.find("ymax").text))

            annotations.append({
                "plate_text": name,
                "xmin": xmin, "ymin": ymin,
                "xmax": xmax, "ymax": ymax,
                "img_width": img_w, "img_height": img_h
            })
        return annotations

    except Exception as e:
        return []


def is_valid_plate(name: str) -> bool:
    """
    Basic filter: Indian plates are 6-12 chars,
    start with 2 letters (state code), skip generic labels.
    """
    SKIP = {"DOG","PERSON","CAT","TV","CAR","MEATBALLS","MARINARA",
            "TOMATO","CHICKEN","FRENCH","RIBS","PULLED","HAMBURGER","CAVITY"}
    if name in SKIP:
        return False
    if len(name) < 4:
        return False
    # Must start with at least 2 uppercase letters
    if not (name[0].isalpha() and name[1].isalpha()):
        return False
    return True


# ── Collect all samples ───────────────────────────────────────────────────────
def collect_samples(raw2_dir: str):
    """
    Walk all three source folders and collect (image_path, annotations) pairs.
    """
    samples = []
    search_dirs = [
        os.path.join(raw2_dir, "google_images"),
        os.path.join(raw2_dir, "video_images"),
    ]

    # Add all state folders from State-wise_OLX
    olx_root = os.path.join(raw2_dir, "State-wise_OLX")
    for state in os.listdir(olx_root):
        state_path = os.path.join(olx_root, state)
        if os.path.isdir(state_path):
            search_dirs.append(state_path)

    for folder in search_dirs:
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            ext = Path(fname).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue

            img_path = os.path.join(folder, fname)
            xml_path = os.path.join(folder, Path(fname).stem + ".xml")

            if not os.path.exists(xml_path):
                continue

            annotations = parse_xml(xml_path)
            if not annotations:
                continue

            samples.append({
                "image_path": img_path,
                "annotations": annotations
            })

    return samples


# ── Split and save ────────────────────────────────────────────────────────────
def split_and_save(samples, output_dir, splits, seed):
    random.seed(seed)
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * splits["train"])
    n_val   = int(n * splits["val"])

    split_data = {
        "train": samples[:n_train],
        "val":   samples[n_train:n_train + n_val],
        "test":  samples[n_train + n_val:]
    }

    all_records = []

    for split_name, split_samples in split_data.items():
        img_dir = os.path.join(output_dir, split_name, "images")
        os.makedirs(img_dir, exist_ok=True)

        records = []
        for s in split_samples:
            src = s["image_path"]
            dst = os.path.join(img_dir, os.path.basename(src))

            # Handle filename collisions
            if os.path.exists(dst):
                base = Path(dst)
                dst = str(base.parent / (base.stem + "_dup" + base.suffix))

            shutil.copy2(src, dst)

            for ann in s["annotations"]:
                records.append({
                    "image_path": dst,
                    "plate_text": ann["plate_text"],
                    "bbox": {
                        "xmin": ann["xmin"], "ymin": ann["ymin"],
                        "xmax": ann["xmax"], "ymax": ann["ymax"]
                    },
                    "img_width":  ann["img_width"],
                    "img_height": ann["img_height"],
                    "split": split_name
                })

        # Save split JSON
        json_path = os.path.join(output_dir, f"{split_name}.json")
        with open(json_path, "w") as f:
            json.dump(records, f, indent=2)

        print(f"{split_name:5s}: {len(split_samples):4d} images | "
              f"{len(records):4d} plate annotations → {json_path}")

        all_records.extend(records)

    # Save combined JSON
    all_path = os.path.join(output_dir, "all.json")
    with open(all_path, "w") as f:
        json.dump(all_records, f, indent=2)

    return all_records


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Scanning dataset folders...")
    samples = collect_samples(RAW2_DIR)
    print(f"Found {len(samples)} images with valid plate annotations\n")

    if len(samples) == 0:
        print("ERROR: No samples found. Check RAW2_DIR path.")
        exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    records = split_and_save(samples, OUTPUT_DIR, SPLITS, SEED)

    # Print some stats
    plate_texts = [r["plate_text"] for r in records]
    unique_plates = set(plate_texts)
    states = set(p[:2] for p in plate_texts if len(p) >= 2)

    print(f"\nDataset stats:")
    print(f"  Total annotations : {len(records)}")
    print(f"  Unique plates     : {len(unique_plates)}")
    print(f"  States covered    : {sorted(states)}")
    print(f"\nSample entries:")
    for r in records[:3]:
        print(f"  {r['plate_text']} | bbox={r['bbox']} | {r['image_path']}")