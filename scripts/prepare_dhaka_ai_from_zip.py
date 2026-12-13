"""Prepare labelled Dhaka-AI images, YOLO labels, and stratified 80/10/10 splits from archive.zip."""

import argparse
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DHAKA_AI_CLASSES
from src.data.dhaka_ai import DhakaAIDatasetSplitter

XML_NAME_ALIASES = {
    "three wheelers (cng)": "three_wheelers",
    "auto rickshaw": "auto_rickshaw",
    "human hauler": "human_hauler",
    "army vehicle": "army_vehicle",
}


def map_class_name(raw_name: str, class_to_idx: dict) -> int:
    """Map raw Pascal VOC XML class name to Dhaka-AI class index."""
    norm = raw_name.strip().lower()
    canonical = XML_NAME_ALIASES.get(norm, norm.replace(" ", "_"))
    return class_to_idx.get(canonical, -1)


def convert_voc_to_yolo(xml_bytes: bytes, class_to_idx: dict) -> list[str]:
    """Convert Pascal VOC XML annotation bytes into YOLO label lines."""
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    if size is None:
        return []
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return []

    lines: list[str] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "")
        cls_id = map_class_name(name, class_to_idx)
        bnd = obj.find("bndbox")
        if cls_id < 0 or bnd is None:
            continue
        xmin = max(0.0, min(width, float(bnd.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(bnd.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(bnd.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(bnd.findtext("ymax", "0"))))
        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0 or bh <= 0:
            continue
        xc = ((xmin + xmax) / 2.0) / width
        yc = ((ymin + ymax) / 2.0) / height
        wn = bw / width
        hn = bh / height
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default=r"C:\Users\USER\Downloads\archive.zip")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "dhaka_ai"))
    args = parser.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    class_to_idx = {name: i for i, name in enumerate(DHAKA_AI_CLASSES)}
    image_exts = {".jpg", ".jpeg", ".png"}

    extracted_images = 0
    converted_labels = 0
    skipped_xml = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        train_entries = [n for n in zf.namelist() if n.startswith("train/") and not n.endswith("/")]
        xml_by_stem = {
            Path(n).stem: n for n in train_entries if Path(n).suffix.lower() == ".xml"
        }
        img_by_stem = {
            Path(n).stem: n for n in train_entries if Path(n).suffix.lower() in image_exts
        }

        for stem, img_entry in sorted(img_by_stem.items()):
            xml_entry = xml_by_stem.get(stem)
            if not xml_entry:
                continue
            try:
                yolo_lines = convert_voc_to_yolo(zf.read(xml_entry), class_to_idx)
            except Exception:
                skipped_xml += 1
                continue
            if not yolo_lines:
                skipped_xml += 1
                continue

            ext = Path(img_entry).suffix.lower()
            img_out = images_dir / f"{stem}{ext}"
            lbl_out = labels_dir / f"{stem}.txt"

            img_out.write_bytes(zf.read(img_entry))
            lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            extracted_images += 1
            converted_labels += 1

    print(f"Extracted labelled images: {extracted_images}")
    print(f"Converted YOLO labels: {converted_labels} (skipped/empty XML: {skipped_xml})")

    splitter = DhakaAIDatasetSplitter(seed=42)
    samples = splitter.scan_dataset(labels_dir=labels_dir, images_dir=images_dir)
    splits = splitter.split_iterative(samples, split_ratios=(0.8, 0.1, 0.1))

    stem_to_img_path = {
        p.stem: str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for p in images_dir.iterdir()
        if p.suffix.lower() in image_exts
    }

    for split_name, stems in splits.items():
        lines = [stem_to_img_path[s] for s in sorted(stems) if s in stem_to_img_path]
        (out_dir / f"{split_name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Split '{split_name}': {len(lines)} images")


if __name__ == "__main__":
    main()
