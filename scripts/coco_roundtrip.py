"""COCO JSON <-> YOLO demo: export a YOLO split to COCO JSON, convert it back with
ultralytics convert_coco() and compare the result with the original labels.

Usage:
    python scripts/coco_roundtrip.py --data datasets/construction-ppe-small/data.yaml --split val
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import shutil

import cv2
import yaml
from ultralytics.data.converter import convert_coco

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args():
    parser = ArgumentParser(description="YOLO -> COCO JSON -> YOLO round trip")
    parser.add_argument("--data", default="datasets/construction-ppe-small/data.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--work-dir", default="data/processed/coco_demo")
    return parser.parse_args()


def yolo_to_coco(root: Path, split: str, names: dict) -> dict:
    """Build a COCO detection dict: bbox = [x_min, y_min, width, height] in pixels."""
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": n} for i, n in names.items()]}
    images = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    ann_id = 1
    for image_id, image_path in enumerate(images, start=1):
        h, w = cv2.imread(str(image_path)).shape[:2]
        coco["images"].append({"id": image_id, "file_name": image_path.name, "width": w, "height": h})
        for line in (root / "labels" / split / f"{image_path.stem}.txt").read_text().splitlines():
            cls, xc, yc, bw, bh = line.split()
            bw_px, bh_px = float(bw) * w, float(bh) * h
            x_min, y_min = float(xc) * w - bw_px / 2, float(yc) * h - bh_px / 2
            coco["annotations"].append({
                "id": ann_id, "image_id": image_id, "category_id": int(cls) + 1,  # COCO ids start at 1
                "bbox": [round(x_min, 2), round(y_min, 2), round(bw_px, 2), round(bh_px, 2)],
                "area": round(bw_px * bh_px, 2), "iscrowd": 0,
            })
            ann_id += 1
    return coco


def read_labels(path: Path) -> list[list[float]]:
    return [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    with data_yaml.open(encoding="utf-8") as file:
        names = {int(k): v for k, v in yaml.safe_load(file)["names"].items()}
    root = data_yaml.parent
    work = Path(args.work_dir)
    shutil.rmtree(work, ignore_errors=True)
    (work / "annotations").mkdir(parents=True)

    coco = yolo_to_coco(root, args.split, names)
    json_path = work / "annotations" / f"instances_{args.split}.json"
    json_path.write_text(json.dumps(coco, indent=1), encoding="utf-8")
    print(f"COCO JSON: {json_path}  images={len(coco['images'])}  annotations={len(coco['annotations'])}")
    print("example annotation:", json.dumps(coco["annotations"][0]))

    save_dir = work / "yolo"
    # cls91to80=False: our category ids are 1..11, not the 91 original COCO ids
    convert_coco(labels_dir=str(work / "annotations"), save_dir=str(save_dir),
                 use_segments=False, use_keypoints=False, cls91to80=False)

    converted_dir = save_dir / "labels" / args.split
    max_diff, files, objects = 0.0, 0, 0
    for original in sorted((root / "labels" / args.split).glob("*.txt")):
        a = sorted(read_labels(original))
        b = sorted(read_labels(converted_dir / original.name))
        assert len(a) == len(b), f"{original.name}: {len(a)} vs {len(b)} objects"
        for ra, rb in zip(a, b):
            assert int(ra[0]) == int(rb[0]), f"{original.name}: class {ra[0]} vs {rb[0]}"
            max_diff = max(max_diff, *(abs(x - y) for x, y in zip(ra[1:], rb[1:])))
        files += 1
        objects += len(a)
    print(f"Round trip OK: {files} label files, {objects} objects, "
          f"same class ids, max coordinate difference {max_diff:.2e}")
    print("example converted line:", (converted_dir / sorted(converted_dir.glob('*.txt'))[0].name).read_text().splitlines()[0])


if __name__ == "__main__":
    main()
