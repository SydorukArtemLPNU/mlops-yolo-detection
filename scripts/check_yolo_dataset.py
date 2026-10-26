"""Validate a YOLO dataset: image <-> label pairing, class ids and normalized bbox values.

Usage:
    python scripts/check_yolo_dataset.py --data datasets/construction-ppe-small/data.yaml
Exit code 1 if any problem is found.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = ArgumentParser(description="Check YOLO dataset structure and annotations")
    parser.add_argument("--data", default="datasets/construction-ppe-small/data.yaml",
                        help="Path to dataset data.yaml")
    return parser.parse_args()


def check_label_file(path: Path, num_classes: int, class_counter: Counter) -> list[str]:
    problems = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"{path}:{line_no}: expected 5 values, got {len(parts)}")
            continue
        class_id, *coords = parts
        if not class_id.isdigit() or int(class_id) >= num_classes:
            problems.append(f"{path}:{line_no}: invalid class_id {class_id}")
            continue
        values = [float(v) for v in coords]
        if not all(0.0 <= v <= 1.0 for v in values):
            problems.append(f"{path}:{line_no}: bbox values outside [0, 1]: {coords}")
        if values[2] <= 0 or values[3] <= 0:
            problems.append(f"{path}:{line_no}: non-positive bbox size")
        class_counter[int(class_id)] += 1
    return problems


def main():
    args = parse_args()
    yaml_path = Path(args.data)
    with yaml_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    root = Path(data.get("path", yaml_path.parent))
    if not root.is_absolute() and not root.exists():
        root = yaml_path.parent

    problems, class_counter = [], Counter()
    print(f"Dataset: {root}  classes: {len(names)}")
    print(f"{'split':<6} {'images':>7} {'labels':>7} {'objects':>8}")
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        images_dir = root / data[split]
        labels_dir = root / data[split].replace("images", "labels", 1)
        images = {p.stem for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
        labels = {p.stem for p in labels_dir.glob("*.txt")}
        for stem in sorted(images - labels):
            problems.append(f"{split}: image without label: {stem}")
        for stem in sorted(labels - images):
            problems.append(f"{split}: label without image: {stem}")
        before = sum(class_counter.values())
        for stem in sorted(labels):
            problems += check_label_file(labels_dir / f"{stem}.txt", len(names), class_counter)
        print(f"{split:<6} {len(images):>7} {len(labels):>7} {sum(class_counter.values()) - before:>8}")

    print("\nObjects per class:")
    for class_id, name in names.items():
        print(f"  {class_id:>2} {name:<10} {class_counter[class_id]:>5}")

    if problems:
        print(f"\nFound {len(problems)} problem(s):")
        for problem in problems[:50]:
            print("  -", problem)
        sys.exit(1)
    print("\nOK: every image has a label, class ids and bbox values are valid")


if __name__ == "__main__":
    main()
