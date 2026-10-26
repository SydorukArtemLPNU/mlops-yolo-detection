"""Create a small reproducible subset of the Construction-PPE dataset (YOLO format).

Usage:
    python scripts/create_construction_ppe_subset.py
    python scripts/create_construction_ppe_subset.py --train 50 --val 20 --test 20 --overwrite
"""
from argparse import ArgumentParser
from pathlib import Path
import random
import shutil

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_args():
    parser = ArgumentParser(description="Create construction-ppe-small subset")
    parser.add_argument("--source", default="datasets/construction-ppe",
                        help="Full Construction-PPE dataset directory")
    parser.add_argument("--target", default="datasets/construction-ppe-small",
                        help="Output directory for the subset")
    parser.add_argument("--train", type=int, default=100, help="Number of train images")
    parser.add_argument("--val", type=int, default=30, help="Number of val images")
    parser.add_argument("--test", type=int, default=30, help="Number of test images")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    parser.add_argument("--overwrite", action="store_true",
                        help="Remove the target directory if it already exists")
    return parser.parse_args()


def load_class_names(source: Path) -> dict:
    yaml_path = source / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {yaml_path}")
    with yaml_path.open(encoding="utf-8") as file:
        names = yaml.safe_load(file)["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(k): v for k, v in names.items()}


def labelled_images(source: Path, split: str) -> list[Path]:
    """Images of the split that have a matching non-empty label file."""
    images_dir = source / "images" / split
    labels_dir = source / "labels" / split
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    return [p for p in images
            if (labels_dir / f"{p.stem}.txt").exists()
            and (labels_dir / f"{p.stem}.txt").stat().st_size > 0]


def copy_split(source: Path, target: Path, split: str, count: int, rng: random.Random) -> int:
    candidates = labelled_images(source, split)
    if count > len(candidates):
        print(f"[{split}] requested {count}, only {len(candidates)} available -> using all")
        count = len(candidates)
    selected = sorted(rng.sample(candidates, count))

    (target / "images" / split).mkdir(parents=True, exist_ok=True)
    (target / "labels" / split).mkdir(parents=True, exist_ok=True)
    for image_path in selected:
        label_path = source / "labels" / split / f"{image_path.stem}.txt"
        shutil.copy2(image_path, target / "images" / split / image_path.name)
        shutil.copy2(label_path, target / "labels" / split / label_path.name)
    print(f"[{split}] copied {len(selected)} images and {len(selected)} labels")
    return len(selected)


def write_data_yaml(target: Path, class_names: dict) -> None:
    data = {
        "path": str(target),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    with (target / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def main():
    args = parse_args()
    source, target = Path(args.source), Path(args.target)

    if target.exists():
        if not args.overwrite:
            raise FileExistsError(f"{target} already exists, use --overwrite to recreate it")
        shutil.rmtree(target)

    class_names = load_class_names(source)
    rng = random.Random(args.seed)
    counts = {split: getattr(args, split) for split in SPLITS}

    print(f"Source: {source}")
    print(f"Target: {target}")
    print(f"Seed: {args.seed}")
    total = sum(copy_split(source, target, split, counts[split], rng) for split in SPLITS)
    write_data_yaml(target, class_names)
    print(f"Classes: {len(class_names)}")
    print(f"Done: {total} images, data.yaml -> {target / 'data.yaml'}")


if __name__ == "__main__":
    main()
