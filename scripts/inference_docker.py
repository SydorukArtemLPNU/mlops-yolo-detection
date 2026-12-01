from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json
import platform

from ultralytics import YOLO


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def parse_args():
    parser = ArgumentParser(
        description="YOLO Batch Inference in Docker"
    )
    parser.add_argument(
        "--model",
        default="/app/models/best.pt",
        help="Path to trained YOLO model"
    )
    parser.add_argument(
        "--source",
        default="/app/input",
        help="Input image or directory"
    )
    parser.add_argument(
        "--output",
        default="/app/output",
        help="Directory for inference results"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Target input image size"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu or GPU index"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    return parser.parse_args()


def list_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(
        p for p in source.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_inputs(model_path: Path, source: Path) -> list[Path]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not source.exists():
        raise FileNotFoundError(f"Input source not found: {source}")
    if source.is_file() and source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {source}")
    images = list_images(source)
    if not images:
        raise ValueError(f"No supported images found in: {source}")
    return images


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def main():
    args = parse_args()
    model_path = Path(args.model)
    source = Path(args.source)
    output = Path(args.output)

    images = validate_inputs(model_path, source)
    output.mkdir(parents=True, exist_ok=True)

    print("YOLO Batch Inference")
    print(f"Model: {model_path}")
    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print(f"Confidence: {args.conf}")
    print(f"Images found: {len(images)}")

    start = perf_counter()
    model = YOLO(str(model_path))
    model_loading_seconds = perf_counter() - start

    start = perf_counter()
    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        save=True,
        project=str(output.resolve()),
        name="predictions",
        exist_ok=True,
        verbose=False,
    )
    inference_seconds = perf_counter() - start

    images_processed = len(results)
    per_image = []
    class_counts: dict[str, int] = {}
    for result in results:
        boxes = result.boxes
        names = [result.names[int(c)] for c in boxes.cls.tolist()] if boxes is not None else []
        for name in names:
            class_counts[name] = class_counts.get(name, 0) + 1
        per_image.append({
            "image": Path(result.path).name,
            "detections": len(names),
            "max_confidence": round(max(boxes.conf.tolist()), 3) if names else None,
            "speed_ms": {k: round(v, 2) for k, v in result.speed.items()},
        })
    detections = sum(item["detections"] for item in per_image)
    throughput = images_processed / inference_seconds if inference_seconds > 0 else 0.0

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": str(model_path),
        "source": str(source),
        "output": str(output),
        "imgsz": args.imgsz,
        "device": args.device,
        "conf": args.conf,
        "python": platform.python_version(),
        "images_processed": images_processed,
        "detections": detections,
        "detections_by_class": dict(sorted(class_counts.items())),
        "model_loading_seconds": round(model_loading_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "throughput_images_per_second": round(throughput, 3),
        "average_preprocess_ms": mean([r.speed["preprocess"] for r in results]),
        "average_model_inference_ms": mean([r.speed["inference"] for r in results]),
        "average_postprocess_ms": mean([r.speed["postprocess"] for r in results]),
        "predictions_dir": str(output / "predictions"),
        "per_image": per_image,
    }
    summary_path = output / "inference_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print()
    print("Inference completed")
    print(f"Images processed: {images_processed}")
    print(f"Detections: {detections}")
    print(f"Model loading: {model_loading_seconds:.3f} s")
    print(f"Inference job: {inference_seconds:.3f} s")
    print(f"Throughput: {throughput:.3f} images/s")
    print(f"Average model inference: {summary['average_model_inference_ms']} ms/image")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
