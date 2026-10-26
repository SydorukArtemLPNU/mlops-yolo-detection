from pathlib import Path

from ultralytics import YOLO

# Ultralytics 8.4 nests a relative project under runs/<task>/, so pass an absolute path
PROJECT_DIR = Path(__file__).resolve().parents[1] / "runs"

model = YOLO("yolo11n.pt")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    save=True,
    project=str(PROJECT_DIR),
    name="smoke_predict",
    exist_ok=True
)

print("Smoke test completed.")
print(f"Number of result objects: {len(results)}")
print(f"Detected objects: {len(results[0].boxes)}")
print(f"Results saved to: {results[0].save_dir}")
