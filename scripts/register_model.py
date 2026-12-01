from argparse import ArgumentParser
from pathlib import Path
import os
import tempfile

import mlflow
import mlflow.pyfunc


class YoloModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper around Ultralytics YOLO weights (best.pt)."""

    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        import pandas as pd
        rows = []
        for source in model_input["image_path"]:
            result = self.model.predict(source, verbose=False)[0]
            for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                rows.append({"image_path": source, "class": result.names[int(cls)], "confidence": conf})
        return pd.DataFrame(rows)


def parse_args():
    parser = ArgumentParser(description="Register best.pt of an MLflow run in the Model Registry")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-name", default="yolo11n-construction-ppe")
    parser.add_argument("--alias", default="production")
    return parser.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = mlflow.MlflowClient()
    run = client.get_run(args.run_id)

    # best.pt беремо з артефактів того самого Run, щоб зберегти зв'язок модель -> експеримент
    with tempfile.TemporaryDirectory() as tmp:
        weights = mlflow.artifacts.download_artifacts(run_id=args.run_id, artifact_path="model/best.pt", dst_path=tmp)
        with mlflow.start_run(run_id=args.run_id):
            info = mlflow.pyfunc.log_model(
                name="yolo_pyfunc",
                python_model=YoloModel(),
                artifacts={"weights": weights},
                pip_requirements=["ultralytics>=8.3,<9", "torch", "pandas"],
                registered_model_name=args.model_name,
            )

    version = info.registered_model_version
    client.set_registered_model_alias(args.model_name, args.alias, version)
    client.set_model_version_tag(args.model_name, version, "mAP50_95", f"{run.data.metrics['best_mAP50_95']:.4f}")
    client.set_model_version_tag(args.model_name, version, "git.commit", run.data.tags.get("git.commit", "unknown"))
    client.update_model_version(
        args.model_name, version,
        description=f"YOLO11n trained on Construction-PPE-small, run {run.info.run_name}",
    )

    mv = client.get_model_version_by_alias(args.model_name, args.alias)
    print(f"Registered model: {args.model_name}")
    print(f"Version: {mv.version}, alias: {args.alias}, source run: {mv.run_id}")
    print(f"Tags: {mv.tags}")


if __name__ == "__main__":
    main()
