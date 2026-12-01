from argparse import ArgumentParser
from pathlib import Path
import os

import mlflow


def parse_args():
    parser = ArgumentParser(description="Attach analyze_metrics.py results to an existing MLflow run")
    parser.add_argument("--run-id", required=True, help="MLflow Run ID")
    parser.add_argument("--analysis-dir", required=True, help="Directory created by analyze_metrics.py")
    parser.add_argument("--artifact-path", default="analysis", help="Destination inside the run artifacts")
    return parser.parse_args()


def main():
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    if not analysis_dir.is_dir():
        raise FileNotFoundError(analysis_dir)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    with mlflow.start_run(run_id=args.run_id):
        mlflow.log_artifacts(str(analysis_dir), artifact_path=args.artifact_path)

    client = mlflow.MlflowClient()
    files = [a.path for a in client.list_artifacts(args.run_id, args.artifact_path)]
    print(f"Logged {len(files)} files to run {args.run_id}:")
    for path in files:
        print(" -", path)


if __name__ == "__main__":
    main()
