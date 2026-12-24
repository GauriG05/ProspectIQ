import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.dataset import DEFAULT_GOLD_DATASET_PATH, load_gold_dataset
from evaluation.metrics import evaluate_predictions
from evaluation.report import REPORTS_DIR, save_evaluation_report


def load_latest_predictions(output_dir: Path) -> dict[str, dict[str, Any]]:
    """
    Load the most recent per-domain JSON prediction file from `output_dir`
    (ignoring batch_summary_*.json).
    """
    predictions: dict[str, dict[str, Any]] = {}
    if not output_dir.exists():
        return predictions

    for path in sorted(output_dir.glob("*.json")):
        if path.name.startswith("batch_summary"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        domain = payload.get("input_domain")
        if isinstance(domain, str) and domain:
            # Sorted lexicographically by filename (UTC timestamp suffix) -> latest wins.
            predictions[domain] = payload

    return predictions


def run_evaluation(
    output_dir: Path = Path("output"),
    gold_path: Path = DEFAULT_GOLD_DATASET_PATH,
    reports_dir: Path = REPORTS_DIR,
    model_name: str = "openai/gpt-oss-120b",
    prompt_version: str = "v2",
) -> tuple[dict[str, Any], str, str]:
    """Run offline reproducible evaluation against saved JSON outputs."""
    gold_dataset = load_gold_dataset(gold_path)
    predictions = load_latest_predictions(output_dir)
    evaluated_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = evaluate_predictions(
        gold_dataset=gold_dataset,
        predictions_by_domain=predictions,
        model_name=model_name,
        prompt_version=prompt_version,
        evaluated_date=evaluated_date,
    )
    json_path, md_path = save_evaluation_report(report, output_dir=reports_dir)
    return report, json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ProspectIQ outputs against gold ground truth.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_DATASET_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--prompt-version", default="v1-baseline")
    args = parser.parse_args()

    report, json_path, md_path = run_evaluation(
        output_dir=args.output_dir,
        gold_path=args.gold,
        reports_dir=args.reports_dir,
        model_name=args.model,
        prompt_version=args.prompt_version,
    )

    print("Evaluation summary:")
    print(json.dumps(report["evaluation_summary"], indent=2))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
