import json
from pathlib import Path
from typing import Any


REPORTS_DIR = Path("evaluation/reports")


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render an evaluation report dict as readable Markdown."""
    meta = report.get("metadata", {})
    summary = report.get("evaluation_summary", {})
    claims = report.get("claim_summary", {})

    def _fmt(val: Any) -> str:
        return "null" if val is None else str(val)

    lines = [
        "# ProspectIQ Evaluation Report",
        "",
        f"- **Dataset version:** `{meta.get('dataset_version', 'unknown')}`",
        f"- **Model:** `{meta.get('model_name', 'unknown')}`",
        f"- **Prompt version:** `{meta.get('prompt_version', 'unknown')}`",
        f"- **Evaluated date (UTC):** `{meta.get('evaluated_date', '')}`",
        f"- **Companies evaluated:** `{meta.get('companies_evaluated', 0)}` / `{meta.get('companies_in_dataset', 0)}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | :---: |",
    ]

    for key, value in summary.items():
        lines.append(f"| `{key}` | `{_fmt(value)}` |")

    if claims.get("note"):
        lines.extend(["", f"> Note: {claims['note']}"])

    lines.extend(["", "## Per-Company Breakdown", ""])
    for company in report.get("per_company", []):
        ov = company.get("overview_rubric", {})
        lead = company.get("leadership", {})
        em = company.get("contact_points", {})
        aud = company.get("target_audience", {})
        lines.extend(
            [
                f"### {company['domain']}",
                f"- Schema valid: `{company['structured_validation_passed']}`",
                f"- Company name exact match: `{company['company_name_match']}`",
                f"- Industry match: `{company['industry_match']}`",
                f"- Overview rubric pass: `{ov.get('rubric_pass')}` (sentences={ov.get('sentence_count')}, missing_concepts={ov.get('missing_concepts')})",
                f"- Target audience P/R/F1: `{_fmt(aud.get('precision'))}` / `{_fmt(aud.get('recall'))}` / `{_fmt(aud.get('f1'))}` (tp={aud.get('tp')}, fp={aud.get('fp')}, fn={aud.get('fn')})",
                f"- Leadership (strict exact-name) P/R/F1: `{_fmt(lead.get('precision'))}` / `{_fmt(lead.get('recall'))}` / `{_fmt(lead.get('f1'))}` (tp={lead.get('tp')}, fp={lead.get('fp')}, fn={lead.get('fn')})",
                f"- Contact email P/R/F1: `{_fmt(em.get('precision'))}` / `{_fmt(em.get('recall'))}` / `{_fmt(em.get('f1'))}` (tp={em.get('tp')}, fp={em.get('fp')}, fn={em.get('fn')})",
                f"- Notes: {company.get('notes', '')}",
                "",
            ]
        )

    limitations = report.get("dataset_limitations", [])
    if limitations:
        lines.extend(["## Dataset Limitations", ""])
        for item in limitations:
            lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def save_evaluation_report(
    report: dict[str, Any],
    output_dir: Path = REPORTS_DIR,
    prefix: str = "eval_report",
) -> tuple[str, str]:
    """Save JSON and Markdown evaluation reports separated from production outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_version = report.get("metadata", {}).get("prompt_version", "v2")
    ts = report.get("metadata", {}).get("evaluated_date", "").replace(":", "").replace("-", "").replace("T", "_")[:15]
    stem = f"{prefix}_{prompt_version}_{ts}" if ts else f"{prefix}_{prompt_version}"

    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    json_path.write_text(json.dumps(report, indent=4, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")

    return str(json_path), str(md_path)
