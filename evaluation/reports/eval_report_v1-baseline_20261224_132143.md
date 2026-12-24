# ProspectIQ Evaluation Report

- **Dataset version:** `1.0`
- **Model:** `openai/gpt-oss-120b`
- **Prompt version:** `v1-baseline`
- **Evaluated date (UTC):** `2026-12-24T13:21:43Z`
- **Companies evaluated:** `3` / `3`

## Summary Metrics

| Metric | Value |
| --- | :---: |
| `company_name_accuracy` | `1.0` |
| `industry_accuracy` | `1.0` |
| `target_audience_precision` | `0.7` |
| `target_audience_recall` | `0.7778` |
| `target_audience_f1` | `0.7369` |
| `email_precision` | `0.9091` |
| `email_recall` | `1.0` |
| `email_f1` | `0.9524` |
| `leadership_precision` | `0.875` |
| `leadership_recall` | `0.7778` |
| `leadership_f1` | `0.8235` |
| `evidence_verification_rate` | `null` |
| `unsupported_claim_rate` | `null` |
| `structured_output_validation_rate` | `1.0` |

> Note: No claim_evidence records present in evaluated outputs.

## Per-Company Breakdown

### postman.com
- Schema valid: `True`
- Company name exact match: `True`
- Industry match: `True`
- Overview rubric pass: `True` (sentences=2, missing_concepts=[])
- Target audience P/R/F1: `1.0` / `1.0` / `1.0` (tp=3, fp=0, fn=0)
- Leadership (strict exact-name) P/R/F1: `1.0` / `1.0` / `1.0` (tp=3, fp=0, fn=0)
- Contact email P/R/F1: `1.0` / `1.0` / `1.0` (tp=4, fp=0, fn=0)
- Notes: All three co-founders and four listed public business emails were verified on official Postman pages and individual LinkedIn profiles.

### supabase.com
- Schema valid: `True`
- Company name exact match: `True`
- Industry match: `True`
- Overview rubric pass: `True` (sentences=2, missing_concepts=[])
- Target audience P/R/F1: `0.5` / `0.6667` / `0.5714` (tp=2, fp=2, fn=1)
- Leadership (strict exact-name) P/R/F1: `1.0` / `0.75` / `0.8571` (tp=3, fp=0, fn=1)
- Contact email P/R/F1: `0.8333` / `1.0` / `0.9091` (tp=5, fp=1, fn=0)
- Notes: Paul Copplestone is intentionally retained in ground truth so recall honestly reflects conservative verbatim-excerpt rejections.

### vapi.ai
- Schema valid: `True`
- Company name exact match: `True`
- Industry match: `True`
- Overview rubric pass: `True` (sentences=2, missing_concepts=[])
- Target audience P/R/F1: `0.6667` / `0.6667` / `0.6667` (tp=2, fp=1, fn=1)
- Leadership (strict exact-name) P/R/F1: `0.5` / `0.5` / `0.5` (tp=1, fp=1, fn=1)
- Contact email P/R/F1: `1.0` / `1.0` / `1.0` (tp=1, fp=0, fn=0)
- Notes: Jordan Dearsley's LinkedIn snippet displays 'Jordan D' / 'Jordan D.'; strict exact-name matching intentionally records that discrepancy rather than inflating recall.

## Dataset Limitations

- Contains only 3 benchmark companies (Postman, Supabase, Vapi); percentages are coarse and not statistically generalizable.
- Leadership roles and public contact emails change over time; records reflect public pages observed on verified_date.
- Target audience matching uses normalized keyword overlap because free-text phrasing varies across valid answers.
- Overview quality uses a transparent structural rubric rather than a fabricated numeric accuracy score.
