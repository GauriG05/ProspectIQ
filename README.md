# ProspectIQ

**Autonomous AI-Powered Company Intelligence & Lead Enrichment Agent**  
*Discover. Navigate. Extract. Verify. Enrich.*

ProspectIQ accepts one or more company domains, autonomously crawls and discovers relevant public pages with Playwright, extracts clean content with BeautifulSoup, synthesizes structured company intelligence with Groq (`openai/gpt-oss-120b`), enriches leadership and public contact data via Tavily with strict evidence-tier verification, tracks actual LLM token usage, and exports structured JSON and CSV reports.

---

## 🎥 Project Demonstration

Watch the complete ProspectIQ walkthrough:

[▶️ Watch ProspectIQ Demo on Loom](https://www.loom.com/share/72b53bd6c4ce427ea2e9788a48fea4da)

A short demonstration covering the project architecture, autonomous crawling, LLM-based extraction, evidence verification, actual generated outputs, and testing.

---

## Problem Statement

Manual B2B account research requires visiting multiple pages per company, identifying decision-makers across fragmented sources, locating valid public business contact emails, and cross-checking claims against primary evidence. Naive LLM scrapers often hallucinate executive titles, expand abbreviated names without proof, mix unverified directory entries with official sources, or crash when a single page fails.

ProspectIQ solves this with a resilient, evidence-grounded enrichment pipeline that separates verified primary evidence from supporting third-party leads and records exact source URLs, verbatim excerpts, crawl outcomes, and token usage.

---

## Features

- **Playwright Browser Automation** with JavaScript-rendering fallback, realistic user-agent headers, anti-bot challenge detection, strict HTTP status classification, and reliable resource cleanup.
- **Autonomous URL Discovery** combining homepage internal links, `robots.txt` awareness, `sitemap.xml` parsing, canonical URL normalization, same-domain restriction, keyword relevance scoring, and page limits.
- **Content Cleaning & Public Email Extraction** via BeautifulSoup (`lxml`), stripping boilerplate (`nav`, `footer`, `header`, `script`, `style`, `svg`, hidden elements) while capturing `mailto:` and footer public emails before stripping and filtering phone-concatenated or placeholder addresses.
- **Structured LLM Extraction & Validation** using Groq (`openai/gpt-oss-120b`) and strict Pydantic v2 models (`extra="forbid"`), validating every website-extracted leader and email against the crawled text.
- **Tavily Web Enrichment with Evidence-Tier Verification** separating `HIGH` (official site / individual LinkedIn `/in/` profile) verified leaders from `MEDIUM` (third-party directory / reputable platform) unverified candidates and rejecting `LOW` / unsupported claims.
- **Resilient Multi-Domain Batch Processing** where a failure on one page or one company does not stop the remaining pages or domains.
- **Actual LLM Token Usage & Configurable Cost Tracking** recorded per call and aggregated per company (`estimated_cost_usd` remains `null` unless pricing env vars are explicitly configured).
- **Completeness-Based Confidence Scoring** with a transparent per-field `score_breakdown` explicitly labeled `field_completeness_not_factual_accuracy`.
- **JSON & CSV Exporters** including per-domain reports and consolidated batch CSV summaries.
- **Centralized Logging** to both stdout and `logs/prospectiq.log`.

---

## Architecture Overview

```mermaid
flowchart TD
    A["Input Domain(s)"] --> B["Normalize & Validate Domain"]
    B --> C["Playwright Crawl Homepage"]
    C --> D["robots.txt + sitemap.xml + Internal Link Discovery"]
    D --> E["URL Scoring, Canonicalization & Filtering (max 10)"]
    E --> F["Multi-Page Extraction & Content Cleaning (BeautifulSoup)"]
    F --> G["Groq LLM Structured Extraction (openai/gpt-oss-120b)"]
    G --> H["Pydantic Validation & Grounding Checks"]
    H --> I["Tavily Web Search (Leadership, Profiles, Contact)"]
    I --> J["Evidence-Tier Verification (HIGH / MEDIUM / LOW)"]
    J --> K["Merge Verified Data & Official-Domain Contacts"]
    K --> L["Completeness Confidence Score & Breakdown"]
    L --> M["Usage Aggregation (Actual Tokens + Optional Cost)"]
    M --> N["JSON Exporter"]
    M --> O["CSV Exporter & Batch Summary CSV"]
```

---

## System Workflow

Inside `src/agent/orchestrator.py` (`enrich_company()`):

1. Normalize and validate the input domain.
2. Crawl the homepage with Playwright.
3. Fetch `robots.txt` rules and bounded `sitemap.xml` URLs (graceful fallback if unavailable).
4. Rank, normalize, deduplicate, and filter same-domain candidate URLs (up to 10 pages).
5. Extract cleaned content and public `mailto:`/footer emails from selected pages.
6. Combine extracted text (bounded to `18,000` characters to stay safely within Groq's 8k TPM on-demand limit) with `mailto:` emails placed first so they are never truncated, and send to Groq for structured JSON extraction.
7. Validate structured company intelligence with Pydantic and verify website-extracted leaders and emails against the source text.
8. Search public leadership, LinkedIn profiles, and official contact pages via Tavily.
9. Run evidence-tier classification (`HIGH` -> `leadership`, `MEDIUM` -> `unverified_leadership_candidates`, `LOW` -> rejected).
10. Merge verified leaders and valid official-domain public contact emails without duplicating or overwriting stronger evidence.
11. Calculate the final completeness-based confidence score (excluding unverified candidates).
12. Aggregate actual token usage across all LLM calls for the company.
13. Export formatted JSON to `output/`.
14. Export aligned CSV to `output/` (plus consolidated CSV in batch mode).
15. Log the full execution to console and `logs/prospectiq.log`.

If Tavily fails or is unconfigured, the error is recorded under `web_enrichment.errors` and the pipeline still completes using the base website extraction.

---

## Technology Stack

- **Language:** Python 3.12+
- **Browser Automation:** Playwright (Chromium)
- **HTML Parsing:** BeautifulSoup4, lxml
- **HTTP Client:** httpx (for `robots.txt` and `sitemap.xml`)
- **Validation:** Pydantic v2
- **LLM:** Groq API via OpenAI-compatible SDK (`openai/gpt-oss-120b`)
- **Web Search:** Tavily (`tavily-python`)
- **Retries & Backoff:** Tenacity
- **Configuration:** python-dotenv
- **Testing:** pytest

---

## Project Directory Structure

```text
ProspectIQ/
├── src/
│   ├── agent/
│   │   └── orchestrator.py         # End-to-end enrich_company() pipeline
│   ├── crawler/
│   │   ├── browser.py              # Resilient Playwright crawler & error hierarchy
│   │   └── url_discovery.py        # robots.txt, sitemap.xml, canonicalization & scoring
│   ├── extraction/
│   │   └── content_extractor.py    # HTML cleanup, mailto/footer emails, multi-page extraction
│   ├── intelligence/
│   │   ├── llm_extractor.py        # Groq structured extraction & grounding validation
│   │   └── web_enrichment.py       # Tavily enrichment, evidence tiers & deduplication
│   ├── models/
│   │   └── company.py              # Pydantic models (Leader, CompanyIntelligence)
│   ├── output/
│   │   ├── json_exporter.py        # Per-domain JSON exporter
│   │   └── csv_exporter.py         # Per-domain & consolidated batch CSV exporter
│   ├── quality/
│   │   └── confidence.py           # Completeness-based confidence scoring & breakdown
│   ├── search/
│   │   └── tavily_search.py        # Lazy Tavily client & categorized web search
│   └── utils/
│       ├── logger.py               # Centralized file + console logging
│       └── usage.py                # Token usage tracker & configurable cost calculation
├── tests/
│   ├── test_browser.py
│   ├── test_content_extractor.py
│   ├── test_integration.py         # Live @pytest.mark.integration tests
│   ├── test_llm_extractor.py
│   ├── test_models_confidence_exporters.py
│   ├── test_orchestrator.py
│   ├── test_url_discovery.py
│   └── test_web_enrichment.py
├── output/                         # Verified release sample outputs (older runs ignored via .gitignore)
├── test_agent.py                   # Single-domain CLI runner (postman.com)
├── test_batch.py                   # Three-domain batch runner + consolidated CSV/JSON
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/GauriG05/ProspectIQ.git
   cd ProspectIQ
   ```
2. **Create and activate a virtual environment (Python 3.12+):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `source venv/bin/activate`)*
3. **Install runtime and development dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Install Playwright Chromium browser:**
   ```powershell
   playwright install chromium
   ```
5. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Then edit `.env` with your real `GROQ_API_KEY` and `TAVILY_API_KEY`.

---

## Environment Variables

Copy `.env.example` to `.env` (never commit `.env`):

```env
# Required API keys
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

# Optional: configurable LLM token pricing (USD per 1,000,000 tokens)
# Leave unset to emit null for estimated_cost_usd
# Legacy fallback names GROQ_INPUT_COST_PER_1M_TOKENS / GROQ_OUTPUT_COST_PER_1M_TOKENS
# are also supported when the LLM_* variables are unset.
# LLM_INPUT_COST_PER_1M_TOKENS=
# LLM_OUTPUT_COST_PER_1M_TOKENS=
```

| Variable | Required | Purpose |
| --- | :---: | --- |
| `GROQ_API_KEY` | Yes | Groq API key for structured extraction and leadership verification |
| `TAVILY_API_KEY` | Yes | Tavily Search API key for public web enrichment |
| `LLM_INPUT_COST_PER_1M_TOKENS` | No | Optional input token price (USD / 1M tokens) for estimated cost |
| `LLM_OUTPUT_COST_PER_1M_TOKENS` | No | Optional output token price (USD / 1M tokens) for estimated cost |

---

## Running the Application

### Single domain
```bash
python test_agent.py
```

Or call `enrich_company()` directly from Python:
```python
import asyncio
from src.agent.orchestrator import enrich_company

result = asyncio.run(enrich_company("postman.com"))
```

### Multiple domains (batch mode)
```bash
python test_batch.py
```

Processes:
- `postman.com`
- `supabase.com`
- `vapi.ai`

Outputs written to `output/`:
- One JSON file per domain (`<domain>_<utc_timestamp>.json`)
- One CSV file per domain (`<domain>_<utc_timestamp>.csv`)
- Consolidated batch CSV (`batch_summary_<utc_timestamp>.csv`)
- Consolidated batch JSON summary (`batch_summary_<utc_timestamp>.json`)

---

## Sample JSON Output

Actual output excerpt from `vapi.ai` (`output/vapi_ai_20261223_151223.json`):

```json
{
    "input_domain": "vapi.ai",
    "company_intelligence": {
        "company_name": "Vapi",
        "company_overview": "Vapi provides a platform that enables developers and businesses to build, deploy, and continuously improve voice AI agents. The service offers enterprise-grade scalability, real-time monitoring, and configurable integrations to enhance customer interactions.",
        "industry": "Voice AI",
        "target_audience": [
            "Enterprises and large organizations that need scalable voice AI for customer support and contact centers",
            "Developers and engineering teams building custom voice agents",
            "Product, CX, and operations teams seeking configurable voice interfaces"
        ],
        "leadership": [
            {
                "name": "Jordan D",
                "role": "Founder, CEO",
                "linkedin_url": "https://www.linkedin.com/in/jordandearsley",
                "source_url": "https://www.linkedin.com/in/jordandearsley",
                "evidence": "Jordan D\nHeadline: Co-Founder @ Superpowered (YC W21)\nCurrent role: Founder, CEO",
                "evidence_tier": "HIGH",
                "verification_status": "verified"
            },
            {
                "name": "Nikhil Gupta",
                "role": "Founder, CTO",
                "linkedin_url": "https://www.linkedin.com/in/nikhilro",
                "source_url": "https://www.linkedin.com/in/nikhilro",
                "evidence": "Nikhil Gupta\nHeadline: Co-Founder @ Superpowered (YC W21)\nCurrent role: Founder, CTO",
                "evidence_tier": "HIGH",
                "verification_status": "verified"
            }
        ],
        "unverified_leadership_candidates": [],
        "contact_points": [
            "support@vapi.ai"
        ],
        "data_confidence_score": 1.0,
        "score_breakdown": {
            "company_name": { "present": true, "weight": 0.15, "score": 1.0 },
            "company_overview": { "present": true, "weight": 0.2, "score": 1.0 },
            "target_audience": { "present": true, "weight": 0.2, "score": 1.0 },
            "leadership": { "present": true, "weight": 0.2, "score": 1.0, "verified_count": 2 },
            "contact_points": { "present": true, "weight": 0.15, "score": 1.0 },
            "evidence_quality": {
                "present": true,
                "weight": 0.1,
                "score": 1.0,
                "has_verified_leader_evidence": true,
                "evidence_sources_count": 15
            }
        },
        "scoring_basis": "field_completeness_not_factual_accuracy"
    },
    "web_enrichment": {
        "search_performed": true,
        "leadership_candidates_accepted": 2,
        "leadership_candidates_unverified": 0,
        "leadership_candidates_rejected": 1,
        "contacts_added": 1,
        "contact_sources": [
            {
                "email": "support@vapi.ai",
                "source_url": "https://docs.vapi.ai/support"
            }
        ],
        "evidence_sources_count": 15,
        "errors": []
    },
    "usage": {
        "prompt_tokens": 7211,
        "completion_tokens": 1946,
        "total_tokens": 9157,
        "estimated_cost_usd": null,
        "calls": [
            {
                "stage": "company_extraction",
                "prompt_tokens": 3136,
                "completion_tokens": 825,
                "total_tokens": 3961,
                "model": "openai/gpt-oss-120b"
            },
            {
                "stage": "leadership_verification",
                "prompt_tokens": 4075,
                "completion_tokens": 1121,
                "total_tokens": 5196,
                "model": "openai/gpt-oss-120b"
            }
        ]
    },
    "crawl_summary": {
        "pages_attempted": 6,
        "pages_successful": 6,
        "pages_failed": 0,
        "failed_page_details": []
    }
}
```

---

## Sample CSV Output

Columns exported by `src/output/csv_exporter.py` (nested arrays/objects are JSON-encoded cleanly for spreadsheet/downstream parsing):

```csv
input_domain,company_name,company_overview,industry,target_audience,leadership,leadership_details,unverified_leadership_candidates,contact_points,data_confidence_score,scoring_basis,score_breakdown,search_performed,leadership_candidates_accepted,evidence_sources_count,prompt_tokens,completion_tokens,total_tokens,estimated_cost_usd,pages_attempted,pages_successful,pages_failed
vapi.ai,Vapi,"Vapi provides a platform that enables developers and businesses to build, deploy, and continuously improve voice AI agents...",Voice AI,"Enterprises...; Developers...; Product, CX, and operations teams...","Jordan D (Founder, CEO) [HIGH]; Nikhil Gupta (Founder, CTO) [HIGH]","[{...}]","[]",support@vapi.ai,1.0,field_completeness_not_factual_accuracy,"{...}",True,2,15,7211,1946,9157,,6,6,0
```

---

## Error Handling

`src/crawler/browser.py` classifies failures into two explicit subclasses of `CrawlerError` (carrying `url`, `status_code`, `reason`, and `retryable`):

- **`TransientCrawlError` (retried up to 3 attempts with exponential backoff `1s–8s`):**
  - Navigation timeouts (`PlaywrightTimeoutError`)
  - HTTP `429`, `500`, `502`, `503`, `504`
  - Transient connection resets (`ERR_CONNECTION_RESET`, `ERR_TIMED_OUT`, etc.)
- **`PermanentCrawlError` (fail fast, never retried):**
  - Invalid URLs (`ValueError`)
  - HTTP `400`, `401`, `403`, `404`, `405`, `410`, `451`
  - DNS failures (`ERR_NAME_NOT_RESOLVED`)
  - SSL/certificate failures
  - Browser launch failures
  - Anti-bot challenge pages (detected even on HTTP 200)

In addition:
- `extract_multiple_pages()` captures per-page `status_code` and `reason` so one failed subpage does not abort the company.
- `enrich_company()` isolates Tavily errors so base website extraction still succeeds.
- `enrich_multiple_companies()` isolates per-domain failures so one broken domain does not stop the rest of the batch.
- Browser, context, and page resources are closed inside `finally` blocks within `async with async_playwright()`.

---

## Evidence Verification

Every leadership candidate is validated against its matching search result before assignment:

| Tier | Criteria | Destination | `verification_status` |
| --- | --- | --- | --- |
| **HIGH** | Official company website or individual LinkedIn profile (`/in/` or `/pub/`) with verbatim evidence excerpt containing exact name and matching executive role | `company_intelligence.leadership` | `verified` |
| **MEDIUM** | Reputable third-party directories / intelligence platforms (e.g. The Org, Crunchbase, Y Combinator, Dealroom) or identifiable external sources explicitly naming the candidate, role, and company | `company_intelligence.unverified_leadership_candidates` | `unverified` |
| **LOW** | Missing/mismatched excerpt, unsupported or inflated role, non-executive role (`Director`, `Coordinator`, `VP`), invalid/company LinkedIn URL, ambiguous name, or missing company context | Rejected (logged) | `rejected` |

Additional safeguards:
- Exact name preservation: abbreviations like `Jordan D.` / `Jordan D` are never expanded into `Jordan Dearsley` without explicit source support.
- Safe deduplication: merges only on exact normalized name or identical individual LinkedIn profile URL; higher evidence tier always wins.
- Word-boundary regex role checks prevent substring false positives (e.g. `"cto"` inside `"director"` or `"coo"` inside `"coordinator"`).

---

## Confidence Score

`data_confidence_score` (range `0.0–1.0`) is a **field completeness score, not a measure of factual accuracy** (`scoring_basis: "field_completeness_not_factual_accuracy"`).

| Field | Weight | Scoring Rule |
| --- | --- | --- |
| `company_name` | `0.15` | `1.0` if non-empty |
| `company_overview` | `0.20` | `1.0` if >= 20 chars, `0.5` if shorter non-empty, `0.0` if empty |
| `target_audience` | `0.20` | `1.0` if non-empty list |
| `leadership` | `0.20` | `1.0` if >= 1 verified (`HIGH`) leader; unverified (`MEDIUM`) candidates never increase the score |
| `contact_points` | `0.15` | `1.0` if >= 1 valid public business email |
| `evidence_quality` | `0.10` | `1.0` if verified leadership has `source_url` and `evidence`; `0.5` if external search evidence exists without verified leaders; `0.0` otherwise |

---

## Token Usage & Cost Tracking

`src/utils/usage.py` records **actual** token usage returned by the LLM provider (`extract_api_usage()`), never fabricating counts from character length when usage metadata is missing (`usage_available: false`).

### Per-call & Per-company Tracking
Each LLM call records `stage`, `provider`, `model`, `domain`, `timestamp_utc`, `input_tokens`, `output_tokens`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `usage_available`, and `estimated_cost_usd`.

Each company `usage` summary exposes both legacy and explicit accounting keys:
- `prompt_tokens`, `completion_tokens` (backward-compatible aliases)
- `total_input_tokens`, `total_output_tokens`, `total_tokens`
- `llm_calls`, `provider`, `domain`
- `usage_available`, `pricing_configured`, `cost_is_estimate`
- `estimated_cost_usd` (`null` if pricing is unset/invalid or usage metadata is unavailable)
- `calls` (per-call breakdown)

### Batch-level Summary
`aggregate_batch_usage()` (called by `test_batch.py`) computes `usage_summary` across processed companies:
- `companies_processed`, `total_llm_calls`
- `total_input_tokens`, `total_output_tokens`, `total_tokens`
- `usage_available`, `cost_is_estimate`
- `estimated_cost_usd` (sum across companies, or `null` if pricing is incomplete for any company with calls)

### Configurable Cost Formula
Prices are read from environment variables (never hardcoded):
```text
input_cost  = (input_tokens  / 1,000,000) * LLM_INPUT_COST_PER_1M_TOKENS
output_cost = (output_tokens / 1,000,000) * LLM_OUTPUT_COST_PER_1M_TOKENS
estimated_cost_usd = input_cost + output_cost
```
Legacy fallback names (`GROQ_INPUT_COST_PER_1M_TOKENS`, `GROQ_OUTPUT_COST_PER_1M_TOKENS`) are also checked if `LLM_*` variables are unset. Invalid values (non-numeric, negative, `NaN`, `inf`) safely yield `null`. Zero rates (`0.0`) cleanly yield `0.0`.

CSV exports include: `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd`, `llm_calls`, `total_input_tokens`, `total_output_tokens`, `usage_available`, and `cost_is_estimate`.

---

## Testing & Code Quality

### Offline unit tests (deterministic, no API keys required)
```powershell
python -m pytest -v
```
Live integration tests (`tests/test_integration.py`) are deselected by default via `pytest.ini` (`addopts = -v -m "not integration"`).

### Live integration tests (requires network & API keys)
```powershell
python -m pytest -m integration
```

### Linting & compilation checks
```powershell
ruff check src evaluation tests
python -m compileall -q src evaluation tests
```

---

## Known Limitations

- **Conservative verbatim verification:** Because quoted excerpts must match the search snippet verbatim after whitespace normalization, occasionally a valid executive (for example `Paul Copplestone` on `supabase.com`) is rejected if the LLM paraphrases or omits a word in the excerpt. This trades recall for low hallucination risk.
- **Groq on-demand TPM cap:** The `openai/gpt-oss-120b` on-demand tier enforces an 8,000 tokens-per-minute limit. Website content is capped at `18,000` characters per company to avoid HTTP `413` overflows; very large sites may omit lower-priority pages past that cap.
- **Anti-bot protection:** Sites protected by Cloudflare/CAPTCHA/WAF challenges are detected and reported as `PermanentCrawlError(reason="bot_protection_detected")` rather than bypassed.
- **Directory freshness:** `MEDIUM`-tier candidates from third-party directories may include outdated titles; they are intentionally isolated in `unverified_leadership_candidates`.
- **Single-page email parsing:** Contact emails displayed only as images, obfuscated JavaScript, or inside contact forms cannot be extracted.

---

# ProspectIQ v2

The `feature/prospectiq-v2` upgrade extends the stable v1 pipeline with **claim-level evidence verification**, **goal-directed adaptive crawling**, a **reproducible evaluation framework**, **Docker**, and **GitHub Actions CI** — without breaking existing JSON/CSV consumers.

## V2 Architecture & Adaptive Crawling Workflow

```mermaid
flowchart TD
    H["Homepage Crawl (depth=0)"] --> G["Detect Information Gaps (overview, product, leadership, contact)"]
    G --> C{"Gaps remaining & within budget?"}
    C -- No --> S["Stop & Record stop_reason in agent_trace"]
    C -- Yes --> R["Score Unvisited Same-Domain URLs for Active Gaps"]
    R --> P["Crawl Top Candidate (respects robots.txt, max_depth, max_pages, time_budget)"]
    P --> E["Extract Clean Content, Emails & New Internal Links"]
    E --> D["Log CrawlDecision (URL, reason, gap, status, result)"]
    D --> G
    S --> L["Groq Extraction + Tavily Enrichment"]
    L --> V["Claim-Level Evidence Verification (claim_verifier.py)"]
    V --> O["Export JSON & CSV (v1 + v2 additive fields)"]
```

## 1. Claim-Level Evidence Verification

Modules: `src/models/claims.py` and `src/quality/claim_verifier.py`.

Every key extracted field (`company_name`, `company_overview`, `industry`, `target_audience`, `leadership`, `unverified_leadership_candidates`, `contact_points`) is converted into structured, deduplicated `ClaimEvidence` records:

```json
{
    "field": "industry",
    "value": "Voice AI",
    "source_url": "https://vapi.ai/",
    "source_title": "Vapi",
    "evidence_excerpt": "Verbatim text from source",
    "evidence_tier": "HIGH",
    "verification_status": "verified",
    "source_type": "official_website",
    "reason": "Verbatim excerpt verified against official website."
}
```

Safeguards:
- Missing or invalid `source_url`, missing/mismatched `evidence_excerpt`, or unsupported values are marked `LOW` / `rejected`.
- Reputable third-party and identifiable external sources stay `MEDIUM` / `unverified`.
- Official company sites and individual LinkedIn profiles (`/in/`, `/pub/`) with verified verbatim excerpts receive `HIGH` / `verified`.
- Existing leadership evidence metadata is preserved without fabricating quotations.
- Deduplication keys on `(field, normalized_value, normalized_source_url)` and keeps the highest evidence tier.

## 2. Adaptive Autonomous Crawling

Module: `src/crawler/adaptive_crawler.py` (integrated into `src/agent/orchestrator.py` with `use_adaptive_crawl=True` by default).

- Starts from the crawled homepage (`depth=0`) and detects missing/thin signals (`overview`, `product`, `leadership`, `contact`) using deterministic heuristics (no extra LLM calls inside the crawl loop).
- Boosts candidate URLs matching active gaps (e.g. `/team` & `/leadership` when leadership is missing; `/contact`, `/sales`, `/support` when contacts are missing; `/product` & `/solutions` when product details are thin).
- Enforces same-domain restrictions, `robots.txt` rules, deduplication, `max_pages` (default `10`), `max_depth` (default `2`), and `time_budget_seconds` (default `90.0`).
- Records every navigation choice and the final `stop_reason` (`required_information_complete`, `max_pages_reached`, `time_budget_exhausted`, or `no_more_relevant_urls`) in `agent_trace`.
- Failed or blocked subpages are logged in `agent_trace.decisions` and `crawl_summary.failed_page_details` without aborting the run.

## 3. Evaluation & Benchmarking Framework

Package: `evaluation/` (`dataset.py`, `metrics.py`, `report.py`, `runner.py`, `gold_dataset.json`).

Run offline reproducible evaluation against saved outputs:

```bash
python -m evaluation.runner --prompt-version v1-baseline
```

Reports are written to `evaluation/reports/` (separated from production `output/`).

### Measured Baseline Results (`eval_report_v1-baseline_20261224_132143.md`)

Evaluated on the 3-company gold dataset (`postman.com`, `supabase.com`, `vapi.ai`, model `openai/gpt-oss-120b`, date `2026-12-24`):

| Metric | Measured Value |
| --- | :---: |
| `company_name_accuracy` | `1.0` |
| `industry_accuracy` | `1.0` |
| `target_audience_precision` / `recall` / `f1` | `0.7` / `0.7778` / `0.7369` |
| `email_precision` / `recall` / `f1` | `0.9091` / `1.0` / `0.9524` |
| `leadership_precision` / `recall` / `f1` | `0.875` / `0.7778` / `0.8235` |
| `evidence_verification_rate` | `null` (v1 baseline outputs predate `claim_evidence`) |
| `unsupported_claim_rate` | `null` (v1 baseline outputs predate `claim_evidence`) |
| `structured_output_validation_rate` | `1.0` |

Why leadership recall is `0.7778` (honest conservatism, not gamed):
- On `supabase.com`, `Paul Copplestone` is retained in ground truth even though the strict verbatim-excerpt verifier rejected him when the LLM quote did not match exactly.
- On `vapi.ai`, LinkedIn displays `Jordan D` while ground truth lists `Jordan Dearsley`; strict exact-name matching intentionally records the discrepancy rather than expanding the abbreviation.

### Evaluation Limitations
- Only 3 manually curated companies; metrics are coarse and not statistically generalizable.
- Company overviews are evaluated via a transparent structural rubric (`non_empty`, `exactly_two_sentences`, `covers_all_key_concepts`) rather than a synthetic numeric accuracy score.
- Target audience matching uses normalized substring overlap because valid free-text phrasings vary.
- Leadership and public contact emails change over time (verified date: `2026-12-23`).

## 4. Docker

Files: `Dockerfile` (`python:3.12-slim` + Playwright Chromium) and `.dockerignore` (excludes `.env`, `venv`, `.git`, `logs`, `output`, caches).

Build and run with runtime environment variables (never bake `.env` into the image):

```bash
docker build -t prospectiq:v2 .
docker run --rm --env-file .env -v "${PWD}/output:/app/output" prospectiq:v2
```

*Note: Docker was not installed in the local development environment used to prepare v2, so `Dockerfile` and `.dockerignore` were validated statically rather than via a live container build.*

## 5. GitHub Actions CI

Workflow: `.github/workflows/ci.yml`.

- Triggers on `push` (`main`, `feature/**`) and `pull_request` (`main`).
- Sets up Python `3.12`, installs `requirements.txt` and `ruff`, and installs Playwright Chromium dependencies.
- Runs `python -m compileall -q src evaluation tests`, `ruff check src evaluation tests`, and `pytest -v`.
- Does **not** require live `GROQ_API_KEY` or `TAVILY_API_KEY` secrets.

## 6. V2 Output Schema Extensions

All existing v1 keys remain unchanged. V2 adds:

```json
{
    "claim_evidence": [],
    "agent_trace": {
        "decisions": [],
        "pages_selected": 0,
        "max_pages": 10,
        "max_depth": 2,
        "time_budget_seconds": 90.0,
        "elapsed_seconds": 0.0,
        "stop_reason": ""
    },
    "evaluation": {
        "status": "not_run",
        "metrics": {}
    }
}
```

CSV exports append matching trailing columns: `claim_evidence_count`, `verified_claims_count`, `unverified_claims_count`, `claim_evidence`, `agent_pages_selected`, `agent_stop_reason`, `evaluation_status`, `llm_calls`, `total_input_tokens`, `total_output_tokens`, `usage_available`, and `cost_is_estimate`.

## 7. V2 Testing

```powershell
# All offline unit tests (v1 + v2 claims, adaptive crawler, evaluation, usage/cost, CI/Docker)
python -m pytest -v

# Live three-domain integration tests (requires network & API keys)
python -m pytest -m integration

# Lint and compile checks
ruff check src evaluation tests
python -m compileall -q src evaluation tests
```

## 8. V2 Known Limitations

- **Adaptive crawling stopping tradeoff:** Heuristic early stopping reduced `supabase.com` to 2 pages (`-26.6%` tokens) but skipped `/company`; on `postman.com`, the `company` keyword boosted localized `/jp/company/*` and `/careers/open-positions` pages ahead of `/company/about-postman`.
- **Verbatim excerpt recall variance:** Strict verbatim excerpt checks pushed live v2 `leadership_precision` to `1.0` (`unsupported_claim_rate: 0.0`, `evidence_verification_rate: 0.8684`), while LLM paraphrasing lowered `leadership_recall` to `0.3333` in that live run (`v1-baseline`: `0.7778`).
- **Third-party email leakage:** In the live v2 run, `support@livit.it.com` appeared on a crawled/Tavily Supabase page and was extracted into `contact_points` because email-domain ownership was not enforced strictly against the company domain.
- **Dynamic / inaccessible content & bot protection:** Anti-bot challenges (Cloudflare/CAPTCHA/WAF) and JS-obfuscated emails cannot be bypassed or reliably extracted.
- **Groq rate limits:** The `openai/gpt-oss-120b` on-demand tier enforces an 8,000 TPM cap; website content is capped at `18,000` characters per company to avoid HTTP `413` errors.
- **Missing API pricing configuration:** `estimated_cost_usd` is `null` unless `LLM_INPUT_COST_PER_1M_TOKENS` and `LLM_OUTPUT_COST_PER_1M_TOKENS` (or legacy `GROQ_*` aliases) are configured in `.env`.
- **Docker runtime validation:** `docker` is unavailable on the local Windows host, so `Dockerfile` and `.dockerignore` were validated statically only.
- **External evaluation scope:** Gold dataset covers 3 companies (`postman.com`, `supabase.com`, `vapi.ai`), and `ruff` is now installed locally and passes with `pyproject.toml`.

## 9. Illustrative Sample Usage Block

*(Illustrative example values — actual token counts and costs depend on the crawled site and configured pricing env vars.)*

```json
"usage": {
    "provider": "groq",
    "domain": "example.com",
    "prompt_tokens": 6000,
    "completion_tokens": 1500,
    "total_input_tokens": 6000,
    "total_output_tokens": 1500,
    "total_tokens": 7500,
    "llm_calls": 2,
    "usage_available": true,
    "pricing_configured": true,
    "cost_is_estimate": true,
    "estimated_cost_usd": 0.009,
    "calls": [
        {
            "stage": "company_extraction",
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "domain": "example.com",
            "timestamp_utc": "2026-12-24T00:00:00+00:00",
            "input_tokens": 4000,
            "output_tokens": 1000,
            "prompt_tokens": 4000,
            "completion_tokens": 1000,
            "total_tokens": 5000,
            "usage_available": true,
            "estimated_cost_usd": 0.006
        }
    ]
}
```

