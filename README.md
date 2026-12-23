# ProspectIQ

**Autonomous AI-Powered Company Intelligence & Lead Enrichment Agent**  
*Discover. Navigate. Extract. Verify. Enrich.*

ProspectIQ accepts one or more company domains, autonomously crawls and discovers relevant public pages with Playwright, extracts clean content with BeautifulSoup, synthesizes structured company intelligence with Groq (`openai/gpt-oss-120b`), enriches leadership and public contact data via Tavily with strict evidence-tier verification, tracks actual LLM token usage, and exports structured JSON and CSV reports.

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

## Installation

1. **Create and activate a virtual environment (Python 3.12):**
   ```bash
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Install Playwright Chromium browser:**
   ```bash
   playwright install chromium
   ```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

```env
# Required
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

# Optional pricing configuration (USD per 1,000,000 tokens)
# Leave unset to output null for estimated_cost_usd
# GROQ_INPUT_COST_PER_1M_TOKENS=
# GROQ_OUTPUT_COST_PER_1M_TOKENS=
```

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

`src/utils/usage.py` records the actual `prompt_tokens`, `completion_tokens`, and `total_tokens` returned by Groq for each call (`company_extraction` and `leadership_verification`).

- Token counts are never fabricated.
- `estimated_cost_usd` is `null` by default because pricing varies by plan and changes over time.
- To enable cost estimation, set `GROQ_INPUT_COST_PER_1M_TOKENS` and `GROQ_OUTPUT_COST_PER_1M_TOKENS` in `.env` (USD per 1M tokens).

---

## Testing

### Unit tests (offline, deterministic)
```bash
pytest
```
Runs 44 unit tests covering browser error handling/retries, URL discovery, content cleanup & email filtering, LLM extraction & usage tracking, evidence-tier verification, confidence scoring, exporters, and orchestrator resilience. Live integration tests are deselected by default via `pytest.ini`.

### Live integration tests (requires network & API keys)
```bash
pytest -m integration
```

---

## Known Limitations

- **Conservative verbatim verification:** Because quoted excerpts must match the search snippet verbatim after whitespace normalization, occasionally a valid executive (for example `Paul Copplestone` on `supabase.com`) is rejected if the LLM paraphrases or omits a word in the excerpt. This trades recall for low hallucination risk.
- **Groq on-demand TPM cap:** The `openai/gpt-oss-120b` on-demand tier enforces an 8,000 tokens-per-minute limit. Website content is capped at `18,000` characters per company to avoid HTTP `413` overflows; very large sites may omit lower-priority pages past that cap.
- **Anti-bot protection:** Sites protected by Cloudflare/CAPTCHA/WAF challenges are detected and reported as `PermanentCrawlError(reason="bot_protection_detected")` rather than bypassed.
- **Directory freshness:** `MEDIUM`-tier candidates from third-party directories may include outdated titles; they are intentionally isolated in `unverified_leadership_candidates`.
- **Single-page email parsing:** Contact emails displayed only as images, obfuscated JavaScript, or inside contact forms cannot be extracted.
