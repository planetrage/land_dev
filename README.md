# land_dev

Standalone SEO audit engine for land development and civil engineering contractors.
Wire Pete's scraper data in, get a full decision-grade audit out.

## What it does

Takes a domain URL (or pre-scraped page data from Pete's scraper) and produces:
- Markdown audit report with health score
- DOCX export ready for client delivery
- C1 primary constraint analysis
- C2 executive diagnosis
- C3 decision layer with prioritized fixes

## Prerequisites

- Python 3.12+
- Docker (for SearXNG local SERP enrichment)
- OpenAI or Anthropic API key

## Setup

```bash
# Clone and install
git clone https://github.com/planetrage/land_dev
cd land_dev
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e .

# Configure
cp .env.example .env
# Edit .env and fill in your API keys

# (Optional) Start SearXNG for SERP enrichment
# Install Docker Desktop first, then:
docker run -d -p 8888:8080 searxng/searxng
```

## Running an Audit

### From a live URL
```bash
python scripts/run_audit.py https://example-contractor.com
```

### With paid enrichment (DataForSEO + Perplexity)
```bash
python scripts/run_audit.py https://example-contractor.com --paid
```

### Skip SERP enrichment (faster, offline)
```bash
python scripts/run_audit.py https://example-contractor.com --skip-serp
```

### Use a specific model
```bash
python scripts/run_audit.py https://example-contractor.com --model gpt-4o
```

Output lands in `exports/` as both `.md` and `.docx`.

## Bulk Scanning (Prospecting)

```bash
# domains.txt: one domain per line
python scripts/bulk_scan.py domains.txt --output prospects.csv
```

Runs fast (no LLM) health score only — use for initial triage before full audit.

## Pete's Scraper Integration

If Pete's scraper has already collected the page data, skip the live crawl:

```python
from adapters.land_dev_intake import convert_land_dev_data
from engine.intake.run_audit_from_scrape import run_audit_from_config

# Pete's data → engine config
config = convert_land_dev_data(pete_data)

# Run the full audit pipeline
run_audit_from_config(config)
```

See `examples/sample_input.json` for the expected input format.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes (if using OpenAI) | OpenAI API key |
| `ANTHROPIC_API_KEY` | Yes (if using Anthropic) | Anthropic API key |
| `LLM_PROVIDER` | No | `openai` (default) or `anthropic` |
| `OPENAI_MODEL` | No | Default: `gpt-4o-mini-2024-07-18` (auto-upgraded for audits) |
| `ANTHROPIC_MODEL` | No | Default: `claude-sonnet-4-6` |
| `PERPLEXITY_API_KEY` | No | Enables competitive intelligence narratives |
| `DATAFORSEO_LOGIN` | No | Enables keyword + backlink data |
| `DATAFORSEO_PASSWORD` | No | Required with `DATAFORSEO_LOGIN` |
| `PAGESPEED_API_KEY` | No | Enables Core Web Vitals data |
| `GROQ_API_KEY` | No | Fallback metadata extraction for JS-heavy sites |
| `SEARXNG_BASE_URL` | No | Default: `http://localhost:8888` |

## Project Structure

```
engine/
├── intake/          # Site scraper, SERP enricher, blocked page classifier
├── workers/         # Audit workers (base, C1, C2, C3) + renderers
├── enrichment/      # EnrichmentBundle, confidence scaling, competitive templates
├── quality/         # Gatekeeper policy, evidence verifier, report assembler
├── analysis/        # Link graph (PageRank-lite, orphan detection)
├── llm/             # Multi-provider LLM (OpenAI, Anthropic, Groq, Ollama)
├── constraints/     # Dependency graph for constraint analysis
├── store/           # JSON-based audit storage
├── crawl_evidence.py  # Evidence table builder
├── gatekeeper.py    # Claim verification against crawl evidence
└── truncator.py     # Smart text truncation

adapters/
└── land_dev_intake.py   # Convert Pete's scraper format → engine config

scripts/
├── run_audit.py     # Main entry point
└── bulk_scan.py     # Fast health score scan for prospecting

data/
├── seo_audits/      # Stored audit JSON
├── crawl_configs/   # Saved crawl configurations
├── competitor_cache/
└── sessions/

exports/             # Audit output (Markdown + DOCX)
examples/
└── sample_input.json  # Example Pete scraper input format
```

## Audit Pipeline

```
URL
 └─ site_scraper.py     (two-pass crawl, browser-like posture)
     └─ serp_enricher.py  (SearXNG SERP data)
         └─ bundle_assembler.py  (DataForSEO + PageSpeed + Perplexity)
             └─ audit_worker.py        (base audit)
                 └─ primary_constraint_worker.py  (C1)
                     └─ executive_diagnosis_worker.py  (C2)
                         └─ decision_layer_worker.py   (C3)
                             └─ copy_editor.py
                                 └─ renderer_markdown.py + renderer_docx.py
                                     └─ gatekeeper.py  (claim verification)
                                         └─ exports/
```

## License

MIT
