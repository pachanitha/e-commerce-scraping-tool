# Cloak Scrap

E-commerce scraping, AI product analysis, and Thai FDA enrichment toolkit.

An end-to-end Python toolkit for scraping Thai e-commerce platforms
(**Shopee, Lazada, Watsons, Konvy, TikTok Shop**), cleaning and classifying
product data with LLMs (**Typhoon AI / NVIDIA NIM**), combining omnichannel
datasets, and enriching products with official **Thai FDA (อย.)** registration
details.

## Project structure

| File | Purpose |
| --- | --- |
| `scrap_agent.py` | Interactive orchestrator for all 5 platforms (Auto-Pipeline via JSON memory file + Manual Mode). |
| `cloak_shopee_AI_bot.py` | Shopee scraper (shop products, keyword search, details, reviews) with local CV + AI vision CAPTCHA solver. |
| `cloak_shopee.py` | Alternative / legacy Shopee scraper. |
| `cloak_lazada.py` | Lazada scraper (shop products, keyword search, details, reviews). |
| `cloak_watsons.py` | Watsons Thailand scraper (keyword search, brand URLs, details, reviews). |
| `cloak_konvy.py` | Konvy Thailand scraper (keyword/brand search, brand URLs, details, JSON API reviews). |
| `cloak_tiktok.py` | TikTok Shop scraper (product URLs only: info, description, reviews). |
| `product_agent.py` | Interactive post-processing menu (clean names, AI insights, combine platforms, price segments, FDA lookup, winning products). |
| `clean_name.py` | Core AI extraction engine, 4-level taxonomy classifier, omnichannel combiner, QA recheck, and FDA enrichment. |
| `fda_search_agent.py` | `FDASearchAgent` class and `enrich_dataframe_with_fda()` helper for Thai FDA lookups. |
| `search_fda.py` | Standalone Thai FDA lookup script. |

## Setup

Requirements are listed in `requirements.txt`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root (it is git-ignored, never commit it):

```dotenv
# LLM providers
TYPHOON_API_KEY=...
NVIDIA_API_KEY=...
OPENROUTER_API_KEY=...

# Optional
CHROME_BIN=...
NAME_MODEL=typhoon-v2.5-30b-a3b-instruct
INSIGHT_MODEL=typhoon-v2.5-30b-a3b-instruct
```

## Usage

```bash
# Scrape products from one or more platforms
python scrap_agent.py

# Post-process the scraped files (clean, classify, combine, FDA lookup)
python product_agent.py
```

## Notes

- Scraped output files (`*.xlsx`, `*.csv`), browser sessions, caches, and the
  `.env` file are excluded from version control via `.gitignore`.
- The scrapers drive real browsers, so a Chrome/Chromium installation may be
  required (`CHROME_BIN` can point at a specific binary).
