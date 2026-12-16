# Cloak Scrap - E-Commerce Scraper, AI Product Analyzer & Thai FDA Pipeline

End-to-end Python toolkit for scraping Thai e-commerce platforms (Shopee, Lazada, Watsons, Konvy, TikTok Shop), cleaning/classifying product data with LLMs (Typhoon AI / NVIDIA NIM), combining omnichannel datasets, and enriching products with Thai FDA registry details.

## Files
- scrap_agent.py: Interactive orchestrator for all 5 platforms (Auto-Pipeline + Manual Mode)
- cloak_shopee_AI_bot.py / cloak_shopee.py: Shopee scrapers (with CV + AI CAPTCHA solver)
- cloak_lazada.py: Lazada scraper (shop, search, details, reviews)
- cloak_watsons.py: Watsons Thailand scraper
- cloak_konvy.py: Konvy Thailand scraper
- cloak_tiktok.py: TikTok Shop scraper (product URLs only)
- product_agent.py: Interactive post-processing menu
- clean_name.py: AI name cleaner, 4-level taxonomy classifier, omnichannel combiner, QA recheck & FDA enrichment
- fda_search_agent.py / search_fda.py: Thai FDA (Oryor / Cosmetica) lookup tools

## Setup
pip install cloakbrowser pandas openpyxl requests beautifulsoup4 lxml pydantic python-dotenv openai pillow numpy undetected-chromedriver selenium

## Usage
python scrap_agent.py
python product_agent.py
