"""
scrap_agent.py — E-Commerce Scraper Agent
══════════════════════════════════════════════════════════════════════

Auto-loads shop / brand URLs from a central memory JSON file
(D:\\workspace\\memory\\test_financial.json) and runs the correct
scraping pipeline for each platform.

Supported platforms  (from the JSON memory file):
  • Shopee   → SHOPEE_LINK   : list of shop URLs      → action 2 (+3)
  • Lazada   → LAZADA_LINK   : list of shop URLs      → action 2 (+3)
  • Watsons  → WATSONS_LINK  : list of brand URLs     → action 2 (+3)
  • Konvy    → KONVY_LINK    : list of brand/keywords OR brand/shop URLs
               (plain keywords → action 1; URLs like konvy.com/brand/xxx/ → action 2;
               both give full detail in one pass)
  • TikTok   → TIKTOK_LINK   : list of PRODUCT URLs  → action 3 (+4 optional)

⚠️  TikTok Shop can ONLY be scraped by PRODUCT URL.
    There is no keyword search (action 1), no shop/brand listing scrape
    (action 2) and no by-stars review scrape (action 5) for TikTok — paste
    product URLs (…/pdp/<slug>/<product_id>) or put them in TIKTOK_LINK.

STEPS IN THE PIPELINE
──────────────────────
For Shopee / Lazada:
  Action 2  — Collect Shop Products   (all products from a shop URL)
  Action 3  — Collect Product Details (specs + description per URL)

For Watsons:
  Action 2  — Collect Brand Products  (all products from brand URL,
               includes product details & description in one pass)

For Konvy:
  Action 1  — Search by Brand/Keyword (full product detail in one pass;
               reviews are a separate action 4 pass — just paste the
               product URL(s), the id is read straight off the URL)
  Action 2  — Collect Brand/Shop Products (all products from a brand URL,
               e.g. https://www.konvy.com/brand/srichand/; includes
               product details + description in one pass, same as action 1)

For TikTok:
  Action 3  — Collect Product Details (information + description per product URL)
  Action 4  — Collect Reviews         (all reviews per product URL)

After all platforms are scraped the collected files are ready to be
passed into product_agent.py, run in this order:

  1. Menu 1 — Clean Product Name        (per-platform, one file each)
     Menu 2 — Identify Product Info     (per-platform, one file each)
  2. Menu 4 — Combine Platforms         (merge all cleaned files into
                                          one Omnichannel master)
  3. Menu 6 — Search FDA Info           (run on the combined master so
                                          every platform's FDA_Noti gets
                                          looked up in a single pass)
  4. Menu 3 — Find Product Segment      (segment breakpoints are more
                                          meaningful once computed across
                                          the full combined dataset)
  5. Menu 5 — Find Winning Products     (final ranking)

USAGE
──────
python scrap_agent.py
  → interactive menu; choose Auto (A) to load from JSON, or Manual (M)
    to enter URLs at the keyboard as before.
"""

import asyncio
import json
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# ── Platform scrapers ─────────────────────────────────────────────────────────
import cloak_shopee_AI_bot as shopee
import cloak_lazada         as lazada
import cloak_watsons        as watsons
import cloak_konvy          as konvy
import cloak_tiktok         as tiktok

# ════════════════════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════════════════════

MEMORY_FILE = Path(r"workspace\memory\test_financial.json")

COMBINED_OUTPUT_DIR = "./combined_output"
Path(COMBINED_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

TZ_THAI = timezone(timedelta(hours=7))

# Keys inside the JSON memory file that hold shop / brand URLs
PLATFORM_URL_KEYS: Dict[str, str] = {
    "shopee":  "SHOPEE_LINK",
    "lazada":  "LAZADA_LINK",
    "watsons": "WATSONS_LINK",
    "konvy":   "KONVY_LINK",
    "tiktok":  "TIKTOK_LINK",   # PRODUCT URLs only (no shop/brand/keyword scrape on TikTok)
}

# ════════════════════════════════════════════════════════════════════════════════
# Step catalogue  (mirrors original scrap_agent.py)
# ════════════════════════════════════════════════════════════════════════════════

STEPS = {
    0: {
        "name": "Create / Refresh Session",
        "desc": "Login to platform and save browser session",
        "emoji": "🔐",
        "platforms": ["shopee", "lazada"],
    },
    1: {
        "name": "Search by Keyword",
        "desc": (
            "Scrape product listings from search results\n"
            "      Konvy: keyword = brand/title text; full detail\n"
            "             (brand/price/product_id) included in one pass"
        ),
        "emoji": "🔍",
        "platforms": ["shopee", "lazada", "watsons", "konvy"],
    },
    2: {
        "name": "Collect Shop / Brand Products",
        "desc": (
            "Shopee/Lazada: scrape all products from a shop URL\n"
            "      Watsons: scrape all products from brand URL(s)\n"
            "               (includes details + description in one pass)\n"
            "      Konvy: scrape all products from brand URL(s)\n"
            "             e.g. https://www.konvy.com/brand/srichand/\n"
            "             (includes details + description in one pass)"
        ),
        "emoji": "🛍️",
        "platforms": ["shopee", "lazada", "watsons", "konvy"],
    },
    3: {
        "name": "Collect Product Details",
        "desc": (
            "Get specs and description for products (requires product URLs)\n"
            "      [Watsons/Konvy already collect details in action 1 —\n"
            "       this is only for a standalone re-scrape]\n"
            "      TikTok: PRODUCT URL(s) only — info + description in one pass"
        ),
        "emoji": "📝",
        "platforms": ["shopee", "lazada", "tiktok"],
    },
    4: {
        "name": "Collect Reviews — With Comments",
        "desc": (
            "Shopee: scrape reviews with text comments (fast, up to ~3 000)\n"
            "      Lazada: standard review scraper\n"
            "      Watsons: scrape all customer feedback (paginated)\n"
            "      Konvy: scrape reviews via internal API — just paste\n"
            "             product URL(s) directly, no prior action 1/2\n"
            "             detail scrape needed (the id is read off the URL)\n"
            "      TikTok: scrape all reviews — PRODUCT URL(s) only"
        ),
        "emoji": "💬",
        "platforms": ["shopee", "lazada", "watsons", "konvy", "tiktok"],
    },
    5: {
        "name": "Collect Reviews — By Stars",
        "desc": "Scrape all reviews grouped by star rating (slower, more complete) [Shopee/Lazada only]",
        "emoji": "⭐",
        "platforms": ["shopee", "lazada"],
    },
}


# ════════════════════════════════════════════════════════════════════════════════
# Memory-file helpers
# ════════════════════════════════════════════════════════════════════════════════

def load_memory_file(path: Path = MEMORY_FILE) -> Optional[dict]:
    """
    Load the JSON memory file.  Returns None and prints a warning on failure.
    Accepts a raw path override for testing.
    """
    if not path.exists():
        print(f"⚠️  Memory file not found: {path}")
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        print(f"✅ Memory file loaded: {path}")
        return data
    except Exception as exc:
        print(f"❌ Could not parse memory file: {exc}")
        return None

def extract_urls_for_platform(data, platform: str) -> List[str]:
    """
    Pull the list of URLs for *platform* from the memory dict or list of dicts.

    The JSON value may be:
      • a list of strings
      • a single string (potentially comma-separated)
      • missing / null
    """
    key = PLATFORM_URL_KEYS.get(platform, "")
    if not key or not data:
        return []
        
    # Standardize data into a list of dictionaries to handle both JSON formats
    records = data if isinstance(data, list) else [data]
    
    all_urls = []
    for record in records:
        if not isinstance(record, dict):
            continue
            
        raw = record.get(key)
        if not raw:
            continue
            
        if isinstance(raw, list):
            all_urls.extend([str(u).strip() for u in raw if str(u).strip()])
        elif isinstance(raw, str) and raw.strip():
            # Split comma-separated URLs from the JSON string
            all_urls.extend([u.strip() for u in raw.split(",") if u.strip()])
            
    # Return unique URLs while preserving the order
    return list(dict.fromkeys(all_urls))

def _build_watsons_brand_map(urls: List[str]) -> Dict[str, str]:
    """
    Convert a list of Watsons brand URLs into the brand_map dict that
    run_brand_url() expects: { brand_name: brand_url }.

    The brand name is inferred from the last meaningful URL path segment
    (e.g. ".../innisfree" → "innisfree").  Users can override at runtime.
    """
    brand_map: Dict[str, str] = {}
    for url in urls:
        parts = [p for p in url.rstrip("/").split("/") if p and "http" not in p]
        name = parts[-1].replace("-", " ").title() if parts else url
        brand_map[name] = url
    return brand_map


# ════════════════════════════════════════════════════════════════════════════════
# General helpers  (carried over from original scrap_agent.py)
# ════════════════════════════════════════════════════════════════════════════════

def print_header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"{title.center(60)}")
    print(f"{'='*60}")


def get_list_input(prompt_text: str) -> List[str]:
    print(f"\n{prompt_text}")
    print("(Enter multiple items separated by commas)")
    user_input = input(">> ").strip()
    if not user_input:
        return []
    return [item.strip() for item in user_input.split(",") if item.strip()]


def load_df_from_file(file_path: str) -> Optional[pd.DataFrame]:
    path = Path(file_path.strip().strip('"').strip("'"))
    if not path.exists():
        print(f"❌ File not found: {path}")
        return None
    try:
        df = (
            pd.read_excel(path)
            if path.suffix.lower() in (".xlsx", ".xls")
            else pd.read_csv(path)
        )
    except Exception as exc:
        print(f"❌ Failed to read '{path}': {exc}")
        return None
    if "product_url" not in df.columns:
        print(f"❌ '{path.name}' has no 'product_url' column.  Found: {df.columns.tolist()}")
        return None
    if df.empty:
        print(f"❌ '{path.name}' is empty.")
        return None
    print(f"✅ Loaded {len(df):,} row(s) from '{path.name}'")
    return df


def get_product_urls_or_file(prompt_text: str):
    print(f"\n{prompt_text}")
    print("How do you want to provide product URLs?")
    print("  1. Paste URL(s) directly (comma separated)")
    print("  2. Load from a file path (.xlsx / .xls / .csv with a 'product_url' column)")
    choice = input("Enter choice (1 or 2) [default: 1]: ").strip()

    if choice == "2":
        while True:
            file_path = input("Enter full path to file: ").strip()
            if not file_path:
                print("❌ No path entered. Falling back to manual URL entry.")
                break
            df_loaded = load_df_from_file(file_path)
            if df_loaded is not None:
                urls = df_loaded["product_url"].dropna().unique().tolist()
                return urls, df_loaded
            retry = input("Try another path? (y/n) [default: y]: ").strip().lower()
            if retry in ("n", "no"):
                break

    urls = get_list_input("Enter product URL(s):")
    return urls, None


def get_brand_map_input() -> dict:
    print("\nEnter Watsons brand name(s) and URL(s).")
    print('Format per line:  "BrandName | https://www.watsons.co.th/en/all-brands/list/…"')
    print("Enter a blank line when done.\n")
    brand_map: Dict[str, str] = {}
    while True:
        entry = input(">> ").strip()
        if not entry:
            break
        if "|" not in entry:
            print("⚠️  Skipping — expected format:  BrandName | URL")
            continue
        name, url = entry.split("|", 1)
        name, url = name.strip(), url.strip()
        if name and url:
            brand_map[name] = url
    return brand_map


def _make_timestamp() -> str:
    return datetime.now(TZ_THAI).strftime("%Y%m%d_%H%M")


def _slugify(text: str, max_len: int = 30) -> str:
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_-]+", "_", text).strip("_")
    return text[:max_len]


def _build_filename(platform: str, actions: List[int], context_label: str = "") -> str:
    action_tag = "act" + "".join(str(a) for a in sorted(actions))
    parts = [platform, action_tag]
    if context_label:
        parts.append(_slugify(context_label))
    parts.append(_make_timestamp())
    return "_".join(parts)


def _label_from_brand_map(brand_map: dict) -> str:
    names = list(brand_map.keys())
    if len(names) == 1:
        return names[0]
    if len(names) <= 3:
        return "_".join(names)
    return f"{names[0]}_and_{len(names)-1}_more"


def _label_from_urls(urls: List[str]) -> str:
    if not urls:
        return ""
    parts = [p for p in urls[0].rstrip("/").split("/") if p and "http" not in p]
    fragment = parts[-1] if parts else urls[0]
    return _slugify(fragment)


def _label_from_keywords(keywords: List[str]) -> str:
    return _slugify("_".join(keywords[:2])) if keywords else ""


# ════════════════════════════════════════════════════════════════════════════════
# Combined-output writer  (unchanged from original)
# ════════════════════════════════════════════════════════════════════════════════

def _save_combined_excel(
    platform: str,
    selected_actions: List[int],
    context_label: str,
    df_shop:   Optional[pd.DataFrame],
    df_detail: Optional[pd.DataFrame],
    df_review: Optional[pd.DataFrame],
) -> None:
    has_shop   = df_shop   is not None and not df_shop.empty
    has_detail = df_detail is not None and not df_detail.empty
    has_review = df_review is not None and not df_review.empty

    if not any([has_shop, has_detail, has_review]):
        print("ℹ️  No DataFrames available — skipping combined output.")
        return
    if sum([has_shop, has_detail, has_review]) < 2:
        print("ℹ️  Only one data source collected — no combined file needed.")
        return

    base     = _build_filename(platform, selected_actions, context_label)
    out_path = Path(COMBINED_OUTPUT_DIR) / f"{base}_COMBINED.xlsx"

    # Build ONE merged products dataframe (this replaces the old
    # shop_products / product_detail / final_products 3-sheet output).
    if has_shop and has_detail:
        detail_cols = [c for c in df_detail.columns if c not in df_shop.columns or c == "product_url"]
        df_final = pd.merge(
            df_shop, df_detail[detail_cols], on="product_url", how="left", suffixes=("", "_detail"),
        )
    elif has_detail and not has_shop:
        df_final = df_detail.copy()
    else:
        df_final = df_shop.copy()

    if has_review:
        df_rev = df_review.copy()
        name_source = None
        if has_shop   and "product_url" in df_shop.columns   and "product_name" in df_shop.columns:
            name_source = df_shop[["product_url", "product_name"]].drop_duplicates("product_url")
        elif has_detail and "product_url" in df_detail.columns and "product_name" in df_detail.columns:
            name_source = df_detail[["product_url", "product_name"]].drop_duplicates("product_url")

        if name_source is not None and "product_url" in df_rev.columns:
            if "product_name" not in df_rev.columns:
                df_rev = pd.merge(
                    df_rev,
                    name_source.rename(columns={"product_name": "product_name_mapped"}),
                    on="product_url", how="left",
                )
                df_rev.insert(1, "product_name", df_rev.pop("product_name_mapped"))
            else:
                df_rev = pd.merge(
                    df_rev,
                    name_source.rename(columns={"product_name": "_pn_fill"}),
                    on="product_url", how="left",
                )
                mask = df_rev["product_name"].isna() | (df_rev["product_name"].str.strip() == "")
                df_rev.loc[mask, "product_name"] = df_rev.loc[mask, "_pn_fill"]
                df_rev.drop(columns=["_pn_fill"], inplace=True)

        # Fold review data onto the single products sheet: one row per
        # product, aggregating review text/rating into extra columns
        # instead of writing a separate sheet.
        if "product_url" in df_rev.columns:
            agg_cols = [c for c in df_rev.columns if c not in ("product_url", "product_name")]
            if agg_cols:
                df_rev_agg = (
                    df_rev.groupby("product_url")[agg_cols]
                    .agg(lambda s: " | ".join(str(v) for v in s.dropna()))
                    .add_prefix("review_")
                    .reset_index()
                )
                df_final = pd.merge(df_final, df_rev_agg, on="product_url", how="left")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_final.to_excel(writer, sheet_name="products", index=False)

    print("\n" + "=" * 60)
    print("📦 COMBINED OUTPUT SAVED")
    print(f"📁 File  : {out_path}")
    print(f"📋 Sheet : products  |  {len(df_final):,} rows  |  {df_final.shape[1]} cols")
    print("=" * 60)


# ════════════════════════════════════════════════════════════════════════════════
# NEW: Auto-pipeline  — reads JSON memory file and runs actions 2 (+3)
# ════════════════════════════════════════════════════════════════════════════════

async def run_auto_pipeline(memory_path: Path = MEMORY_FILE) -> None:
    """
    Automatically scrape all platforms whose URLs are defined in the
    memory JSON file.

    Pipeline per platform:
      Shopee / Lazada  → action 2 (shop products)  then action 3 (details)
      Watsons          → action 2 (brand products + details in one pass)

    Each platform runs independently; a failure on one platform does not
    stop the others.
    """
    print_header("🤖 Auto-Pipeline  (Memory File Mode)")

    data = load_memory_file(memory_path)
    if data is None:
        print("❌ Cannot proceed without memory file.  Falling back to manual mode.\n")
        await run_manual_pipeline()
        return

    # ── Show what URLs were found ─────────────────────────────────────────────
    print("\n📋 URLs found in memory file:")
    platform_urls: Dict[str, List[str]] = {}
    for platform in ["shopee", "lazada", "watsons", "konvy", "tiktok"]:
        urls = extract_urls_for_platform(data, platform)
        platform_urls[platform] = urls
        key = PLATFORM_URL_KEYS[platform]
        status = f"{len(urls)} URL(s)" if urls else "— not found / empty"
        print(f"   {platform.capitalize():<10}  [{key}]  {status}")
        for u in urls:
            print(f"               {u}")

    active = [p for p, urls in platform_urls.items() if urls]
    if not active:
        print("\n⚠️  No URLs found for any platform.  Nothing to scrape.")
        return

    print(f"\n▶  Will scrape: {', '.join(p.capitalize() for p in active)}")
    confirm = input("\nProceed? (y/n) [default: y]: ").strip().lower()
    if confirm in ("n", "no"):
        print("Aborted.")
        return

    # ── Shopee ────────────────────────────────────────────────────────────────
    if "shopee" in active:
        print_header("🟧 Shopee — Action 2: Shop Products")
        shop_urls = platform_urls["shopee"]
        context_label = _label_from_urls(shop_urls)
        df_shop: Optional[pd.DataFrame] = None
        df_detail: Optional[pd.DataFrame] = None

        try:
            df_shop = await shopee.run_shop_products(shop_urls)
        except Exception as exc:
            print(f"❌ Shopee action 2 error: {exc}")

        if df_shop is not None and not df_shop.empty and "product_url" in df_shop.columns:
            product_urls = df_shop["product_url"].dropna().unique().tolist()
            print(f"\n✅ {len(product_urls)} product URL(s) collected from Shopee shops.")
            print_header("🟧 Shopee — Action 3: Product Details")
            try:
                df_detail = await shopee.run_product_detail(product_urls)
            except Exception as exc:
                print(f"❌ Shopee action 3 error: {exc}")

        _save_combined_excel(
            platform="shopee",
            selected_actions=[2, 3],
            context_label=context_label,
            df_shop=df_shop,
            df_detail=df_detail,
            df_review=None,
        )

    # ── Lazada ────────────────────────────────────────────────────────────────
    if "lazada" in active:
        print_header("🟦 Lazada — Action 2: Shop Products")
        shop_urls = platform_urls["lazada"]
        context_label = _label_from_urls(shop_urls)
        df_shop_lz: Optional[pd.DataFrame] = None
        df_detail_lz: Optional[pd.DataFrame] = None

        try:
            df_shop_lz = await lazada.run_product_by_shop(shop_urls)
        except Exception as exc:
            print(f"❌ Lazada action 2 error: {exc}")

        if df_shop_lz is not None and not df_shop_lz.empty:
            print(f"\n✅ {len(df_shop_lz):,} product(s) collected from Lazada shops.")
            print_header("🟦 Lazada — Action 3: Product Details")
            try:
                df_detail_lz = await lazada.run_product_detail(df_product=df_shop_lz)
            except Exception as exc:
                print(f"❌ Lazada action 3 error: {exc}")

        _save_combined_excel(
            platform="lazada",
            selected_actions=[2, 3],
            context_label=context_label,
            df_shop=df_shop_lz,
            df_detail=df_detail_lz,
            df_review=None,
        )

    # ── Watsons ───────────────────────────────────────────────────────────────
    if "watsons" in active:
        print_header("🟩 Watsons — Action 2: Brand Products + Details")
        brand_map = _build_watsons_brand_map(platform_urls["watsons"])

        print("\n  Brand map inferred from URLs:")
        for name, url in brand_map.items():
            print(f"    • {name:<30} {url}")

        # Allow the user to rename brands before scraping
        edit = input("\n  Edit brand names? (y/n) [default: n]: ").strip().lower()
        if edit in ("y", "yes"):
            new_map: Dict[str, str] = {}
            for name, url in brand_map.items():
                new_name = input(f"    Rename '{name}' (leave blank to keep): ").strip()
                new_map[new_name if new_name else name] = url
            brand_map = new_map

        context_label = _label_from_brand_map(brand_map)
        df_watsons: Optional[pd.DataFrame] = None

        try:
            # Watsons action 2 (run_brand_url) already collects full product
            # details + description in a single pass — no separate action 3 needed.
            df_watsons = await watsons.run_brand_url(brand_map)
        except Exception as exc:
            print(f"❌ Watsons action 2 error: {exc}")

        if df_watsons is not None and not df_watsons.empty:
            print(f"\n✅ {len(df_watsons):,} product(s) collected from Watsons.")
        else:
            print("\n⚠️  No Watsons products were collected.")

    # ── Konvy ─────────────────────────────────────────────────────────────────
    if "konvy" in active:
        # KONVY_LINK entries may be either plain brand/title keywords
        # (→ action 1, run_search_keyword) or full brand/shop page URLs
        # like "https://www.konvy.com/brand/srichand/" (→ action 2,
        # run_brand_url). Both already scrape full product detail in a
        # single pass, so split by shape and run whichever applies.
        entries = platform_urls["konvy"]
        brand_urls = [e for e in entries if e.strip().lower().startswith("http")]
        keywords = [e for e in entries if not e.strip().lower().startswith("http")]
        df_konvy_parts: List[pd.DataFrame] = []

        if brand_urls:
            print_header("🩷 Konvy — Action 2: Brand/Shop Products (full detail)")
            try:
                df_brand = await konvy.run_brand_url(brand_urls)
                if df_brand is not None and not df_brand.empty:
                    df_konvy_parts.append(df_brand)
            except Exception as exc:
                print(f"❌ Konvy brand-URL error: {exc}")

        if keywords:
            print_header("🩷 Konvy — Action 1: Search by Brand/Keyword (full detail)")
            try:
                # Reviews (action 4) need product_id and are only
                # available via the manual pipeline for now.
                df_kw = await konvy.run_search_keyword(keywords)
                if df_kw is not None and not df_kw.empty:
                    df_konvy_parts.append(df_kw)
            except Exception as exc:
                print(f"❌ Konvy keyword-search error: {exc}")

        df_konvy = pd.concat(df_konvy_parts, ignore_index=True) if df_konvy_parts else None
        if df_konvy is not None and not df_konvy.empty:
            print(f"\n✅ {len(df_konvy):,} product(s) collected from Konvy.")
        else:
            print("\n⚠️  No Konvy products were collected.")

    # ── TikTok ────────────────────────────────────────────────────────────────
    if "tiktok" in active:
        # TikTok Shop can only be scraped by PRODUCT URL — TIKTOK_LINK must hold
        # product URLs (…/pdp/<slug>/<id>), not shop/brand pages or keywords.
        tiktok_urls = [u for u in platform_urls["tiktok"] if u.lower().startswith("http")]
        skipped = [u for u in platform_urls["tiktok"] if not u.lower().startswith("http")]
        if skipped:
            print(f"\n⚠️  TikTok: ignoring {len(skipped)} non-URL entr(y/ies) in TIKTOK_LINK "
                  "(TikTok supports product URLs only): " + ", ".join(skipped))

        if tiktok_urls:
            print_header("🎵 TikTok — Action 3: Product Details (product URLs only)")
            df_tiktok: Optional[pd.DataFrame] = None
            try:
                df_tiktok = await tiktok.run_product_detail(product_urls=tiktok_urls)
            except Exception as exc:
                print(f"❌ TikTok action 3 error: {exc}")

            if df_tiktok is not None and not df_tiktok.empty:
                print(f"\n✅ {len(df_tiktok):,} product(s) collected from TikTok.")
            else:
                print("\n⚠️  No TikTok products were collected.")

            # Reviews are slow (3 reviews per page — ~126 pages for 377 reviews),
            # so they are opt-in here instead of automatic.
            want = input("\n  Also scrape TikTok reviews? (y/n) [default: n]: ").strip().lower()
            if want in ("y", "yes"):
                print_header("🎵 TikTok — Action 4: Reviews")
                try:
                    df_tiktok_rv = await tiktok.run_product_reviews(product_urls=tiktok_urls)
                    if df_tiktok_rv is not None and not df_tiktok_rv.empty:
                        print(f"\n✅ {len(df_tiktok_rv):,} review(s) collected from TikTok.")
                except Exception as exc:
                    print(f"❌ TikTok action 4 error: {exc}")

    print_header("✅ Auto-Pipeline Complete")
    print(
        "\nNext steps in product_agent.py:\n"
        "  [2]  Identify Product Information  (AI insight columns)\n"
        "  [3]  Find Winning Products\n"
        "  [4]  Find Product Segment\n"
        "  [5]  Combine Platforms  (Omnichannel Master)\n"
    )


# ════════════════════════════════════════════════════════════════════════════════
# Manual pipeline  (original interactive flow, preserved intact)
# ════════════════════════════════════════════════════════════════════════════════

async def run_manual_pipeline() -> None:
    print_header("🤖 E-Commerce Scraper Agent  (Manual Mode)")

    # ── 1. Select Platform ────────────────────────────────────────────────────
    print("\nSelect Platform:")
    print("1. Shopee   🟧")
    print("2. Lazada   🟦")
    print("3. Watsons  🟩")
    print("4. Konvy    🩷")
    print("5. TikTok   🎵  (product URL only — no keyword / shop scrape)")

    platform_choice = input("\nEnter choice (1, 2, 3, 4 or 5): ").strip()
    platform = (
        "shopee"  if platform_choice == "1" else
        "lazada"  if platform_choice == "2" else
        "watsons" if platform_choice == "3" else
        "konvy"   if platform_choice == "4" else
        "tiktok"  if platform_choice == "5" else
        None
    )

    if not platform:
        print("❌ Invalid platform choice. Exiting.")
        return

    if platform == "tiktok":
        print("\nℹ️  TikTok Shop can only be scraped from PRODUCT URL(s) — "
              "no keyword search, no shop/brand listing.")

    # ── 2. Select Action(s) ───────────────────────────────────────────────────
    print_header("📋 Available Actions")
    available_steps = {k: v for k, v in STEPS.items() if platform in v["platforms"]}

    for key, step in available_steps.items():
        print(f"[{key}] {step['emoji']} {step['name']}")
        print(f"    └ {step['desc']}")

    action_str = input("\nEnter action number(s) separated by commas (e.g., 2,3): ").strip()
    selected_actions: List[int] = []
    for part in action_str.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            action = int(part)
            if action not in available_steps:
                print(f"⚠️  Skipping invalid / unsupported action: {part}")
                continue
            if action not in selected_actions:
                selected_actions.append(action)
        except ValueError:
            print(f"⚠️  Skipping non-numeric input: '{part}'")

    if not selected_actions:
        print("❌ No valid actions selected. Exiting.")
        return

    # ── 3. Execute Actions Sequentially ──────────────────────────────────────
    collected_df: Optional[pd.DataFrame] = None
    df_shop:      Optional[pd.DataFrame] = None
    df_detail:    Optional[pd.DataFrame] = None
    df_review:    Optional[pd.DataFrame] = None
    context_label: str = ""

    for action in selected_actions:
        print_header(f"🚀 Running: [{action}] {STEPS[action]['name']} on {platform.title()}")

        # ── Action 0 : Session ────────────────────────────────────────────────
        if action == 0:
            if platform == "shopee":
                await shopee.create_shopee_session()
            elif platform == "lazada":
                await lazada.create_lazada_session()

        # ── Action 1 : Search by Keyword ──────────────────────────────────────
        elif action == 1:
            keywords = [k.strip() for k in input("Enter keywords (comma separated): ").split(",") if k.strip()]
            if not context_label:
                context_label = _label_from_keywords(keywords)

            df_search: Optional[pd.DataFrame] = None
            if platform == "shopee":
                df_search = await shopee.run_search_keyword(keywords)
            elif platform == "lazada":
                df_search = await lazada.run_search_keyword(keywords)
            elif platform == "watsons":
                # Watsons' search already scrapes full product detail (brand,
                # price, sold, rating, reviews, …) per listing in one pass —
                # unlike Shopee/Lazada, there's no separate detail step to offer.
                df_search = await watsons.run_search_keyword(keywords)
                collected_df = df_search
            elif platform == "konvy":
                # Konvy's search (keyword = brand/title text) also scrapes
                # full detail per listing in one pass — same reasoning as Watsons.
                df_search = await konvy.run_search_keyword(keywords)
                collected_df = df_search

            product_urls: List[str] = (
                df_search["product_url"].dropna().unique().tolist()
                if df_search is not None and not df_search.empty and "product_url" in df_search.columns
                else []
            )

            if product_urls and platform in ("watsons", "konvy"):
                print(f"\n✅ {len(product_urls)} product(s) found — full detail already included (brand/price/…).")
            elif product_urls:
                print(f"\n✅ {len(product_urls)} product(s) found.")
                want = input("Also scrape detailed description? (y/n) [default: y]: ").strip().lower()
                if want in ("y", "yes", ""):
                    if platform == "shopee":
                        df_detail = await shopee.run_product_detail(product_urls)
                    elif platform == "lazada":
                        df_detail = await lazada.run_product_detail(product_urls=product_urls)

        # ── Action 2 : Shop / Brand Products ──────────────────────────────────
        elif action == 2:
            if platform == "watsons":
                brand_map = get_brand_map_input()
                if not brand_map:
                    print("❌ No brand entries provided. Skipping.")
                    continue
                if not context_label:
                    context_label = _label_from_brand_map(brand_map)
                collected_df = await watsons.run_brand_url(brand_map)
                df_shop = collected_df
            elif platform == "konvy":
                brand_urls = get_list_input("Enter Konvy brand URL(s) (e.g. https://www.konvy.com/brand/srichand/):")
                if not brand_urls:
                    print("❌ No brand URLs provided. Skipping.")
                    continue
                if not context_label:
                    context_label = _label_from_urls(brand_urls)
                # Konvy's brand scrape (run_brand_url) already collects full
                # product details in a single pass — no separate action 3 needed.
                collected_df = await konvy.run_brand_url(brand_urls)
                df_shop = collected_df
            else:
                shop_urls = get_list_input("Enter shop URL(s):")
                if not shop_urls:
                    print("❌ No shop URLs provided. Skipping.")
                    continue
                if not context_label:
                    context_label = _label_from_urls(shop_urls)
                if platform == "shopee":
                    collected_df = await shopee.run_shop_products(shop_urls)
                else:
                    collected_df = await lazada.run_product_by_shop(shop_urls)
                df_shop = collected_df

        # ── Actions 3 / 4 / 5 ────────────────────────────────────────────────
        elif action in (3, 4, 5):
            product_urls = []
            if (
                collected_df is not None
                and not collected_df.empty
                and "product_url" in collected_df.columns
            ):
                product_urls = collected_df["product_url"].dropna().unique().tolist()
                print(f"🔗 Auto-feeding {len(product_urls)} URL(s) from previous step …")
            else:
                prompt = "Enter product URL(s):" if action == 3 else "Enter product URL(s) for reviews:"
                product_urls, df_loaded = get_product_urls_or_file(prompt)
                if df_loaded is not None:
                    collected_df = df_loaded
                if not context_label:
                    context_label = _label_from_urls(product_urls)

            if not product_urls:
                print("❌ No product URLs provided. Skipping.")
                continue

            if action == 3:
                if platform == "shopee":
                    df_detail = await shopee.run_product_detail(product_urls)
                elif platform == "lazada":
                    df_detail = (
                        await lazada.run_product_detail(df_product=collected_df)
                        if collected_df is not None and not collected_df.empty
                        else await lazada.run_product_detail(product_urls=product_urls)
                    )
                    collected_df = df_detail
                elif platform == "watsons":
                    result = await watsons.run_product_detail(product_urls=product_urls, df_product=collected_df)
                    collected_df = result
                    df_detail = result
                elif platform == "konvy":
                    result = await konvy.run_product_detail(product_urls=product_urls, df_product=collected_df)
                    collected_df = result
                    df_detail = result
                elif platform == "tiktok":
                    # product URLs only — info + description scraped in one pass
                    result = await tiktok.run_product_detail(product_urls=product_urls, df_product=collected_df)
                    collected_df = result
                    df_detail = result

            elif action == 4:
                if platform == "shopee":
                    df_review = await shopee.run_product_reviews_with_comments(product_urls)
                elif platform == "lazada":
                    df_review = await lazada.run_reviews(product_urls)
                elif platform == "watsons":
                    df_review = await watsons.run_product_reviews(product_urls=product_urls, df_product=collected_df)
                elif platform == "konvy":
                    # Konvy's review API is keyed by product_id (not product_url),
                    # but run_product_reviews now derives the id straight from a
                    # pasted product_url too (no prior detail scrape required) —
                    # so pass both along; whichever is available gets used.
                    df_review = await konvy.run_product_review(
                        product_urls=product_urls, df_product=collected_df
                    )
                elif platform == "tiktok":
                    # product URLs only; clicks through the review pager page by page
                    df_review = await tiktok.run_product_reviews(
                        product_urls=product_urls, df_product=collected_df
                    )

            elif action == 5:
                if platform == "shopee":
                    df_review = await shopee.run_product_reviews_by_stars(product_urls)
                else:
                    df_review = await lazada.run_reviews(product_urls)

    # ── 4. Combined output ────────────────────────────────────────────────────
    ran_shop   = 2 in selected_actions
    ran_detail = 3 in selected_actions
    ran_review = bool({4, 5} & set(selected_actions))

    if sum([ran_shop, ran_detail, ran_review]) >= 2:
        print_header("📦 Building Combined Output File")
        _save_combined_excel(
            platform=platform,
            selected_actions=selected_actions,
            context_label=context_label,
            df_shop=df_shop,
            df_detail=df_detail,
            df_review=df_review,
        )

    print_header("✅ All Selected Tasks Complete!")


# ════════════════════════════════════════════════════════════════════════════════
# Entry-point menu
# ════════════════════════════════════════════════════════════════════════════════

async def main() -> None:
    print_header("🤖 E-Commerce Scraper Agent")
    print(
        "\n  [A]  Auto-Pipeline  — load shop/brand URLs from memory file\n"
        f"       ({MEMORY_FILE})\n\n"
        "  [M]  Manual Mode   — select platform & actions interactively\n"
    )
    mode = input("Choose mode (A / M) [default: A]: ").strip().upper() or "A"

    if mode == "A":
        # Optionally override the memory file path
        custom = input(
            f"Memory file path [press Enter for default:\n  {MEMORY_FILE}]: "
        ).strip().strip('"').strip("'")
        mem_path = Path(custom) if custom else MEMORY_FILE
        await run_auto_pipeline(mem_path)
    else:
        await run_manual_pipeline()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n🛑 Interrupted by user. Exiting gracefully.")
        sys.exit(0)