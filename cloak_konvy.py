"""
cloak_konvy.py
────────────────────────────────────────────────────────────────
Konvy Thailand scraper — mirrors cloak_watsons.py structure.

Ported from the user's two exploratory notebooks:
  • konvy_scraping_brands_1.ipynb   (Selenium listing + detail scrape)
  • Konvy_comment_scraper.ipynb     (requests-based review API)

Differences from the notebooks:
  • Uses CloakBrowser (Playwright) instead of raw Selenium — consistent
    with the rest of this project, no new selenium/webdriver_manager dep.
  • No login step — Konvy's catalog/detail/review data is all public
    (the notebook's login attempt was failing anyway and isn't needed).
  • Listing pagination now scrolls until the tile count stabilises
    instead of a fixed sleep — the notebook's fixed-sleep approach was
    observed returning "Found 0 products" on every brand.
  • First empty listing page auto-dumps HTML + screenshot for diagnosis
    (mirrors cloak_shopee_AI_bot.py's captcha/raw-item debug dumps).
  • Reviews use the confirmed internal JSON API (ajax_comment.php) —
    no browser needed for that part at all.

Public entry-points:
  run_search_keyword(keywords)        → pd.DataFrame   full detail rows (brand/price/product_id/…)
  run_brand_url(brand_urls)           → pd.DataFrame   full detail rows for every product on a
                                                        brand/shop listing page (e.g. konvy.com/brand/srichand/)
                                                        — mirrors Shopee/Lazada "shop products" / Watsons
                                                        "brand products" (menu action 2)
  run_product_detail(product_urls)    → pd.DataFrame   detail rows (standalone re-scrape)
  run_product_reviews(product_urls)   → pd.DataFrame   review rows (product_id is read straight off
                                                        the URL — no prior detail scrape required)
"""

import asyncio
import json
import random
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from cloakbrowser import launch_persistent_context_async


def _make_soup(html: str) -> BeautifulSoup:
    """
    Prefer lxml (faster) but fall back to Python's built-in html.parser
    if lxml isn't installed on this machine, so scraping doesn't hard-fail
    just because a machine is missing an optional C-extension dependency
    (e.g. "Couldn't find a tree builder with the features you requested: lxml").
    """
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")

# ════════════════════════════════════════════════════════════════
# Directories & Config
# ════════════════════════════════════════════════════════════════

OUTPUT_DIR = "./konvy/collected_data"
TEMP_DIR   = "./konvy/collected_data/temp"
LOG_DIR    = "./konvy/log"

REQUEST_DELAY_MIN = 1.5
REQUEST_DELAY_MAX = 4.0

CHECKPOINT_EVERY_PRODUCTS = 10

# Hard ceiling per product-detail page — guards against a stalled page
# (anti-bot challenge, dead navigation) hanging the whole run.
PRODUCT_DETAIL_TIMEOUT = 90

RESUME_FROM_BACKUP = True

for _folder in [OUTPUT_DIR, TEMP_DIR, LOG_DIR]:
    Path(_folder).mkdir(parents=True, exist_ok=True)

print(f"📂 Output folder          : {OUTPUT_DIR}")
print(f"💾 Temp checkpoint folder : {TEMP_DIR}")

TZ_THAI = timezone(timedelta(hours=7))

LISTING_BASE = "https://www.konvy.com/list/"
DETAIL_DEDUPE_COLS = ["product_url"]
REVIEW_DEDUPE_COLS = ["review_id"]
# Brand/shop listing scrape (menu action 2) ends up as full detail rows too,
# so it dedupes on the same key as DETAIL_DEDUPE_COLS.
BRAND_DEDUPE_COLS = ["product_url"]

# Attribute-box label aliases (Thai/English) — anything not matched here
# is kept verbatim in `other_attributes` (JSON string), same pattern as
# Shopee's spec-mapping "Other" bucket.
_PRODUCT_ID_LABELS = {"product id", "รหัสสินค้า", "sku", "รหัส", "product code"}
_BRAND_LABELS = {"brand", "แบรนด์", "ยี่ห้อ"}

_REVIEW_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/115.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/100.0 Safari/537.36",
]

# One-shot debug flag: dump the first empty listing page so the real HTML
# (possibly changed since the notebook was written) can be inspected.
_LISTING_DEBUG_DUMPED = False

# Windows event-loop fix
if sys.platform == "win32":
    import functools, asyncio.proactor_events, asyncio.base_subprocess

    def _silence(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except Exception:
                pass
        return wrapper

    asyncio.proactor_events._ProactorBasePipeTransport.__del__ = _silence(
        asyncio.proactor_events._ProactorBasePipeTransport.__del__
    )
    asyncio.base_subprocess.BaseSubprocessTransport.__del__ = _silence(
        asyncio.base_subprocess.BaseSubprocessTransport.__del__
    )
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


# ════════════════════════════════════════════════════════════════
# General Helpers
# ════════════════════════════════════════════════════════════════
def _make_timestamp() -> str:
    return datetime.now(TZ_THAI).strftime("%Y%m%d_%H%M")


def _scraped_date() -> str:
    return datetime.now(TZ_THAI).strftime("%d/%m/%Y")


def _collected_at() -> str:
    return datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")


# ════════════════════════════════════════════════════════════════
# Standardized cross-platform Product Data schema
# (same final columns as cloak_shopee_AI_bot.py / cloak_lazada.py /
# cloak_watsons.py, so all 4 platforms' product dataframes can be
# concatenated directly): product_name, brand_name, product_size,
# sold_count, product_url, image_url, sales_values, source_platform,
# collected_at.
# ════════════════════════════════════════════════════════════════
PRODUCT_OUTPUT_COLS = [
    "product_name", "brand_name", "product_size", "sold_count",
    "product_url", "image_url", "sales_values", "source_platform",
    "collected_at",
]

_SIZE_LABELS = {"size", "ขนาด", "ปริมาณ", "net weight", "net wt", "capacity", "volume"}


def _to_number(val) -> float:
    """Best-effort numeric coercion — strips currency symbols, commas,
    Thai text, and '+' suffixes. Returns 0.0 if nothing numeric is left."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = re.sub(r"[^\d.]", "", str(val).strip())
    if not s or s == ".":
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def _extract_product_size(other_attributes) -> str:
    """Pull a size/volume value out of the `other_attributes` JSON blob
    (attribute-box fields that didn't map to product_id/brand), matching
    common Thai/English size labels."""
    if not other_attributes:
        return ""
    try:
        attrs = json.loads(other_attributes) if isinstance(other_attributes, str) else other_attributes
    except Exception:
        return ""
    if not isinstance(attrs, dict):
        return ""
    for label, value in attrs.items():
        if str(label).strip().lower() in _SIZE_LABELS:
            return value
    return ""


def _extract_detail_section(soup, title_text: str) -> str:
    """Pull the text content out of a `div.pro-detail-main-detatls` block
    identified by its `div.pro-detail-main-title` heading (e.g. "Details",
    "BRAND", "Usage"). These sit alongside the attribute-box on the detail
    page but are a separate part of the DOM, so `attribute-box` parsing
    alone never picks them up. Images inside the block are skipped —
    only the descriptive text is kept."""
    for block in soup.find_all("div", class_="pro-detail-main-detatls"):
        title_el = block.find("div", class_="pro-detail-main-title")
        if not title_el:
            continue
        if title_el.get_text(strip=True).strip().lower() != title_text.strip().lower():
            continue
        content_el = block.find("div", class_="pro-detail-main-detatls-con")
        if not content_el:
            return ""
        text = content_el.get_text(separator=" ", strip=True)
        return re.sub(r"\s+", " ", text).strip()
    return ""


def _finalize_product_rows(rows: list) -> list:
    """Map Konvy's raw detail-scrape rows onto the standardized
    cross-platform product schema, computing
    sales_values = discount_price (sale_price) * sold_count.
    """
    finalized = []
    for row in rows:
        sale_price = _to_number(row.get("sale_price"))
        sold_count = _to_number(row.get("sold"))
        finalized.append({
            "product_name":    row.get("product_name", ""),
            "brand_name":      row.get("brand", ""),
            "product_size":    _extract_product_size(row.get("other_attributes")),
            "sold_count":      sold_count,
            "product_url":     row.get("product_url", ""),
            "image_url":       row.get("image_url", ""),
            "sales_values":    round(sale_price * sold_count, 2),
            "source_platform": row.get("source", "Konvy"),
            "collected_at":    row.get("collected_at", ""),
        })
    return finalized


def _finalize_detail_rows(rows: list) -> list:
    """Like _finalize_product_rows, but for rows that already went through
    _scrape_product_detail (run_search_keyword / run_brand_url / run_product_detail).

    Those rows carry the full detail-page scrape (product_id, prices,
    category/sub_category/leaf_category, rating, review_count,
    other_attributes, …) which downstream steps (clean_name.py's FDA_Noti
    scan, AI insight generation) depend on. _finalize_product_rows discarded
    all of this down to the 9 standardized cross-platform columns — this
    keeps every raw field and just adds the standardized columns on top.
    """
    finalized = []
    for row in rows:
        sale_price = _to_number(row.get("sale_price"))
        sold_count = _to_number(row.get("sold"))
        out = dict(row)  # keep every raw detail field
        out.update({
            "brand_name":      out.pop("brand", ""),
            "product_size":    _extract_product_size(row.get("other_attributes")),
            "sold_count":      sold_count,
            "sales_values":    round(sale_price * sold_count, 2),
            "source_platform": out.pop("source", "Konvy"),
        })
        out.pop("sold", None)  # superseded by numeric sold_count above
        finalized.append(out)
    return finalized


async def _human_delay(min_d: float = REQUEST_DELAY_MIN, max_d: float = REQUEST_DELAY_MAX):
    await asyncio.sleep(random.uniform(min_d, max_d))


def _save_checkpoint(rows: list, data_prefix: str, dedupe_cols: Optional[List[str]] = None,
                      reason: str = "checkpoint"):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if dedupe_cols:
        valid = [c for c in dedupe_cols if c in df.columns]
        if valid:
            df = df.drop_duplicates(subset=valid)
    path = Path(TEMP_DIR) / f"{data_prefix}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"   💾 Checkpoint [{reason}]: {path}  ({len(df):,} rows)")


def _save_final(rows: list, final_prefix: str, dedupe_cols: Optional[List[str]] = None) -> pd.DataFrame:
    if not rows:
        print(f"   ⚠️  No data to save: {final_prefix}")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if dedupe_cols:
        valid = [c for c in dedupe_cols if c in df.columns]
        if valid:
            df = df.drop_duplicates(subset=valid)

    ts   = _make_timestamp()
    xlsx = Path(OUTPUT_DIR) / f"{final_prefix}_{ts}.xlsx"
    csv  = Path(OUTPUT_DIR) / f"{final_prefix}_{ts}.csv"

    df.to_excel(xlsx, index=False)
    df.to_csv(csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"✅ FINAL FILE SAVED : {final_prefix}")
    print(f"📊 Total Rows       : {len(df):,}")
    print(f"📋 Columns          : {df.columns.tolist()}")
    print(f"💾 XLSX             : {xlsx}")
    print(f"💾 CSV              : {csv}")
    print("=" * 60)
    return df


def _load_backup(data_prefix: str, dedupe_cols: Optional[List[str]] = None) -> list:
    path = Path(TEMP_DIR) / f"{data_prefix}.csv"
    if not path.exists():
        print(f"ℹ️  No backup found: {path}")
        return []
    try:
        df = pd.read_csv(path)
        if dedupe_cols:
            valid = [c for c in dedupe_cols if c in df.columns]
            if valid:
                df = df.drop_duplicates(subset=valid)
        rows = df.to_dict(orient="records")
        print(f"🔁 Backup loaded: {path}  ({len(rows):,} rows)")
        return rows
    except Exception as e:
        print(f"⚠️  Failed to load backup {path}: {e}")
        return []


def _load_done_keys(data_prefix: str) -> set:
    """Load the set of product_urls fully paginated in a previous run."""
    path = Path(TEMP_DIR) / f"{data_prefix}_done.json"
    if not path.exists():
        return set()
    try:
        keys = set(json.loads(path.read_text(encoding="utf-8")))
        print(f"🔁 Done-keys loaded: {path}  ({len(keys):,} URLs)")
        return keys
    except Exception as e:
        print(f"⚠️  Failed to load done-keys {path}: {e}")
        return set()


def _save_done_keys(data_prefix: str, keys: set) -> None:
    """Persist the set of fully-scraped product_urls to collected_data/temp/*_done.json."""
    Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(TEMP_DIR) / f"{data_prefix}_done.json"
    path.write_text(json.dumps(sorted(keys), ensure_ascii=False, indent=2), encoding="utf-8")


# ════════════════════════════════════════════════════════════════
# CloakBrowser context
# ════════════════════════════════════════════════════════════════
async def _create_browser_context(block_images: bool = False):
    """Konvy is a public site — no saved login session needed, but we
    still use CloakBrowser for stealth / human-like fingerprinting."""
    context = await launch_persistent_context_async(
        "./konvy/browser_session",
        headless=False,
        viewport={"width": 1366, "height": 768},
        locale="th-TH",
        timezone_id="Asia/Bangkok",
        humanize=True,
    )
    page = context.pages[0] if context.pages else await context.new_page()
    if block_images:
        async def _block(route):
            await route.abort()
        await page.route("**/*.{png,jpg,jpeg,webp,gif,svg}", _block)
    return context, page


async def _accept_cookie(page) -> bool:
    """Dismiss Konvy's cookie/notice banner if present."""
    selectors = [
        "div.got-it",
        ".accept-cookie",
        "button:has-text('ยอมรับ')",
        "button:has-text('Accept')",
    ]
    for sel in selectors:
        try:
            btn = page.locator(sel).first
            if await btn.count() > 0 and await btn.is_visible(timeout=3000):
                await btn.click()
                await asyncio.sleep(0.5)
                return True
        except Exception:
            continue
    return False


async def _dump_listing_debug(page, keyword: str, page_num: int) -> None:
    """
    Save + print HTML/screenshot of the first EMPTY listing page encountered
    this run. The notebook this was ported from logged "Found 0 products" on
    every brand it tried — this dump makes the next real run self-diagnosing
    instead of guessing at CSS selectors blind.
    """
    global _LISTING_DEBUG_DUMPED
    if _LISTING_DEBUG_DUMPED:
        return
    _LISTING_DEBUG_DUMPED = True
    ts = _make_timestamp()
    safe_kw = re.sub(r"[^\w-]", "_", keyword)[:30]
    base = Path(LOG_DIR) / f"listing_debug_{safe_kw}_p{page_num}_{ts}"
    try:
        html = await page.content()
        base.with_suffix(".html").write_text(html, encoding="utf-8")
    except Exception as e:
        print(f"   ⚠️  [DEBUG] Could not save HTML: {e}")
    try:
        await page.screenshot(path=str(base.with_suffix(".png")), full_page=True)
    except Exception as e:
        print(f"   ⚠️  [DEBUG] Could not save screenshot: {e}")
    print(f"   🧪 [DEBUG] Empty listing page dumped → {base}.{{html,png}}")


async def _scroll_until_stable(page, max_rounds: int = 12) -> int:
    """
    Konvy lazy-loads product tiles on scroll. The source notebook used a
    fixed 1-second sleep after two scroll calls, which was observed to
    return 0 tiles — scroll repeatedly instead and stop once the tile
    count stops growing for two consecutive rounds (same pattern already
    proven on Shopee's shop-listing scraper).
    """
    prev_count = -1
    stable_rounds = 0
    for _ in range(max_rounds):
        try:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        except Exception:
            break
        await asyncio.sleep(1.0)
        try:
            count = await page.evaluate("document.querySelectorAll('p.product-name').length")
        except Exception:
            count = prev_count
        if count == prev_count and count > 0:
            stable_rounds += 1
            if stable_rounds >= 2:
                break
        else:
            stable_rounds = 0
        prev_count = count
    return max(prev_count, 0)


# ════════════════════════════════════════════════════════════════
# Low-level: paginate a listing page and collect product links
# ════════════════════════════════════════════════════════════════
async def _collect_links_from_url(page, keyword: str, cookie_dismissed: bool = False) -> tuple:
    """
    Navigate to Konvy's title-search listing for *keyword*, paginate through
    all pages, and return (list of {product_name_listing, product_url,
    image_url, keyword_searched}, cookie_dismissed).
    """
    collected: List[dict] = []
    url = f"{LISTING_BASE}?title={quote(keyword)}"

    await page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    await page.wait_for_selector("body", timeout=15_000)

    if not cookie_dismissed:
        await _accept_cookie(page)
        cookie_dismissed = True

    await asyncio.sleep(2)

    max_page = 1
    try:
        page_nums = await page.eval_on_selector_all(
            "div.sc_paging a",
            "els => els.map(e => e.innerText.trim()).filter(t => /^\\d+$/.test(t)).map(Number)",
        )
        if page_nums:
            max_page = max(page_nums)
    except Exception:
        pass

    for pg in range(1, max_page + 1):
        print(f"   📄 Listing page {pg}/{max_page} …")
        if pg > 1:
            try:
                await page.goto(f"{url}&page={pg}", wait_until="domcontentloaded", timeout=60_000)
            except Exception as e:
                print(f"   ⚠️  Page {pg} navigation failed: {e}")
                break
            await asyncio.sleep(1.5)

        tile_count = await _scroll_until_stable(page)
        if tile_count == 0:
            print(f"   ⚠️  Page {pg}: 0 product tiles found (JS selector check).")
            await _dump_listing_debug(page, keyword, pg)
            continue

        html = await page.content()
        soup = _make_soup(html)
        product_names = soup.find_all("p", class_="product-name")

        page_count = 0
        for name_tag in product_names:
            # Konvy's actual DOM nesting may not put the link on the direct
            # parent <div> — walk up a few ancestor levels looking for an
            # <a href> so a slightly different wrapper structure than the
            # source notebook assumed doesn't silently yield zero rows.
            link_tag = None
            img_tag = None
            ancestor = name_tag
            for _ in range(4):
                ancestor = ancestor.find_parent(["div", "li", "a"])
                if not ancestor:
                    break
                link_tag = (
                    ancestor if ancestor.name == "a" and ancestor.has_attr("href")
                    else ancestor.find("a", href=True)
                )
                img_tag = ancestor.find("img")
                if link_tag:
                    break

            # Konvy's product URLs are SEO slugs ending in "-<id>.html"
            # (e.g. ".../shokubutsu-monogatari-shower-cream-...-121077.html")
            # — the old "/products/" check was inherited from the source
            # notebook and doesn't match this at all, so it silently
            # rejected every single product link, however correctly the
            # ancestor walk above found it. Confirmed against a real
            # listing-page dump (konvy/log/listing_debug_*.html).
            href_candidate = link_tag.get("href", "") if link_tag else ""
            if not link_tag or not re.search(r"-\d+\.html", href_candidate):
                continue
            href = link_tag["href"]
            full_link = href if href.startswith("http") else f"https:{href}"
            img_url = (img_tag.get("original") or img_tag.get("src") or "") if img_tag else ""

            collected.append({
                "product_name_listing": name_tag.get_text(strip=True),
                "product_url": full_link,
                "image_url": img_url,
                "keyword_searched": keyword,
            })
            page_count += 1

        print(f"   ✅ Page {pg}: {page_count} product(s) ({len(collected)} total so far).")

        # Tiles were detected (tile_count > 0) but link/href extraction still
        # came back empty — the DOM nesting assumption doesn't match Konvy's
        # current markup. Dump the real HTML so the actual structure can be
        # inspected instead of guessing at another selector blind.
        if page_count == 0:
            print(f"   ⚠️  Page {pg}: tiles found but 0 could be mapped to a product URL.")
            await _dump_listing_debug(page, keyword, pg)

    seen_urls: set = set()
    deduped: List[dict] = []
    for item in collected:
        if item["product_url"] not in seen_urls:
            seen_urls.add(item["product_url"])
            deduped.append(item)
    return deduped, cookie_dismissed


# ════════════════════════════════════════════════════════════════
# Low-level: brand/shop listing page (menu action 2 — full brand
# catalogue, e.g. https://www.konvy.com/brand/srichand/)
# ════════════════════════════════════════════════════════════════
def _brand_from_brand_url(url: str) -> str:
    """
    Konvy brand/shop listing pages are "/brand/{brand-slug}/..." — NOT
    the same shape as product URLs ("/{brand-slug}/{product}-{id}.html"),
    so plain `_brand_from_url` would misread the literal "brand" path
    segment itself as the brand name. Use the segment *after* "brand/"
    instead, and only fall back to the generic product-URL logic if the
    "/brand/" prefix isn't present for some reason.
    """
    try:
        path = urlparse(url).path.strip("/")
        segments = path.split("/") if path else []
        if segments and segments[0].lower() == "brand" and len(segments) > 1:
            slug = segments[1]
        else:
            slug = segments[0] if segments else ""
        return " ".join(w.capitalize() for w in slug.split("-")) if slug else ""
    except Exception:
        return ""


def _brand_page_url(base_url: str, page_num: int) -> str:
    """
    Konvy's brand pages paginate as "<brand_url>?page=<n>" (confirmed
    against the real pagination block: href="/brand/srichand/?page=2").
    base_url may or may not already carry a query string (e.g. a
    pre-filtered "?is_promotion=1" link), so pick the right separator.
    """
    if page_num <= 1:
        return base_url
    sep = "&" if "?" in base_url else "?"
    return f"{base_url}{sep}page={page_num}"


def _parse_brand_tile(li, brand_label: str) -> Optional[dict]:
    """
    Parse a single <li> product tile from a brand/shop listing page.

    Unlike the keyword-search listing (which only has name/image/link),
    brand tiles already embed price, discount %, rating, and the
    product's internal id right in the HTML — the same "everything's
    already on the listing card" shape Shopee's shop-products scraper
    gets from its intercepted API. That data is kept here as
    `listing_*` fields (fast, no page-load needed) and is only used as
    a fallback if the later per-product detail scrape fails to find a
    value of its own.
    """
    name_tag = li.find("p", class_="product-name")
    if not name_tag:
        return None

    link_tag = li.find("a", href=True, target="_blank") or li.find("a", href=True)
    href = link_tag.get("href", "") if link_tag else ""
    if not link_tag or not re.search(r"-\d+\.html", href):
        return None
    if href.startswith("http"):
        full_link = href
    elif href.startswith("/"):
        full_link = f"https://www.konvy.com{href}"
    else:
        full_link = f"https:{href}"

    img_tag = li.find("img")
    img_url = (img_tag.get("original") or img_tag.get("src") or "") if img_tag else ""

    # product_id: prefer the "Add to cart" button's v="<id>" attribute
    # (a clean, unambiguous data attribute) — fall back to the trailing
    # "-<id>.html" in the product URL if that button isn't present.
    product_id = ""
    cart_a = li.select_one("div.add-ToCart a[v]")
    if cart_a:
        product_id = cart_a.get("v", "").strip()
    if not product_id:
        m = re.search(r"-(\d+)\.html", href)
        if m:
            product_id = m.group(1)

    sale_price = ""
    price_el = li.select_one(".teamPrice span.ky-v-baseline") or li.select_one(".teamPrice .ky-fw-500")
    if price_el:
        sale_price = price_el.get_text(strip=True)

    discount_percent = ""
    disc_el = li.select_one(".teamPrice span.ky-text-primary")
    if disc_el:
        discount_percent = disc_el.get_text(strip=True)

    # Original (pre-discount) price isn't rendered on the listing card
    # itself (no strikethrough there — that only appears on the detail
    # page) so back-compute it from price + discount % when both are
    # available; otherwise leave blank rather than guess.
    original_price = ""
    try:
        if sale_price and discount_percent:
            pct = float(re.sub(r"[^\d.]", "", discount_percent))
            price_val = float(re.sub(r"[^\d.]", "", sale_price))
            if 0 < pct < 100:
                original_price = str(round(price_val / (1 - pct / 100), 2))
    except Exception:
        pass

    rating_score = ""
    review_el = li.find("p", class_="product-Reviews")
    if review_el:
        m = re.search(r"([\d.]+)\s*/\s*([\d.]+)", review_el.get_text(" ", strip=True))
        if m:
            rating_score = m.group(1)

    return {
        "product_name_listing": name_tag.get_text(strip=True),
        "product_url": full_link,
        "image_url": img_url,
        "brand": brand_label,
        "keyword_searched": brand_label,
        "listing_product_id": product_id,
        "listing_sale_price": sale_price,
        "listing_original_price": original_price,
        "listing_discount_percent": discount_percent,
        "listing_rating_score": rating_score,
    }


async def _collect_links_from_brand_url(page, brand_url: str, cookie_dismissed: bool = False) -> tuple:
    """
    Navigate to a Konvy brand/shop listing page (e.g.
    "https://www.konvy.com/brand/srichand/"), paginate through every
    page, and return (list of tile dicts from `_parse_brand_tile`,
    cookie_dismissed). Mirrors `_collect_links_from_url` but targets a
    brand URL directly instead of the title-search endpoint.
    """
    collected: List[dict] = []
    brand_label = _brand_from_brand_url(brand_url)

    await page.goto(brand_url, wait_until="domcontentloaded", timeout=60_000)
    await page.wait_for_selector("body", timeout=15_000)

    if not cookie_dismissed:
        await _accept_cookie(page)
        cookie_dismissed = True

    await asyncio.sleep(2)

    max_page = 1
    try:
        page_nums = await page.eval_on_selector_all(
            "div.sc_paging a",
            "els => els.map(e => e.innerText.trim()).filter(t => /^\\d+$/.test(t)).map(Number)",
        )
        if page_nums:
            max_page = max(page_nums)
    except Exception:
        pass

    for pg in range(1, max_page + 1):
        print(f"   📄 Brand listing page {pg}/{max_page} …")
        if pg > 1:
            try:
                await page.goto(_brand_page_url(brand_url, pg), wait_until="domcontentloaded", timeout=60_000)
            except Exception as e:
                print(f"   ⚠️  Page {pg} navigation failed: {e}")
                break
            await asyncio.sleep(1.5)

        tile_count = await _scroll_until_stable(page)
        if tile_count == 0:
            print(f"   ⚠️  Page {pg}: 0 product tiles found (JS selector check).")
            await _dump_listing_debug(page, brand_label or "brand", pg)
            continue

        html = await page.content()
        soup = _make_soup(html)

        # Scope strictly to the single "div.product-module" catalogue
        # grid — confirmed against a real brand-page dump there's only
        # one such container (no separate "you may also like" block
        # that could otherwise leak unrelated products into the count).
        product_lis = soup.select("div.product-module ul.lise-row4 > li")
        if not product_lis:
            product_lis = [
                tag.find_parent("li") for tag in soup.find_all("p", class_="product-name")
            ]
            product_lis = [li for li in product_lis if li]

        page_count = 0
        for li in product_lis:
            item = _parse_brand_tile(li, brand_label)
            if item:
                collected.append(item)
                page_count += 1

        print(f"   ✅ Page {pg}: {page_count} product(s) ({len(collected)} total so far).")
        if tile_count > 0 and page_count == 0:
            print(f"   ⚠️  Page {pg}: tiles found but 0 could be parsed as products.")
            await _dump_listing_debug(page, brand_label or "brand", pg)

    seen_urls: set = set()
    deduped: List[dict] = []
    for item in collected:
        if item["product_url"] not in seen_urls:
            seen_urls.add(item["product_url"])
            deduped.append(item)
    return deduped, cookie_dismissed


def _parse_event_params(html: str) -> dict:
    """
    Every Konvy product page embeds a clean analytics tracking object —
    `event_params = {...}; kys.viewProduct(event_params);` — with
    brand_name, a 3-level category hierarchy, and live stock count, all as
    valid JSON. Far more reliable than scraping the equivalent UI elements
    (the visible brand/category text isn't always present, but this
    tracking snippet is templated onto every product page regardless).
    """
    m = re.search(r"event_params\s*=\s*(\{.*?\});", html)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except Exception:
        return {}


def _brand_from_url(url: str) -> str:
    """
    Konvy's product URLs are /{brand-slug}/{product-slug}-{id}.html — the
    first path segment is the brand, hyphen-slugified (e.g.
    "shokubutsu-monogatari", "benice").
    """
    try:
        path = urlparse(url).path.strip("/")
        first_segment = path.split("/")[0] if path else ""
        return " ".join(w.capitalize() for w in first_segment.split("-")) if first_segment else ""
    except Exception:
        return ""


# ════════════════════════════════════════════════════════════════
# Low-level: scrape one product detail page
# ════════════════════════════════════════════════════════════════
async def _scrape_product_detail(page, item: dict) -> Optional[dict]:
    """
    Navigate to item['product_url'] and extract product_name, brand,
    product_id, price, and any other attribute-box fields.

    *item* may just be {"product_url": url} (standalone re-scrape) or the
    richer dict returned by `_collect_links_from_url` (listing name/image
    used as fallbacks when the detail page's own fields come back empty).
    """
    url = item.get("product_url", "")
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        await page.wait_for_selector("body", timeout=15_000)
        await asyncio.sleep(1.5)
        await _accept_cookie(page)

        html = await page.content()
        soup = _make_soup(html)

        # Prefer the name already scraped from the listing page's
        # <p class="product-name"> tag -- it's the clean, full string.
        # Only fall back to the <title> tag if that's missing, and when
        # we do, split on the LAST " - " (site-name separator, with
        # spaces) rather than every bare "-", since product names
        # themselves can contain hyphens (e.g. "3-In-1").
        product_name = item.get("product_name_listing", "")
        if not product_name and soup.title and soup.title.text:
            product_name = soup.title.text.rsplit(" - ", 1)[0].strip()

        price_el = soup.select_one(".pro-top-con-price .ky-fw-500, .ky-fw-500")
        sale_price = price_el.get_text(strip=True) if price_el else ""

        # Original (pre-discount) price is the struck-through <span>; the
        # discount percentage is its sibling in the same wrapping <p>.
        original_price = ""
        discount_percent = ""
        strike_el = soup.select_one('span[style*="line-through"]')
        if strike_el:
            original_price = strike_el.get_text(strip=True)
            parent_p = strike_el.find_parent("p")
            if parent_p:
                pct_el = parent_p.find("span", class_="ky-fw-b")
                if pct_el:
                    discount_percent = pct_el.get_text(strip=True)

        event_params = _parse_event_params(html)
        stock = str(event_params.get("stock", "")) if event_params.get("stock") not in (None, "") else ""
        category = event_params.get("first_category_name", "")
        sub_category = event_params.get("second_category_name", "")
        leaf_category = event_params.get("third_category_name", "")

        # The purchase-count badge ("<N> สั่งแล้ว" / "<N> Bought") lives in
        # span.pro_dotteh_Bought — easy to miss because it sits inside a
        # div.soldStatus wrapper alongside actual "sold out" stock-status
        # text, so a plain substring search for "sold" surfaces the wrong
        # element first. Named `sold` here (not `bought_count`) to match
        # the column name Watsons/Shopee use for the same purchase-volume
        # signal, so downstream cross-platform analysis can join on it.
        sold = ""
        sold_el = soup.select_one("span.pro_dotteh_Bought")
        if sold_el:
            sold = sold_el.get_text(strip=True)

        review_count = ""
        review_el = soup.select_one("p.review_hover span, .review_hover span")
        if review_el:
            review_count = review_el.get_text(strip=True)

        rating_score = ""
        grade_lt = soup.select_one("div.pro-detail-right-grade_lt")
        if grade_lt:
            score_el = grade_lt.find("span", class_="fl")
            if score_el:
                rating_score = score_el.get_text(strip=True)

        brand = ""
        product_id = ""
        other_attrs: dict = {}

        attr_box = soup.find("div", class_="attribute-box")
        if attr_box:
            for li in attr_box.find_all("li"):
                label_el = li.find("span", class_="left")
                value_el = li.find("span", class_="sub_attribute") or li.find("a")
                if not (label_el and value_el):
                    continue
                label = label_el.get_text(strip=True)
                # Konvy joins multi-value attributes (e.g. several concern
                # tags) as sibling <a> tags separated by literal ",  " text
                # nodes — get_text() picks up a stray trailing comma from
                # the last one, so strip it rather than losing the
                # meaningful commas *between* genuinely separate values.
                value = value_el.get_text(strip=True).strip(", ").strip()
                label_key = label.lower().rstrip(":").strip()
                if label_key in _PRODUCT_ID_LABELS:
                    product_id = value
                elif label_key in _BRAND_LABELS:
                    brand = value
                elif label and value:
                    other_attrs[label] = value

        if not brand:
            # No explicit brand field on this product's attribute box —
            # common when searching by category keyword rather than brand
            # name. event_params.brand_name is the most reliable fallback
            # (it's a clean tracking value, not scraped UI text); the URL
            # slug and search keyword are progressively weaker fallbacks
            # for the rare case event_params itself isn't present.
            brand = event_params.get("brand_name", "") or _brand_from_url(url) or item.get("keyword_searched", "")

        if not product_id:
            product_id = str(event_params.get("product_id", "") or "")

        # "DESCRIPTION" (Product ID / origin / size, etc.) is the
        # attribute-box already parsed above into other_attributes.
        # "Details", "BRAND", and "Usage" are separate sections further
        # down the same detail page and were previously dropped entirely.
        description = _extract_detail_section(soup, "Details")
        brand_description = _extract_detail_section(soup, "BRAND")
        usage = _extract_detail_section(soup, "Usage")

        return {
            "scraped_date": _scraped_date(),
            "product_name": product_name,
            "brand": brand,
            "product_id": product_id,
            "sale_price": sale_price,
            "original_price": original_price,
            "discount_percent": discount_percent,
            "stock": stock,
            "category": category,
            "sub_category": sub_category,
            "leaf_category": leaf_category,
            "sold": sold,
            "review_count": review_count,
            "rating_score": rating_score,
            "image_url": item.get("image_url", ""),
            "product_url": url,
            "keyword_searched": item.get("keyword_searched", ""),
            "other_attributes": json.dumps(other_attrs, ensure_ascii=False),
            "description": description,
            "brand_description": brand_description,
            "usage": usage,
            "source": "Konvy",
            "collected_at": _collected_at(),
        }
    except Exception as e:
        print(f"   ❌ Error scraping detail {url}: {e}")
        return None


# ════════════════════════════════════════════════════════════════
# Public API: Search / Detail
# ════════════════════════════════════════════════════════════════
async def run_search_keyword(keywords: List[str]) -> pd.DataFrame:
    """
    Search Konvy by brand/keyword (Konvy's listing is a title search, so
    "keyword" here is typically a brand name) and scrape full product
    detail (brand, price, product_id, image, …) for every listing found —
    one call, one merged dataframe, matching the Shopee/Lazada/Watsons
    listing behaviour.

    Returns
    -------
    pd.DataFrame — one row per product, detail columns + `keyword_searched`.
    """
    all_rows: List[dict] = (
        _load_backup("temp_konvy_search", DETAIL_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n🔍 Konvy — Search by brand/keyword  ({len(keywords)} keyword(s))")
    context, page = await _create_browser_context(block_images=False)
    cookie_dismissed = False

    async with context:
        for kw in keywords:
            print(f"\n🔑 Keyword: '{kw}'  →  {LISTING_BASE}?title={quote(kw)}")

            links, cookie_dismissed = await _collect_links_from_url(page, kw, cookie_dismissed)

            if not links:
                print(f"   ⚠️  No products found for '{kw}'.")
                continue

            print(f"   ✅ {len(links)} product link(s) collected — fetching detail for each…")

            for i, item in enumerate(links, 1):
                url = item["product_url"]
                if url in seen_urls:
                    print(f"   ⏭️  [{i}/{len(links)}] Already collected — skip.")
                    continue

                print(f"   ⏳ [{kw}] {i}/{len(links)} → {url}")
                try:
                    row = await asyncio.wait_for(
                        _scrape_product_detail(page, item), timeout=PRODUCT_DETAIL_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    print(f"      ⏱️  Timed out after {PRODUCT_DETAIL_TIMEOUT}s — skipping.")
                    row = None

                if row:
                    all_rows.append(row)
                    seen_urls.add(url)

                    if len(all_rows) % CHECKPOINT_EVERY_PRODUCTS == 0:
                        _save_checkpoint(all_rows, "temp_konvy_search", DETAIL_DEDUPE_COLS, "auto")

                await _human_delay()

    _save_checkpoint(all_rows, "temp_konvy_search", DETAIL_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "konvy_search_list", ["product_url"])


async def run_brand_url(brand_urls: List[str]) -> pd.DataFrame:
    """
    Scrape every product listed on one or more Konvy brand/shop pages
    (menu action 2 — the Konvy equivalent of Shopee/Lazada "shop
    products" or Watsons "brand products").

    Example brand_urls entry: "https://www.konvy.com/brand/srichand/"

    For each brand URL this:
      1. Paginates the full catalogue (`_collect_links_from_brand_url`),
         reading price/discount/rating/product_id straight off each
         listing tile (fast — no page load per product needed for
         these).
      2. Visits every product's own detail page (`_scrape_product_detail`,
         same helper `run_search_keyword` uses) to fill in the fields
         that only live there — stock, category, sold count, review
         count, attribute-box brand/other_attributes, and the precise
         sale/original price/discount — with the listing-tile values
         kept only as a fallback if a detail-page field comes back empty.

    Returns
    -------
    pd.DataFrame — one row per product, same schema as
    `run_search_keyword` / `run_product_detail`, plus `brand` set from
    the brand URL's slug.
    """
    all_rows: List[dict] = (
        _load_backup("temp_konvy_brand", BRAND_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n🛍️  Konvy — Brand/Shop Products  ({len(brand_urls)} brand URL(s))")
    context, page = await _create_browser_context(block_images=False)
    cookie_dismissed = False

    async with context:
        for b_idx, brand_url in enumerate(brand_urls, 1):
            brand_label = _brand_from_brand_url(brand_url) or brand_url
            print(f"\n🔖 [{b_idx}/{len(brand_urls)}] Brand: '{brand_label}'  →  {brand_url}")

            try:
                links, cookie_dismissed = await _collect_links_from_brand_url(
                    page, brand_url, cookie_dismissed
                )
            except Exception as e:
                print(f"   ❌ Error collecting brand listing '{brand_url}': {e}")
                continue

            if not links:
                print(f"   ⚠️  No products found for brand '{brand_label}'.")
                continue

            print(f"   ✅ {len(links)} product link(s) collected — fetching detail for each…")

            for i, item in enumerate(links, 1):
                url = item["product_url"]
                if url in seen_urls:
                    print(f"   ⏭️  [{i}/{len(links)}] Already collected — skip.")
                    continue

                print(f"   ⏳ [{brand_label}] {i}/{len(links)} → {url}")
                try:
                    row = await asyncio.wait_for(
                        _scrape_product_detail(page, item), timeout=PRODUCT_DETAIL_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    print(f"      ⏱️  Timed out after {PRODUCT_DETAIL_TIMEOUT}s — skipping.")
                    row = None

                if row:
                    # Fall back to the listing-tile values only where the
                    # detail-page scrape itself came back empty.
                    if not row.get("sale_price"):
                        row["sale_price"] = item.get("listing_sale_price", "")
                    if not row.get("original_price"):
                        row["original_price"] = item.get("listing_original_price", "")
                    if not row.get("discount_percent"):
                        row["discount_percent"] = item.get("listing_discount_percent", "")
                    if not row.get("rating_score"):
                        row["rating_score"] = item.get("listing_rating_score", "")
                    if not row.get("product_id"):
                        row["product_id"] = item.get("listing_product_id", "")

                    all_rows.append(row)
                    seen_urls.add(url)

                    if len(all_rows) % CHECKPOINT_EVERY_PRODUCTS == 0:
                        _save_checkpoint(all_rows, "temp_konvy_brand", BRAND_DEDUPE_COLS, "auto")

                await _human_delay()

    _save_checkpoint(all_rows, "temp_konvy_brand", BRAND_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "konvy_brand_products", ["product_url"])


async def run_product_detail(
    product_urls: Optional[List[str]] = None,
    df_product: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Scrape detail pages for an explicit list of Konvy product URLs
    (standalone re-scrape entry point — e.g. re-running after a failure,
    or feeding in URLs collected elsewhere).
    """
    if product_urls is None:
        product_urls = []
    if df_product is not None and not df_product.empty and "product_url" in df_product.columns:
        extra = df_product["product_url"].dropna().unique().tolist()
        product_urls = list(dict.fromkeys(product_urls + extra))

    if not product_urls:
        print("❌ run_product_detail: no URLs provided.")
        return pd.DataFrame()

    all_rows: List[dict] = (
        _load_backup("temp_konvy_detail", DETAIL_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n📝 Konvy — Product Detail  ({len(product_urls)} URL(s))")
    context, page = await _create_browser_context(block_images=False)

    async with context:
        for i, url in enumerate(product_urls, 1):
            if url in seen_urls:
                print(f"   ⏭️  [{i}/{len(product_urls)}] Already collected — skip.")
                continue

            print(f"   ⏳ {i}/{len(product_urls)} → {url}")
            try:
                row = await asyncio.wait_for(
                    _scrape_product_detail(page, {"product_url": url}), timeout=PRODUCT_DETAIL_TIMEOUT
                )
            except asyncio.TimeoutError:
                print(f"      ⏱️  Timed out after {PRODUCT_DETAIL_TIMEOUT}s — skipping.")
                row = None

            if row:
                all_rows.append(row)
                seen_urls.add(url)

                if len(all_rows) % CHECKPOINT_EVERY_PRODUCTS == 0:
                    _save_checkpoint(all_rows, "temp_konvy_detail", DETAIL_DEDUPE_COLS, "auto")

            await _human_delay()

    _save_checkpoint(all_rows, "temp_konvy_detail", DETAIL_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "konvy_detail", ["product_url"])


# ════════════════════════════════════════════════════════════════
# Public API: Product Reviews  (JSON API — no browser needed)
# ════════════════════════════════════════════════════════════════
def _product_id_from_url(url: str) -> str:
    """
    Derive the numeric Konvy product id from a product page URL.

    Konvy product URLs are usually SEO slugs ending in "-<id>.html".
    If the id cannot be extracted from the URL alone, fetch the product
    page and try to read the id from structured data or inline script.
    """
    url = (url or "").strip()
    if not url:
        return ""

    m = re.search(r"-(\d+)\.html?(?:[?#].*)?$", url)
    if m:
        return m.group(1)
    m = re.search(r"-(\d+)(?:\.[A-Za-z]{0,5})?(?:[?#].*)?$", url)
    if m:
        return m.group(1)

    return _product_id_from_product_page(url)


def _product_id_from_product_page(url: str) -> str:
    """
    Fetch a Konvy product page and extract the numeric id from page HTML
    when the URL slug does not contain it directly.
    """
    if not url:
        return ""

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": random.choice(_REVIEW_USER_AGENTS),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Referer": "https://www.konvy.com/",
            },
            timeout=15,
        )
        response.raise_for_status()
    except Exception:
        return ""

    html = response.text

    for pattern in [
        r'"team_id"\s*:\s*"?(\d+)"?',
        r'"product_id"\s*:\s*"?(\d+)"?',
        r'"sku"\s*:\s*"?(\d+)"?',
        r'itemprop="sku"\s*content="(\d+)"',
    ]:
        match = re.search(pattern, html)
        if match:
            return match.group(1)

    try:
        soup = _make_soup(html)
        for script in soup.find_all("script", type="application/ld+json"):
            if not script.string:
                continue
            try:
                payload = json.loads(script.string)
            except Exception:
                continue
            if isinstance(payload, dict):
                sku = payload.get("sku")
                if sku and str(sku).isdigit():
                    return str(sku)
            elif isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        sku = item.get("sku")
                        if sku and str(sku).isdigit():
                            return str(sku)
    except Exception:
        pass

    return ""


async def _fetch_comments_page(page, product_id: str, page_num: int) -> dict:
    url = (
        "https://www.konvy.com/team/ajax_comment.php"
        f"?action=comment_show_json_new&page={page_num}&team_id={product_id}"
        "&ctype=default&score=0&onlyhaveimg=0&imgbtnclicked=0"
    )
    # NOTE: this used to be `page.goto(url)` + `response.text()`. That
    # navigates the actual page to a raw JSON endpoint, and Chrome/CDP will
    # sometimes finish the navigation and discard the response's network
    # buffer before `response.text()` gets a chance to read it — that's what
    # "Protocol error (Network.getResponseBody): No resource with given
    # identifier found" means. It's not a real network failure, so retrying
    # the same page.goto() call tends to fail the same way. Using the
    # browser context's request API instead makes a plain HTTP request that
    # still shares the context's cookies/fingerprint (same intent as before)
    # without navigating the page or touching CDP's per-navigation resource
    # cache, so this class of error can't happen.
    response = await page.context.request.get(
        url,
        timeout=60_000,
        headers={"X-Requested-With": "XMLHttpRequest", "Referer": "https://www.konvy.com/"},
    )
    if response is None:
        raise RuntimeError("No response received from Konvy review endpoint.")
    if response.status != 200:
        raise RuntimeError(f"Unexpected status {response.status}")
    text = await response.text()
    if not text.strip() or text.lstrip().startswith("<"):
        raise RuntimeError("Konvy review endpoint returned HTML/WAF block instead of JSON.")
    try:
        return json.loads(text)
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON response from Konvy review endpoint: {exc}") from exc


# Candidate keys the "option" (purchased variant, e.g. shade/size) might
# be filed under in the ajax_comment.php JSON — the exact key hasn't been
# confirmed against a live response, so try the plausible names and fall
# back to a raw-payload dump (see _dump_review_debug) rather than silently
# returning blanks for every row.
_OPTION_KEYS = ("option", "option_name", "sku_name", "spec", "attr", "attribute", "team_option")

_REVIEW_DEBUG_DUMPED = False


def _dump_review_debug(product_id: str, raw: dict) -> None:
    """
    One-shot debug dump of a raw ajax_comment.php comment object, so that
    if `_OPTION_KEYS` doesn't match this site's actual field name, the
    real key can be read off this file and added to `_OPTION_KEYS` instead
    of guessing blind. Mirrors `_dump_listing_debug`'s philosophy.
    """
    global _REVIEW_DEBUG_DUMPED
    if _REVIEW_DEBUG_DUMPED:
        return
    _REVIEW_DEBUG_DUMPED = True
    ts = _make_timestamp()
    path = Path(LOG_DIR) / f"review_debug_{product_id}_{ts}.json"
    try:
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   🧪 [DEBUG] Raw comment payload dumped → {path} "
              f"(inspect to confirm the 'option' field name)")
    except Exception as e:
        print(f"   ⚠️  [DEBUG] Could not save review debug dump: {e}")


def _extract_option(c: dict) -> str:
    for key in _OPTION_KEYS:
        val = c.get(key)
        if val not in (None, ""):
            return str(val)
    return ""


# NOTE: `_product_id_from_url` and its imports (asyncio, re, json, requests, pandas,
# typing, datetime, bs4) used to be re-declared here as a second copy. Since Python
# just keeps the last definition seen at module load, that duplicate — which lacked
# the `_product_id_from_product_page()` fallback the original (line ~1163) has for
# URLs without a trailing "-<id>.html" — was silently shadowing the real one on every
# import. Removed; the original definition above is now the only one in effect, and
# all of these modules are already imported once at the top of the file.

def _parse_konvy_date(raw_date: str) -> str:
    """
    Converts Konvy's relative dates (e.g., '10 วันก่อน', '2025.12.17') 
    into standard 'YYYY-MM-DD' format.
    """
    raw_date = str(raw_date).strip()
    if not raw_date:
        return ""
        
    # 1. Handle exact dotted dates (e.g., 2025.12.17 -> 2025-12-17)
    if re.match(r"^\d{4}\.\d{2}\.\d{2}$", raw_date):
        return raw_date.replace(".", "-")
        
    # 2. Handle already correct formats (e.g., 2025-12-17)
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
        return raw_date.split(" ")[0]
        
    tz_thai = timezone(timedelta(hours=7))
    now = datetime.now(tz_thai)
    
    # 3. Handle zero-day relative terms
    if "วันนี้" in raw_date or "ชั่วโมง" in raw_date or "นาที" in raw_date:
        return now.strftime("%Y-%m-%d")
    if "เมื่อวาน" in raw_date:
        return (now - timedelta(days=1)).strftime("%Y-%m-%d")
        
    # 4. Handle numbered relative terms (Days, Months, Years)
    m = re.search(r"(\d+)", raw_date)
    if m:
        amount = int(m.group(1))
        if "วัน" in raw_date:  # Days ago
            return (now - timedelta(days=amount)).strftime("%Y-%m-%d")
        elif "เดือน" in raw_date:  # Months ago (approximated as 30 days)
            return (now - timedelta(days=amount * 30)).strftime("%Y-%m-%d")
        elif "ปี" in raw_date:  # Years ago
            return (now - timedelta(days=amount * 365)).strftime("%Y-%m-%d")
            
    # Fallback in case of an unknown format
    return raw_date


async def run_product_review(
    product_urls: Optional[List[str]] = None,
    df_product: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Scrapes customer reviews from Konvy product URLs using the internal JSON API.
    This method is faster, more reliable, and parses clean, exact dates.
    """
    if product_urls is None:
        product_urls = []
        
    # If a dataframe was passed from a previous step, extract its URLs as well
    if df_product is not None and not df_product.empty and "product_url" in df_product.columns:
        extra = df_product["product_url"].dropna().unique().tolist()
        product_urls = list(dict.fromkeys(product_urls + extra))

    if not product_urls:
        print("❌ run_product_review: no URLs provided.")
        return pd.DataFrame()

    # Konvy's review scraper previously never loaded any prior backup and
    # had no per-review dedup set at all — every run started from an empty
    # list and re-walked every page of every product from scratch, even
    # products that were already fully scraped. _save_checkpoint's
    # drop_duplicates(subset=REVIEW_DEDUPE_COLS) only cleaned up the
    # resulting CSV after the fact; it did nothing to stop the redundant
    # scraping itself.
    all_reviews = (
        _load_backup("temp_konvy_reviews", REVIEW_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_review_ids = {str(r.get("review_id", "")) for r in all_reviews if r.get("review_id")}
    # product_urls fully paginated (reached the end of comments) in a
    # previous run — skip these entirely instead of re-opening the product
    # page and re-walking every review page from page 1.
    done_urls = _load_done_keys("temp_konvy_reviews") if RESUME_FROM_BACKUP else set()

    print(f"\n💬 Konvy — Product Reviews (API Mode) ({len(product_urls)} URL(s))")
    
    # We still use the browser context so the API request inherits human-like cookies/fingerprints.
    # IMPORTANT: `context.request.get()` does not run any JS and does not visit the site on its
    # own — it only *reuses whatever cookies the context already has*. If the page never actually
    # navigates to konvy.com first, the context has zero Konvy cookies, so the WAF sees a bare,
    # session-less request and returns its HTML challenge page instead of JSON (this is why every
    # single product was failing on page 1 with "HTML/WAF block"). Navigating to the real product
    # page before hitting the ajax endpoint gives the context real session/anti-bot cookies to
    # attach to the follow-up request.
    context, page = await _create_browser_context(block_images=True)
    
    async with context:
        for url in product_urls:
            product_id = _product_id_from_url(url)
            
            if not product_id:
                print(f"⚠️ Could not extract product ID from URL (skipping): {url}")
                continue

            if url in done_urls:
                print(f"\n⏭️  Already fully scraped in a previous run — skip. | URL: {url}")
                continue

            print(f"\n⏳ Scraping Reviews for Product ID: {product_id} | URL: {url}")

            # Establish a real browser session against Konvy before calling the ajax API,
            # so the request carries valid cookies instead of tripping the WAF.
            try:
                await page.goto(url, wait_until="load", timeout=30_000)
                await _accept_cookie(page)
                await _human_delay()
                # Let the CDP session settle after navigation. Firing context.request.get()
                # immediately after goto() can race Chrome's Network domain — the browser is
                # still tearing down resource buffers from the navigation when the ajax
                # response arrives, so CDP can't find a buffer to hand back and raises
                # "Protocol error (Network.getResponseBody): No resource with given
                # identifier found" even though the HTTP request itself succeeded. A short
                # pause here is cheaper than losing the whole product to a phantom error.
                await asyncio.sleep(0.8)
            except Exception as e:
                print(f"   ⚠️ Could not load product page to establish session: {e}")

            page_num = 1
            retry_done = False
            # Distinguishes "walked every page until the API returned an
            # empty array" (genuine end-of-reviews) from "gave up after a
            # request error". Only the former should mark the URL done —
            # otherwise a transient failure on page 3 would wrongly cause
            # this product to be skipped forever on future resumes.
            reached_end = False
            while True:
                try:
                    # Using the built-in helper from cloak_konvy.py to call the JSON API
                    data = await _fetch_comments_page(page, product_id, page_num)
                except Exception as e:
                    # Both a WAF/HTML block and the CDP "No resource with given identifier
                    # found" protocol error are transient session/timing issues — reload the
                    # product page once, give CDP a moment to settle, and retry this same
                    # page before giving up on the product.
                    is_waf = "WAF" in str(e)
                    is_cdp_glitch = "getResponseBody" in str(e) or "No resource with given identifier" in str(e)
                    if (is_waf or is_cdp_glitch) and not retry_done:
                        retry_done = True
                        print(f"   ⚠️ Transient error on page {page_num}, refreshing session and retrying once: {e}")
                        try:
                            await page.goto(url, wait_until="load", timeout=30_000)
                            await _accept_cookie(page)
                            await _human_delay()
                            await asyncio.sleep(0.8)
                            data = await _fetch_comments_page(page, product_id, page_num)
                        except Exception as e2:
                            print(f"   ⚠️ Request error on page {page_num}: {e2}")
                            break
                    else:
                        print(f"   ⚠️ Request error on page {page_num}: {e}")
                        break

                comments = data.get("comments") or []
                
                # Break the loop if the API returns an empty array
                if not comments:
                    if page_num == 1:
                        print("   ⚠️ No reviews found.")
                    reached_end = True
                    break

                new_count = 0
                for c in comments:
                    review_id = str(c.get("id", ""))
                    if review_id and review_id in seen_review_ids:
                        continue

                    # Parse variant and format the date
                    option = _extract_option(c)
                    team = c.get("team") or {}
                    
                    raw_date = c.get("create_time", "")
                    clean_date = _parse_konvy_date(raw_date)
                    
                    all_reviews.append({
                        "comment_date": clean_date,
                        "option": str(option),
                        "comment": c.get("content", ""),
                        "product_url": url,
                        "product_name": team.get("product", ""),
                        "rating_star": c.get("score", ""),
                        "source": "Konvy",
                        "collected_at": _collected_at(),
                        "product_id": str(product_id),
                        "review_id": review_id
                    })
                    if review_id:
                        seen_review_ids.add(review_id)
                    new_count += 1
                    
                print(f"   ✅ Page {page_num}: +{new_count} review(s) scraped from API.")
                page_num += 1
                
                # Auto-save backup every CHECKPOINT_EVERY_PRODUCTS pages
                if page_num % CHECKPOINT_EVERY_PRODUCTS == 0:
                    _save_checkpoint(all_reviews, "temp_konvy_reviews", REVIEW_DEDUPE_COLS, "auto")

                # Polite delay between pagination API calls
                await asyncio.sleep(random.uniform(1.0, 2.0))

            if reached_end:
                done_urls.add(url)
                _save_done_keys("temp_konvy_reviews", done_urls)

    # --- FINAL FORMATTING & SAVING ---
    
    # 1. Save the raw data backup (which still includes review_id for safe checkpointing)
    _save_checkpoint(all_reviews, "temp_konvy_reviews", REVIEW_DEDUPE_COLS, "final")
    
    df = pd.DataFrame(all_reviews)
    if not df.empty:
        # 2. Deduplicate using review_id before dropping it
        if "review_id" in df.columns:
            df = df.drop_duplicates(subset=["review_id"])
            
        # 3. Filter down to only the exact columns you want
        wanted_cols = ["comment_date", "option", "comment", "product_url", "product_name", "rating_star", "source", "collected_at"]
        ordered = [c for c in wanted_cols if c in df.columns]
        df = df[ordered]
        
    # 4. Convert back to a list and save the physical files (passing None so it doesn't try to dedupe a dropped column)
    final_list = df.to_dict(orient="records") if not df.empty else []
    df = _save_final(final_list, "konvy_reviews", dedupe_cols=None)
        
    return df