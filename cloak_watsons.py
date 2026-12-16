"""
cloak_watsons.py
────────────────────────────────────────────────────────────────
Watsons Thailand scraper — mirrors cloak_shopee_AI_bot.py structure.

Key differences from the original notebook:
  • Uses CloakBrowser (Playwright) instead of plain Selenium
  • Fully async throughout  
  • Adds run_product_reviews() to scrape customer feedback
  • Checkpoint / resume pattern matches Shopee/Lazada conventions

Public entry-points:
  run_search_keyword(keywords)       → pd.DataFrame   listing rows
  run_brand_url(brand_map)           → pd.DataFrame   listing rows
  run_product_detail(product_urls)   → pd.DataFrame   detail rows
  run_product_reviews(product_urls)  → pd.DataFrame   review rows
"""

import asyncio
import json
import random
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field
from bs4 import BeautifulSoup
from cloakbrowser import launch_persistent_context_async


def _make_soup(html: str) -> BeautifulSoup:
    """
    Prefer lxml if available, but fall back to Python's built-in HTML parser.
    """
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")

# ════════════════════════════════════════════════════════════════
# Directories & Config
# ════════════════════════════════════════════════════════════════

OUTPUT_DIR = "./watsons/collected_data"
TEMP_DIR   = "./watsons/collected_data/temp"
LOG_DIR    = "./watsons/log"

REQUEST_DELAY_MIN = 1.5
REQUEST_DELAY_MAX = 4.0

CHECKPOINT_EVERY_PRODUCTS = 10
CHECKPOINT_EVERY_PAGES    = 20

RESUME_FROM_BACKUP = True

for _folder in [OUTPUT_DIR, TEMP_DIR, LOG_DIR]:
    Path(_folder).mkdir(parents=True, exist_ok=True)

print(f"📂 Output folder          : {OUTPUT_DIR}")
print(f"💾 Temp checkpoint folder : {TEMP_DIR}")

TZ_THAI = timezone(timedelta(hours=7))

DETAIL_DEDUPE_COLS = ["product_url"]
REVIEW_DEDUPE_COLS = ["product_url", "user_name", "comment_date", "comment"]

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
# Pydantic Models
# ════════════════════════════════════════════════════════════════

class ProductListingModel(BaseModel):
    product_name: str = ""
    product_url:  str = ""
    source:       str = "Watsons"
    collected_at: str = Field(
        default_factory=lambda: datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")
    )


class ProductDetailModel(BaseModel):
    scraped_date:        str = ""
    brand:               str = ""
    product_name:        str = ""
    sale_price_thb:      str = ""
    original_price_thb:  str = ""
    discount:            str = ""
    rating_stars:        int = 0
    reviews:             str = ""
    sold:                str = ""
    product_code:        str = ""
    coupons:             str = ""
    free_gift:           str = ""
    main_image:          str = ""
    registration_number: str = ""
    ingredients:         str = ""
    product_content:     str = ""
    detail_images:       str = ""   # JSON list stored as string
    category:            str = ""
    sub_category:        str = ""
    product_url:         str = ""
    keyword_searched:    str = ""
    source:              str = "Watsons"
    collected_at:        str = Field(
        default_factory=lambda: datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")
    )


class ReviewModel(BaseModel):
    product_url:  str = ""
    product_name: str = ""   # <-- Add this line
    user_name:    str = ""
    comment_date: str = ""
    rating_star:  int = 0
    comment:      str = ""
    verified:     str = ""   
    source:       str = "Watsons"
    collected_at: str = Field(
        default_factory=lambda: datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")
    )

# ════════════════════════════════════════════════════════════════
# General Helpers
# ════════════════════════════════════════════════════════════════
def _make_timestamp() -> str:
    return datetime.now(TZ_THAI).strftime("%Y%m%d_%H%M")

def _scraped_date() -> str:
    return datetime.now(TZ_THAI).strftime("%d/%m/%Y")


# ════════════════════════════════════════════════════════════════
# Standardized cross-platform Product / Comment Data schema
# (same final columns as cloak_konvy.py / cloak_shopee_AI_bot.py /
# cloak_lazada.py, so all 4 platforms' dataframes can be concatenated
# directly).
# ════════════════════════════════════════════════════════════════
PRODUCT_OUTPUT_COLS = [
    "product_name", "brand_name", "product_size", "sold_count",
    "product_url", "image_url", "sales_values", "source_platform",
    "collected_at",
]
COMMENT_OUTPUT_COLS = [
    "comment_date", "option", "comment", "product_url", "product_name",
    "rating_star", "source", "collected_at",
]

_SIZE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?\s?(?:ml|g|kg|l|oz|ลิตร|มล\.?|กรัม))", re.IGNORECASE
)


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


def _extract_product_size(product_name) -> str:
    """Watsons has no dedicated size field — pull a volume/weight token
    (e.g. '50 ml', '30g') straight out of the product name instead.

    Defensive: some scrapers emit NaN/float for missing names; coerce to
    string and treat pandas NA / None as empty.
    """
    # Treat None/NaN/empty as no size
    try:
        if product_name is None:
            return ""
        # pandas' NA / numpy.nan are floats but pd.isna handles them
        if pd.isna(product_name):
            return ""
    except Exception:
        # If pd isn't available for some reason, fall back to simple check
        if product_name != product_name:  # NaN check
            return ""

    product_name_str = str(product_name).strip()
    if not product_name_str:
        return ""

    m = _SIZE_PATTERN.search(product_name_str)
    return m.group(1).strip() if m else ""


def _finalize_product_rows(rows: list) -> list:
    """Map Watsons' raw scrape rows onto the standardized cross-platform
    product schema, computing sales_values = discount_price * sold_count.
    """
    finalized = []
    for row in rows:
        product_name = row.get("product_name", "")
        sale_price = _to_number(row.get("sale_price_thb"))
        sold_count = _to_number(row.get("sold"))
        finalized.append({
            "product_name":    product_name,
            "brand_name":      row.get("brand", ""),
            "product_size":    _extract_product_size(product_name),
            "sold_count":      sold_count,
            "product_url":     row.get("product_url", ""),
            "image_url":       row.get("main_image", ""),
            "sales_values":    round(sale_price * sold_count, 2),
            "source_platform": row.get("source", "Watsons"),
            "collected_at":    row.get("collected_at", ""),
        })
    return finalized


def _finalize_detail_rows(rows: list) -> list:
    """Like _finalize_product_rows, but for rows that already went through
    _scrape_product_detail (run_brand_url / run_product_detail).

    Those rows carry the full detail-page scrape (ingredients, registration
    number, product_content/description, category, price, rating, …) which
    downstream steps (clean_name.py's FDA_Noti scan, AI insight generation)
    depend on. Unlike _finalize_product_rows — used for the *basic* listing
    scrape, which only ever has name/url and therefore SHOULD be narrowed —
    this keeps every raw field and just adds the standardized cross-platform
    columns on top, so the saved file has both.
    """
    finalized = []
    for row in rows:
        product_name = row.get("product_name", "")
        sale_price = _to_number(row.get("sale_price_thb"))
        sold_count = _to_number(row.get("sold"))
        out = dict(row)  # keep every raw detail field
        out.update({
            "brand_name":      row.get("brand", ""),
            "product_size":    _extract_product_size(product_name),
            "sold_count":      sold_count,
            "image_url":       row.get("main_image", ""),
            "sales_values":    round(sale_price * sold_count, 2),
            "source_platform": row.get("source", "Watsons"),
        })
        finalized.append(out)
    return finalized


def _finalize_comment_rows(rows: list) -> list:
    """Map Watsons' raw review rows onto the standardized cross-platform
    comment schema (Watsons doesn't capture a purchased-variant/option
    field, so it's left blank)."""
    finalized = []
    for row in rows:
        finalized.append({
            "comment_date":  row.get("comment_date", ""),
            "option":        row.get("option", ""),
            "comment":       row.get("comment", ""),
            "product_url":   row.get("product_url", ""),
            "product_name":  row.get("product_name", ""),
            "rating_star":   row.get("rating_star", ""),
            "source":        row.get("source", "Watsons"),
            "collected_at":  row.get("collected_at", ""),
        })
    return finalized


def _clean_sold(raw: str) -> str:
    """
    Strip Thai boilerplate from sold-count text and return a plain number string.

    Examples
    --------
    'ขายไปแล้ว 6000+ ชิ้น'  →  '6000'
    'ขายไปแล้ว 1.2K+ ชิ้น'  →  '1200'
    'ขายไปแล้ว 2.5M ชิ้น'   →  '2500000'
    '6000+'                  →  '6000'
    ''                       →  ''
    """
    if not raw or not raw.strip():
        return ""

    # Remove Thai words and unit words, keep digits / decimals / K / M / +
    cleaned = raw.strip()
    for word in ["ขายไปแล้ว", "ชิ้น", "ขาย", "แล้ว"]:
        cleaned = cleaned.replace(word, "")
    cleaned = cleaned.replace("+", "").strip()

    # Handle K / M suffixes (case-insensitive)
    lower = cleaned.lower()
    try:
        if lower.endswith("m"):
            value = float(lower[:-1]) * 1_000_000
        elif lower.endswith("k"):
            value = float(lower[:-1]) * 1_000
        else:
            value = float(cleaned)
        # Return as integer string when the value is whole, e.g. '6000' not '6000.0'
        return str(int(value)) if value == int(value) else str(value)
    except ValueError:
        # Fallback: return whatever digits we can extract
        digits = re.sub(r"[^\d]", "", cleaned)
        return digits if digits else raw.strip()

async def _human_delay(
    min_d: float = REQUEST_DELAY_MIN,
    max_d: float = REQUEST_DELAY_MAX,
):
    await asyncio.sleep(random.uniform(min_d, max_d))

def _save_checkpoint(
    rows: list,
    data_prefix: str,
    dedupe_cols: Optional[List[str]] = None,
    reason: str = "checkpoint",
):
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

def _save_final(
    rows: list,
    final_prefix: str,
    dedupe_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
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
    """
    Load the set of product_urls fully scraped (all 'ดูเพิ่มเติม' clicks
    exhausted) in a previous run.

    _load_backup() only tracks which individual review ROWS we already
    have. It says nothing about whether a given product_url was already
    fully expanded — so on resume, every URL gets re-opened and re-clicked
    through from scratch even when it was 100% done last time. The per-row
    seen-set then quietly discards the re-scraped rows, but the browser
    still burns the full page-load + click-through time getting there.
    """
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
    """
    Launch a CloakBrowser persistent context.
    Watsons is a public site so no saved session directory is needed;
    we still use CloakBrowser for stealth / human-like fingerprinting.
    """
    context = await launch_persistent_context_async(
        "./watsons/browser_session",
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

# ════════════════════════════════════════════════════════════════
# Anti-bot / cookie helpers
# ════════════════════════════════════════════════════════════════
async def _accept_cookie(page) -> bool:
    """Dismiss OneTrust / cookie consent banner if present."""
    selectors = [
        "#onetrust-accept-btn-handler",
        "button:has-text('Accept All')",
        "button:has-text('ยอมรับทั้งหมด')",
        "button:has-text('ยอมรับ')",
    ]
    for sel in selectors:
        try:
            btn = page.locator(sel).first
            if await btn.count() > 0 and await btn.is_visible(timeout=4000):
                await btn.click()
                await asyncio.sleep(0.5)
                return True
        except Exception:
            continue
    return False

async def _human_scroll(page, amount: int = 600):
    await page.mouse.wheel(0, amount)
    await asyncio.sleep(random.uniform(0.3, 0.8))

# ════════════════════════════════════════════════════════════════
# Low-level: paginate a listing page and collect product links
# ════════════════════════════════════════════════════════════════
async def _collect_links_from_url(
    page,
    start_url: str,
    cookie_dismissed: bool = False,
) -> List[dict]:
    """
    Navigate to *start_url* (search or brand page), paginate through
    all pages, and return a list of {product_name, product_url} dicts.
    """
    collected: List[dict] = []

    await page.goto(start_url, wait_until="domcontentloaded", timeout=60_000)
    await page.wait_for_selector("body", timeout=15_000)

    if not cookie_dismissed:
        await _accept_cookie(page)
        cookie_dismissed = True

    # Determine total page count
    total_pages = 1
    try:
        total_el = page.locator("//e2-pagination/ul/li[2]/span[2]").first
        if await total_el.count() > 0:
            await total_el.wait_for(state="visible", timeout=8_000)
            txt = (await total_el.inner_text()).strip()
            total_pages = int(txt) if txt.isdigit() else 1
    except Exception:
        pass

    print(f"   📊 {total_pages} page(s) found.")

    for pg in range(1, total_pages + 1):
        print(f"   📄 Listing page {pg}/{total_pages} …")

        try:
            await page.wait_for_selector("//e2-product-tile", timeout=15_000)
        except Exception:
            print(f"   ⚠️  No product tiles on page {pg} — stopping.")
            break

        await asyncio.sleep(1.5)

        tiles = await page.query_selector_all("//e2-product-tile")
        for tile in tiles:
            try:
                a_tag = await tile.query_selector("h2 a")
                if not a_tag:
                    a_tag = await tile.query_selector("a")
                
                if not a_tag:
                    continue
                name = (await a_tag.inner_text()).strip()
                href = await a_tag.get_attribute("href")
                if href:
                    # Fix relative URLs leading to Protocol Error
                    if href.startswith("/"):
                        href = "https://www.watsons.co.th" + href
                    collected.append({"product_name": name, "product_url": href})
            except Exception:
                continue

        if pg < total_pages:
            try:
                next_btn = page.locator("//e2-pagination/ul/li[last()]/a").first
                await next_btn.scroll_into_view_if_needed()
                await next_btn.click()
                await asyncio.sleep(2)
            except Exception:
                break

    # Deduplicate while preserving order
    seen_urls: set = set()
    deduped: List[dict] = []
    for item in collected:
        if item["product_url"] not in seen_urls:
            seen_urls.add(item["product_url"])
            deduped.append(item)
    return deduped

# ════════════════════════════════════════════════════════════════
# Low-level: scrape one product detail page
# ════════════════════════════════════════════════════════════════
async def _scrape_product_detail(page, url: str) -> Optional[dict]:
    """
    Navigate to a single Watsons product page and extract all fields.
    Returns a dict or None on error.
    """
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        await page.wait_for_selector("body", timeout=15_000)
        await asyncio.sleep(1)

        # Dismiss cookie if it appears
        await _accept_cookie(page)

        # Click "Product Details" tab to reveal ingredients / registration number
        tab_clicked = False
        detail_tab_xpaths = [
            "//wtc-pdp-tab//*[contains(text(),'รายละเอียด') or contains(text(),'ข้อมูลสินค้า')]",
            "//*[contains(text(),'PRODUCT DETAILS') or contains(text(),'DETAILS')]",
        ]
        for tx in detail_tab_xpaths:
            try:
                tab = page.locator(tx).first
                if await tab.count() > 0:
                    await tab.scroll_into_view_if_needed()
                    await tab.click()
                    tab_clicked = True
                    await asyncio.sleep(1)
                    break
            except Exception:
                continue

        # Extract main product-content text block
        product_content_text = ""
        content_selectors = [
            "wtc-product-details .product-details-container",
            "wtc-product-details",
            "div.product-details-container",
            "wtc-pdp-tab",
        ]
        for sel in content_selectors:
            try:
                el = page.locator(sel).first
                if await el.count() > 0:
                    await el.wait_for(state="attached", timeout=8_000)
                    txt = (await el.inner_text()).strip()
                    if len(txt) > 30:
                        product_content_text = txt
                        break
            except Exception:
                continue

        # BeautifulSoup parse of full page source
        soup = _make_soup(await page.content())

        # Breadcrumbs
        crumbs   = soup.select("div.breadcrumb-container span[itemprop='name']")
        category     = crumbs[1].text.strip() if len(crumbs) > 1 else ""
        sub_category = crumbs[2].text.strip() if len(crumbs) > 2 else ""

        # Main product image — try multiple XPaths
        product_img_url = ""
        for ix in [
            "//wtc-product-images//swiper//e2-media/img",
            "//wtc-product-images//img",
            "//e2-media/img",
        ]:
            try:
                img_el = page.locator(ix).first
                if await img_el.count() > 0:
                    src = await img_el.get_attribute("src")
                    if src:
                        product_img_url = src
                        break
            except Exception:
                pass

        # Registration number
        registration_number = ""
        for rx in [
            "//wtc-product-details//*[contains(text(),'เลขที่จดแจ้ง')]/following::*[1]",
        ]:
            try:
                el = page.locator(rx).first
                if await el.count() > 0:
                    registration_number = (await el.inner_text()).strip()
                    if registration_number:
                        break
            except Exception:
                pass

        # Ingredients
        ingredients = ""
        for ix in [
            "//wtc-product-details//*[contains(text(),'ส่วนประกอบ') or contains(text(),'Ingredients')]/following::*[1]",
        ]:
            try:
                el = page.locator(ix).first
                if await el.count() > 0:
                    ingredients = (await el.inner_text()).strip()
                    if ingredients:
                        break
            except Exception:
                pass

        # BS4 fields - Updated based on the HTML layout
        brand_el        = soup.select_one("h2.product-brand a, .product-brand")
        product_name_el = soup.select_one("h1.product-name, div.product-name")
        price_el        = soup.select_one("div.display-price span.price")
        orig_price_el   = soup.select_one("span.retail-price")
        discount_el     = soup.select_one("span.discount")
        code_el         = soup.select_one("div.extra-info-container .info .value")
        
        # Count FILLED stars only: <i class="icon-star"> (no "off" class)
        stars = len([
            i for i in soup.select("div.reviewRatingStar i")
            if "icon-star" in (i.get("class") or []) and "off" not in (i.get("class") or [])
        ])
        
        review_el       = soup.select_one("wtc-review-summary span")
        
        # Target the sold count text specifically if present
        sold_el         = soup.select_one("div.social-proof .sold-count")
        if not sold_el:
             sold_el = soup.select_one("div.social-proof")
             
        coupons         = [s.text.strip() for s in soup.select("e2-ecoupon-item div.des span")]
        free_gift_el    = soup.select_one("wtc-product-free-gift-info .name")
        detail_images   = [
            img.get("src")
            for img in soup.select("div.product-details-container img")
            if img.get("src") and img.get("src").startswith("http")
        ]

        # Clean up duplicated ingredient text inside product_content_text
        if product_content_text and ingredients:
            product_content_text = product_content_text.replace(ingredients, "").strip()
            for word in ["ส่วนประกอบ", "Ingredients", "เลขที่จดแจ้ง", "ประเทศไทย"]:
                product_content_text = product_content_text.split(word)[0].strip()

        return {
            "scraped_date":        _scraped_date(),
            "brand":               brand_el.text.strip()        if brand_el        else "",
            "product_name":        product_name_el.text.strip() if product_name_el else "",
            "sale_price_thb":      price_el.text.strip()        if price_el        else "",
            "original_price_thb":  orig_price_el.text.strip()   if orig_price_el   else "",
            "discount":            discount_el.text.strip()      if discount_el     else "",
            "rating_stars":        stars,
            "reviews":             review_el.text.strip()        if review_el       else "",
            "sold":                _clean_sold(sold_el.text.strip()) if sold_el else "",
            "product_code":        code_el.text.strip()          if code_el         else "",
            "coupons":             ", ".join(coupons),
            "free_gift":           free_gift_el.text.strip()     if free_gift_el    else "",
            "main_image":          product_img_url,
            "registration_number": registration_number,
            "ingredients":         ingredients,
            "product_content":     product_content_text,
            "detail_images":       json.dumps(detail_images, ensure_ascii=False),
            "category":            category,
            "sub_category":        sub_category,
            "product_url":         url,
            "tab_clicked":         tab_clicked,
            "source":              "Watsons",
            "collected_at":        datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S"),
        }

    except Exception as e:
        print(f"   ❌ Error scraping detail {url}: {e}")
        return None
# ════════════════════════════════════════════════════════════════
# Public API
# ════════════════════════════════════════════════════════════════
async def run_search_keyword(keywords: List[str]) -> pd.DataFrame:
    """
    Search Watsons by keyword(s) and collect all listing links.
    (This function NO LONGER scrapes the deep details automatically, 
    allowing the user to be prompted in scrap_agent.py first.)

    Parameters
    ----------
    keywords : list[str]
        e.g. ["toner pad", "eye shadow"]

    Returns
    -------
    pd.DataFrame  — one row per product listing (basic URL info).
    """
    all_rows: List[dict] = []
    seen_urls = set()

    print(f"\n🔍 Watsons — Search by keyword  ({len(keywords)} keyword(s))")
    context, page = await _create_browser_context(block_images=False)
    cookie_dismissed = False

    async with context:
        for kw in keywords:
            search_url = (
                "https://www.watsons.co.th/en/search?text="
                + kw.replace(" ", "+")
            )
            print(f"\n🔑 Keyword: '{kw}'  →  {search_url}")

            # Collect the basic links and names from the pagination pages
            links = await _collect_links_from_url(page, search_url, cookie_dismissed)
            cookie_dismissed = True

            if not links:
                print(f"   ⚠️  No products found for '{kw}'.")
                continue

            print(f"   ✅ {len(links)} product link(s) collected.")

            # Append the basic listing data without opening the detail page
            for item in links:
                url = item["product_url"]
                if url not in seen_urls:
                    all_rows.append({
                        "product_name": item.get("product_name", ""),
                        "product_url": url,
                        "keyword_searched": kw,
                        "source": "Watsons",
                        "collected_at": datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")
                    })
                    seen_urls.add(url)

    # Save the basic product list as a CSV/Excel file and return the DataFrame
    # Using ["product_url"] as the deduplication column
    return _save_final(_finalize_product_rows(all_rows), "watsons_search_list", ["product_url"])

async def run_brand_url(brand_map: Dict[str, str]) -> pd.DataFrame:
    """
    Scrape all products from explicit Watsons brand pages.

    Parameters
    ----------
    brand_map : dict[str, str]
        { "Innisfree": "https://www.watsons.co.th/en/all-brands/list/160157/innisfree", … }

    Returns
    -------
    pd.DataFrame  — one row per product, detail columns.
    """
    all_rows: List[dict] = (
        _load_backup("temp_watsons_brand", DETAIL_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n🏷️  Watsons — Scrape by brand URL  ({len(brand_map)} brand(s))")
    context, page = await _create_browser_context(block_images=False)
    cookie_dismissed = False

    async with context:
        for brand_name, brand_url in brand_map.items():
            print(f"\n🔍 Brand: '{brand_name}'  →  {brand_url}")

            links = await _collect_links_from_url(page, brand_url, cookie_dismissed)
            cookie_dismissed = True

            if not links:
                print(f"   ⚠️  No products found for brand '{brand_name}'.")
                continue

            print(f"   ✅ {len(links)} product link(s) collected.")

            for i, item in enumerate(links, 1):
                url = item["product_url"]
                if url in seen_urls:
                    print(f"   ⏭️  [{i}/{len(links)}] Already collected — skip.")
                    continue

                print(f"   ⏳ [{brand_name}] {i}/{len(links)} → {url}")
                row = await _scrape_product_detail(page, url)
                if row:
                    row["keyword_searched"] = brand_name
                    all_rows.append(row)
                    seen_urls.add(url)

                    if len(all_rows) % CHECKPOINT_EVERY_PRODUCTS == 0:
                        _save_checkpoint(
                            all_rows, "temp_watsons_brand",
                            DETAIL_DEDUPE_COLS, "auto"
                        )

                await _human_delay()

    _save_checkpoint(all_rows, "temp_watsons_brand", DETAIL_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "watsons_brand", ["product_url"])

async def run_product_detail(
    product_urls: Optional[List[str]] = None,
    df_product: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Scrape detail pages for an explicit list of Watsons product URLs.

    Parameters
    ----------
    product_urls : list[str], optional
    df_product   : pd.DataFrame, optional   (must contain 'product_url' column)

    Returns
    -------
    pd.DataFrame  — one row per product, detail columns.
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
        _load_backup("temp_watsons_detail", DETAIL_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n📝 Watsons — Product Detail  ({len(product_urls)} URL(s))")
    context, page = await _create_browser_context(block_images=False)

    async with context:
        for i, url in enumerate(product_urls, 1):
            if url in seen_urls:
                print(f"   ⏭️  [{i}/{len(product_urls)}] Already collected — skip.")
                continue

            print(f"   ⏳ {i}/{len(product_urls)} → {url}")
            row = await _scrape_product_detail(page, url)
            if row:
                all_rows.append(row)
                seen_urls.add(url)

                if len(all_rows) % CHECKPOINT_EVERY_PRODUCTS == 0:
                    _save_checkpoint(
                        all_rows, "temp_watsons_detail",
                        DETAIL_DEDUPE_COLS, "auto"
                    )

            await _human_delay()

    _save_checkpoint(all_rows, "temp_watsons_detail", DETAIL_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "watsons_detail", ["product_url"])

# ════════════════════════════════════════════════════════════════
# Low-level: parse review cards on current page
# ════════════════════════════════════════════════════════════════
async def _parse_reviews_on_page(page, product_url: str, product_name: str = "") -> List[dict]:
    """
    Extract all visible review cards from the current page state.
    """
    reviews: List[dict] = []

    cards = await page.query_selector_all(".reviewComment.ng-star-inserted")

    if not cards:
        cards = await page.query_selector_all(
            ".review-comment-container .reviewComment, cx-review-details, .reviewContainer.ng-star-inserted"
        )

    if not cards:
        print("   ⚠️  No review cards found on this page.")
        return reviews

    collected_at = datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")

    for card in cards:
        try:
            # ── Comment text ────────────────────────────────────
            comment = ""

            # Target the section requested from the HTML layout
            el = await card.query_selector(".text.ng-star-inserted")
            if el:
                comment = (await el.inner_text()).strip()

            # Fallback selectors
            if not comment:
                for csel in [".text", ".review-content", ".review-comment", "p.reviewText"]:
                    el_fallback = await card.query_selector(csel)
                    if el_fallback:
                        comment = (await el_fallback.inner_text()).strip()
                        if comment:
                            break

            if not comment:
                continue

            # ── Rating (stars) ──────────────────────────────────
            rating_star = 0
            star_container = await card.query_selector("#reviewRatingStar, .reviewRatingStar")
            if star_container:
                all_stars = await star_container.query_selector_all("i")
                for star in all_stars:
                    cls = (await star.get_attribute("class")) or ""
                    if "icon-star" in cls and "off" not in cls:
                        rating_star += 1
            else:
                star_el = await card.query_selector("cx-star-rating[aria-label], [aria-label*='out of']")
                if star_el:
                    aria = (await star_el.get_attribute("aria-label")) or ""
                    m = re.search(r"(\d+)\s*(?:out of|\/)", aria)
                    if m:
                        rating_star = int(m.group(1))

            # ── Username ────────────────────────────────────────
            user_name = "Anonymous"
            el_name = await card.query_selector(".reviewerName .name")
            if el_name:
                t = (await el_name.inner_text()).strip()
                if t:
                    user_name = t
            else:
                for name_sel in [".name", ".user-name", ".reviewer-name"]:
                    el_name_fb = await card.query_selector(name_sel)
                    if el_name_fb:
                        t = (await el_name_fb.inner_text()).strip()
                        if t:
                            user_name = t
                            break

            # ── Date ────────────────────────────────────────────
            comment_date = ""
            el_date = await card.query_selector(".date.ng-star-inserted")
            if el_date:
                comment_date = (await el_date.inner_text()).strip()
            else:
                for date_sel in [".date", ".review-date", "time", "[class*='date']"]:
                    el_date_fb = await card.query_selector(date_sel)
                    if el_date_fb:
                        t = (await el_date_fb.inner_text()).strip()
                        if t:
                            comment_date = t
                            break

            reviews.append({
                "product_url":  product_url,
                "product_name": product_name,  # <-- Added to dictionary
                "user_name":    user_name,
                "comment_date": comment_date,
                "rating_star":  rating_star,
                "comment":      comment,
                "option":       "",  # Watsons doesn't expose the purchased variant
                "verified":     "",
                "source":       "Watsons",
                "collected_at": collected_at,
            })

        except Exception as e:
            continue

    return reviews

async def _scrape_all_reviews_for_product(
    page,
    product_url: str,
    seen: set,
) -> List[dict]:
    """
    Open *product_url*, scroll to the review section, click "ดูเพิ่มเติม" 
    repeatedly until all comments are fully loaded.
    """
    product_reviews: List[dict] = []

    await page.goto(product_url, wait_until="domcontentloaded", timeout=60_000)
    await page.wait_for_selector("body", timeout=15_000)
    await asyncio.sleep(1.5)
    await _accept_cookie(page)

    # ── Extract Product Name ──────────────────────────────────
    product_name = ""
    try:
        el_pn = await page.query_selector(".product-name")
        if el_pn:
            product_name = (await el_pn.inner_text()).strip()
    except Exception:
        pass
    # ──────────────────────────────────────────────────────────

    for _ in range(6):
        await _human_scroll(page, random.randint(500, 800))

    try:
        review_comp = page.locator("wtc-product-reviews").first
        if await review_comp.count() > 0:
            await review_comp.scroll_into_view_if_needed()
            await asyncio.sleep(1.5)
    except Exception:
        pass

    review_present = False
    for sel in [
        "wtc-product-reviews .reviewContainer .reviewComment.ng-star-inserted",
        "wtc-product-reviews .reviewContainer .review-comment-container",
        "wtc-product-reviews .reviewComment.ng-star-inserted",
    ]:
        try:
            await page.wait_for_selector(sel, timeout=10_000)
            review_present = True
            break
        except Exception:
            continue

    if not review_present:
        print("   ⚠️  No review section found.")
        return product_reviews

    SHOW_MORE_SEL_PRIMARY  = ".reviewContainer > div.show-more.ng-star-inserted:not(.reverse)"
    SHOW_MORE_SEL_FALLBACK = "wtc-product-reviews .reviewContainer div.show-more.ng-star-inserted:not(.reverse)"

    click_count = 0
    previous_card_count = 0

    while True:
        try:
            cards = await page.query_selector_all(
                "wtc-product-reviews .reviewComment.ng-star-inserted"
            )
            current_card_count = len(cards)

            candidate = None
            for sel in [SHOW_MORE_SEL_PRIMARY, SHOW_MORE_SEL_FALLBACK]:
                loc = page.locator(sel)
                if await loc.count() > 0:
                    candidate_el = await page.query_selector(sel)
                    if candidate_el:
                        is_decoy = await page.evaluate(
                            """(el) => {
                                let node = el;
                                while (node) {
                                    if (node.tagName && node.tagName.toLowerCase() === 'wtc-product-why-not-try') {
                                        return true;
                                    }
                                    node = node.parentElement;
                                }
                                return false;
                            }""",
                            candidate_el,
                        )
                        if not is_decoy:
                            candidate = loc.first
                            break

            btn_visible = candidate is not None and (
                await candidate.count() > 0
            ) and await candidate.is_visible()

            if not btn_visible:
                print("   ✅ 'ดูเพิ่มเติม' button no longer visible — all reviews loaded.")
                break

            if click_count > 0 and current_card_count == previous_card_count:
                print(
                    f"   ✅ No new cards after click "
                    f"(Total {current_card_count} on screen). Stopping expansion."
                )
                break

            previous_card_count = current_card_count

            await candidate.scroll_into_view_if_needed()
            await asyncio.sleep(0.8)
            await candidate.click()
            click_count += 1
            print(
                f"   🖱️  Clicked 'ดูเพิ่มเติม' (Load More) "
                f"{click_count} time(s) | cards before click: {current_card_count}…"
            )
            await asyncio.sleep(3.0)

        except Exception as e:
            print(f"   ⚠️  Exception during show-more loop: {e}")
            break

        if click_count >= 100:
            print("   ⚠️  Reached 100-click limit. Stopping expansion.")
            break

    print("   📜 Scrolling each review card into view to trigger text rendering…")

    all_card_handles = await page.query_selector_all(
        "wtc-product-reviews .reviewComment.ng-star-inserted"
    )
    total_cards = len(all_card_handles)
    text_loaded = 0

    for idx, card_handle in enumerate(all_card_handles, 1):
        try:
            await card_handle.scroll_into_view_if_needed()
            
            for _ in range(12):          
                text_el = await card_handle.query_selector(".text.ng-star-inserted")
                if not text_el:
                    text_el = await card_handle.query_selector(".text")

                if text_el:
                    txt = (await text_el.inner_text()).strip()
                    if txt:
                        text_loaded += 1
                        break 
                        
                await asyncio.sleep(0.25)

        except Exception:
            continue

    print(f"   📊 {text_loaded}/{total_cards} cards have text rendered.")
    await asyncio.sleep(1.0)

    # ── Pass product_name down to parser ──────────────────────
    page_revs = await _parse_reviews_on_page(page, product_url, product_name)

    new_count = 0
    for r in page_revs:
        key = (r["product_url"], r["user_name"], r["comment_date"], r["comment"])
        if key not in seen:
            product_reviews.append(r)
            seen.add(key)
            new_count += 1

    if new_count > 0:
        print(f"   ✅ {new_count} text review(s) successfully scraped.")

    return product_reviews

# ════════════════════════════════════════════════════════════════
# Public API: Product Reviews
# ════════════════════════════════════════════════════════════════

async def run_product_reviews(
    product_urls: Optional[List[str]] = None,
    df_product:   Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Scrape all customer reviews for the given Watsons product URLs.

    Parameters
    ----------
    product_urls : list[str], optional
    df_product   : pd.DataFrame, optional   (must contain 'product_url' column)

    Returns
    -------
    pd.DataFrame  columns: product_url, user_name, comment_date,
                           rating_star, comment, verified,
                           source, collected_at
    """
    if product_urls is None:
        product_urls = []
    if df_product is not None and not df_product.empty and "product_url" in df_product.columns:
        extra = df_product["product_url"].dropna().unique().tolist()
        product_urls = list(dict.fromkeys(product_urls + extra))

    if not product_urls:
        print("❌ run_product_reviews: no URLs provided.")
        return pd.DataFrame()

    all_reviews: List[dict] = (
        _load_backup("temp_watsons_reviews", REVIEW_DEDUPE_COLS)
        if RESUME_FROM_BACKUP else []
    )
    seen = {
        (r["product_url"], r["user_name"], r["comment_date"], r["comment"])
        for r in all_reviews
    }
    failed_urls: List[dict] = []
    # product_urls already fully clicked-through in a previous run — skip
    # these entirely instead of re-opening the page and re-clicking
    # 'ดูเพิ่มเติม' from scratch.
    done_urls = _load_done_keys("temp_watsons_reviews") if RESUME_FROM_BACKUP else set()

    print(f"\n💬 Watsons — Product Reviews  ({len(product_urls)} URL(s))")
    context, page = await _create_browser_context(block_images=False)

    async with context:
        for idx, url in enumerate(product_urls, 1):
            print(f"\n{'─'*60}")
            print(f"[{idx}/{len(product_urls)}] Reviews for: {url}")

            if url in done_urls:
                print(f"   ⏭️  Already fully scraped in a previous run — skip.")
                continue

            try:
                product_reviews = await _scrape_all_reviews_for_product(
                    page, url, seen
                )
                all_reviews.extend(product_reviews)

                # Reaching here without an exception means the click-through
                # loop and page parse both completed normally — mark this
                # URL done so a future resume doesn't repeat the same work.
                done_urls.add(url)
                _save_done_keys("temp_watsons_reviews", done_urls)

                if len(all_reviews) % CHECKPOINT_EVERY_PRODUCTS == 0:
                    _save_checkpoint(
                        all_reviews, "temp_watsons_reviews",
                        REVIEW_DEDUPE_COLS, "auto"
                    )

            except Exception as e:
                print(f"   ❌ [ERROR] {e}")
                failed_urls.append({"product_url": url, "error": str(e)})
                _save_checkpoint(
                    all_reviews, "temp_watsons_reviews",
                    REVIEW_DEDUPE_COLS, "error-recovery"
                )

            await _human_delay()

    # Log failed URLs
    if failed_urls:
        log_path = Path(LOG_DIR) / f"watsons_reviews_failed_{_make_timestamp()}.json"
        log_path.write_text(
            json.dumps(failed_urls, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"⚠️  Failed URLs logged: {log_path}")

    _save_checkpoint(all_reviews, "temp_watsons_reviews", REVIEW_DEDUPE_COLS, "final")
    return _save_final(_finalize_comment_rows(all_reviews), "watsons_reviews", None)