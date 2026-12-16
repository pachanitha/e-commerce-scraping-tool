import asyncio
import sys
import random
import json
import re
import math
import pandas as pd
import requests

from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import List, Optional
from urllib.parse import quote, quote_plus
from cloakbrowser import launch_persistent_context_async
from pydantic import BaseModel, Field

# Windows-specific fix to prevent "I/O operation on closed pipe" tracebacks
if sys.platform == 'win32':
    import functools
    import asyncio.proactor_events
    import asyncio.base_subprocess
    
    # Silence the warning
    def silence_event_loop_closed(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except Exception:
                pass
        return wrapper
        
    asyncio.proactor_events._ProactorBasePipeTransport.__del__ = silence_event_loop_closed(asyncio.proactor_events._ProactorBasePipeTransport.__del__)
    asyncio.base_subprocess.BaseSubprocessTransport.__del__ = silence_event_loop_closed(asyncio.base_subprocess.BaseSubprocessTransport.__del__)
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# ════════════════════════════════════════════════════════════════
# Directories & Config
# ════════════════════════════════════════════════════════════════

USER_DATA_DIR = "./shopee/my_session"
OUTPUT_DIR    = "./shopee/collected_data"
TEMP_DIR      = "./shopee/collected_data/temp"

LOG_DIR         = "./shopee/log"
SHOP_LOG_DIR    = "./shopee/log/shop"
DETAIL_LOG_DIR  = "./shopee/log/detail"
REVIEW_LOG_DIR  = "./shopee/log/review"
SEARCH_LOG_DIR  = "./shopee/log/search"
CAPTCHA_LOG_DIR = "./shopee/log/captcha"

REQUEST_DELAY_MIN = 2.5
REQUEST_DELAY_MAX = 5.0

# True: โหลด temp เดิมกลับมาต่อ | False: เริ่มใหม่
RESUME_FROM_BACKUP = False

# Checkpoint frequency
SHOP_CHECKPOINT_EVERY_PAGES    = 10
DETAIL_CHECKPOINT_EVERY_URLS   = 20
REVIEW_CHECKPOINT_EVERY_PAGES  = 20
SEARCH_CHECKPOINT_EVERY_PAGES  = 10

for folder in [
    USER_DATA_DIR, OUTPUT_DIR, TEMP_DIR,
    LOG_DIR, SHOP_LOG_DIR, DETAIL_LOG_DIR,
    REVIEW_LOG_DIR, SEARCH_LOG_DIR, CAPTCHA_LOG_DIR,
]:
    Path(folder).mkdir(parents=True, exist_ok=True)

print(f"🌐 Browser session folder : {USER_DATA_DIR}")
print(f"📂 Output folder          : {OUTPUT_DIR}")
print(f"💾 Temp checkpoint folder : {TEMP_DIR}")
print(f"🧾 Log folder             : {LOG_DIR}")

TZ_THAI = timezone(timedelta(hours=7))

SHOP_DEDUPE_COLS   = ["itemid", "shopid", "product_url"]
DETAIL_DEDUPE_COLS = ["product_url"]
REVIEW_DEDUPE_COLS = ["product_url", "user_name", "comment_date", "comment"]
SEARCH_DEDUPE_COLS = ["search_keyword", "itemid", "shopid", "product_url"]

# Module-level overflow flag
with_comments_count_overflow: bool = False

# ════════════════════════════════════════════════════════════════
# Pydantic Models 
# ════════════════════════════════════════════════════════════════

class ProductModel(BaseModel):
    itemid: int
    shopid: int
    name: str
    brand: str = ""
    shop_name: str = ""
    shop_location: str = ""
    product_url: str = ""
    catid: int = 0
    price: float
    price_original: float
    price_min: float = 0.0
    price_max: float = 0.0
    discount_pct: int = 0
    promotion_type: Optional[int] = None
    bundle_deal_label: Optional[str] = None
    is_on_flash_sale: bool = False
    is_lowest_price: bool = False
    sold_monthly: int = 0
    sold_total: int = 0
    liked_count: int = 0
    view_count: Optional[int] = 0
    stock: int = 0
    ctime: datetime
    product_age_days: int = 0
    rating_star: float = 0.0
    rating_count: int = 0
    rating_with_text: int = 0
    rating_with_image: int = 0
    comment_count: int = 0
    rating_1star: int = 0
    rating_2star: int = 0
    rating_3star: int = 0
    rating_4star: int = 0
    rating_5star: int = 0
    is_official_shop: bool = False
    is_shopee_verified: bool = False
    shopee_verified: bool = False
    is_preferred_plus_seller: bool = False
    can_use_cod: bool = False
    is_mart: bool = False
    can_use_wholesale: bool = False
    is_ads: bool = False
    traffic_source: int = 0
    matched_keywords: List[str] = Field(default_factory=list)
    item_identities: List[str] = Field(default_factory=list)
    label_ids: List[int] = Field(default_factory=list)
    image_url: str = ""
    image_urls: List[str] = Field(default_factory=list)
    has_video: bool = False
    video_url: Optional[str] = None
    tier_variations: List[dict] = Field(default_factory=list)
    item_config: dict = Field(default_factory=dict)
    source_platform: str = "Shopee"
    collected_at: str = Field(default_factory=lambda: datetime.now(tz=TZ_THAI).strftime("%Y-%m-%d %H:%M:%S"))

class ReviewModel(BaseModel):
    product_url: str = ""
    user_name: str = ""
    comment_date: str = ""
    option: str = ""
    variation: str = ""
    comment: str = ""
    rating_star: int = 0
    source: str = "Shopee"
    collected_at: str = Field(default_factory=lambda: datetime.now(tz=TZ_THAI).strftime("%Y-%m-%d %H:%M:%S"))

# ════════════════════════════════════════════════════════════════
# General Helpers
# ════════════════════════════════════════════════════════════════
def make_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def make_collected_at() -> str:
    return datetime.now(tz=TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")

def safe_float(val, default=0.0) -> float:
    try:
        if val is None or str(val).strip() == "":
            return default
        return float(re.sub(r"[,\s฿]", "", str(val)).replace("THB", ""))
    except Exception:
        return default

def safe_int(val, default=0) -> int:
    try:
        return int(safe_float(val, default=None) or default)
    except Exception:
        return default

def parse_sold_count(text: str) -> int:
    if not text:
        return 0
    raw = str(text).strip()
    
    # Extract the number part
    m = re.search(r"([\d\.]+)", raw)
    if not m:
        return 0
    
    num = float(m.group(1))
    
    # Check for Thai suffixes (case-sensitive; before lowercasing)
    if "พัน" in raw:  # Thai for "thousand" (พัน+ or just พัน)
        num *= 1_000
    elif "แสน" in raw:  # Thai for "hundred thousand"
        num *= 100_000
    elif "ล้าน" in raw:  # Thai for "million"
        num *= 1_000_000
    else:
        # Check for English suffixes (case-insensitive)
        raw_lower = raw.lower()
        if "k" in raw_lower:
            num *= 1_000
        elif "m" in raw_lower:
            num *= 1_000_000
    
    result = int(num)
    return result

# ════════════════════════════════════════════════════════════════
# Log & Checkpoint Helpers 
# ════════════════════════════════════════════════════════════════
def _log_dir_for(scraper_name: str) -> Path:
    mapping = {
        "shop": SHOP_LOG_DIR, "shop_products": SHOP_LOG_DIR,
        "detail": DETAIL_LOG_DIR, "product_detail": DETAIL_LOG_DIR,
        "review": REVIEW_LOG_DIR, "reviews": REVIEW_LOG_DIR,
        "search": SEARCH_LOG_DIR, "search_keyword": SEARCH_LOG_DIR,
    }
    return Path(mapping.get(scraper_name, LOG_DIR))

def append_text_log(scraper_name: str, level: str, message: str, context: dict = None):
    log_path = _log_dir_for(scraper_name) / f"{scraper_name}_scraper.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    context = context or {}
    line = f"{make_collected_at()} | {level.upper()} | {scraper_name} | {message} | {json.dumps(context, ensure_ascii=False, default=str)}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)

def append_error_jsonl(scraper_name: str, record: dict):
    error_path = _log_dir_for(scraper_name) / f"{scraper_name}_error.jsonl"
    error_path.parent.mkdir(parents=True, exist_ok=True)
    with open(error_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

def add_scrape_log(log_rows: list, scraper_name: str, level: str, message: str, **context) -> dict:
    level = level.upper()
    record = {"logged_at": make_collected_at(), "scraper_name": scraper_name, "level": level, "message": message}
    record.update(context)
    log_rows.append(record)
    icons = {"ERROR": "❌", "WARNING": "⚠️", "INFO": "ℹ️"}
    print(f"   {icons.get(level, 'ℹ️')} [{scraper_name}] {message}")
    if context and level in ["ERROR", "WARNING"]:
        print(f"   > Context: {context}")
    append_text_log(scraper_name, level, message, context)
    if level in ["WARNING", "ERROR"]:
        append_error_jsonl(scraper_name, record)
    return record

def save_scrape_checkpoint(rows: list, data_prefix: str, dedupe_cols: list = None,
                            reason: str = "checkpoint", overwrite_latest: bool = True) -> dict:
    Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"   ⚠️ No data at checkpoint: {reason}")
        return {}
    df = pd.DataFrame(rows)
    if dedupe_cols:
        valid = [c for c in dedupe_cols if c in df.columns]
        if valid:
            df = df.drop_duplicates(subset=valid)
    fname = f"{data_prefix}.csv" if overwrite_latest else f"{data_prefix}_{make_timestamp()}.csv"
    path = Path(TEMP_DIR) / fname
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"   💾 Checkpoint: {path} | rows={len(df):,} | reason={reason}")
    return {"data": path}

def save_final_data(rows: list, final_prefix: str, dedupe_cols: list = None,
                    output_cols=None) -> tuple:
    if not rows:
        print(f"   ⚠️ No data to save: {final_prefix}")
        return pd.DataFrame(), None
    df = pd.DataFrame(rows)
    if dedupe_cols:
        valid = [c for c in dedupe_cols if c in df.columns]
        if valid:
            df = df.drop_duplicates(subset=valid)
    df_out = df.copy()
    if output_cols is not None:
        if isinstance(output_cols, dict):
            valid_keys = [k for k in output_cols if k in df_out.columns]
            df_out = df_out[valid_keys].rename(columns=output_cols)
        elif isinstance(output_cols, list):
            valid_cols = [c for c in output_cols if c in df_out.columns]
            df_out = df_out[valid_cols]
    path = Path(OUTPUT_DIR) / f"{final_prefix}_{make_timestamp()}.xlsx"
    df_out.to_excel(path, index=False)
    print("\n" + "=" * 60)
    print(f"✅ FINAL FILE SAVED : {final_prefix}")
    print(f"📊 Total Rows       : {len(df_out):,}")
    print(f"📋 Columns          : {df_out.columns.tolist()}")
    print(f"💾 File             : {path}")
    print("=" * 60)
    return df, path

def save_failed_log(failed_rows: list, prefix: str, scraper_name: str = "general"):
    if not failed_rows:
        return None
    error_path = _log_dir_for(scraper_name) / f"{scraper_name}_error.jsonl"
    error_path.parent.mkdir(parents=True, exist_ok=True)
    with open(error_path, "a", encoding="utf-8") as f:
        for row in failed_rows:
            f.write(json.dumps({"logged_at": make_collected_at(), "type": prefix, **row},
                                ensure_ascii=False, default=str) + "\n")
    print(f"⚠️ Failed log saved: {error_path}")
    return error_path

def load_existing_backup(data_prefix: str, dedupe_cols: list = None) -> list:
    csv_path  = Path(TEMP_DIR) / f"{data_prefix}.csv"
    xlsx_path = Path(TEMP_DIR) / f"{data_prefix}.xlsx"
    if csv_path.exists():
        backup_path, reader = csv_path, pd.read_csv
    elif xlsx_path.exists():
        backup_path, reader = xlsx_path, pd.read_excel
    else:
        print(f"ℹ️ No existing temp backup: {data_prefix}")
        return []
    try:
        df = reader(backup_path)
        if dedupe_cols:
            valid = [c for c in dedupe_cols if c in df.columns]
            if valid:
                df = df.drop_duplicates(subset=valid)
        rows = df.to_dict(orient="records")
        print(f"🔁 Backup loaded: {backup_path} | rows={len(rows):,}")
        return rows
    except Exception as e:
        print(f"⚠️ Failed to load backup: {backup_path} | error={e}")
        return []

# ════════════════════════════════════════════════════════════════
# CloakBrowser Context
# ════════════════════════════════════════════════════════════════
async def create_browser_context(block_images: bool = False):
    """เปิด CloakBrowser แบบ persistent context เพื่อเก็บ session/cookies"""
    context = await launch_persistent_context_async(
        USER_DATA_DIR,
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

async def human_delay(min_delay: float = REQUEST_DELAY_MIN, max_delay: float = REQUEST_DELAY_MAX):
    await asyncio.sleep(random.uniform(min_delay, max_delay))

async def log_captcha_encounter(page, label: str):
    ts = make_timestamp()
    safe_label = re.sub(r"[^\w\-]", "_", label)[:60]
    base = Path(CAPTCHA_LOG_DIR) / f"{ts}_{safe_label}"
    try:
        html = await page.content()
        base.with_suffix(".html").write_text(html, encoding="utf-8")
    except Exception as e:
        print(f"   ⚠️ [CAPTCHA LOG] Could not save HTML: {e}")
    try:
        await page.screenshot(path=str(base.with_suffix(".png")), full_page=False)
    except Exception as e:
        print(f"   ⚠️ [CAPTCHA LOG] Could not save screenshot: {e}")
    meta = {
        "logged_at": make_collected_at(), "label": label,
        "url": page.url,
    }
    base.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"   📸 [CAPTCHA LOG] Saved: {base}.{{html,png,json}}")

# ════════════════════════════════════════════════════════════════
# Captcha / Anti-Bot Helpers
# ════════════════════════════════════════════════════════════════
async def _is_captcha_detected(page) -> bool:
    try:
        url_lower = page.url.lower()
        if any(kw in url_lower for kw in ["/verify", "/challenge", "captcha=", "blocked"]):
            return True
        hard_selectors = [
            "iframe[src*='captcha']", "iframe[src*='recaptcha']", "iframe[src*='hcaptcha']",
            ".shopee-captcha", "#captcha-verify", "[class*='captcha-dialog']",
            "[id*='captcha-container']", "div.verify-wrap", "div.captcha__image",
        ]
        for sel in hard_selectors:
            try:
                el = await page.query_selector(sel)
                if el and await el.is_visible():
                    return True
            except Exception:
                continue
        title = (await page.title()).lower()
        if any(kw in title for kw in ["verify", "captcha", "security check", "access denied"]):
            return True
        try:
            body_text = await page.locator("body").inner_text(timeout=3000)
            body_lower = body_text.lower().strip()
            captcha_phrases = [
                "please complete the security check", "security verification",
                "slide to verify", "เลื่อนเพื่อยืนยัน", "กรุณายืนยันตัวตนของคุณ",
            ]
            if any(phrase in body_lower for phrase in captcha_phrases) and len(body_text) < 3000:
                return True
        except Exception:
            pass
    except Exception:
        pass
    return False

async def _handle_captcha(page, product_url: str, max_wait_seconds: int = 120) -> bool:
    safe_label = re.sub(r'[^\\w]', '_', product_url)[:40]
    await log_captcha_encounter(page, f"captcha_at_{safe_label}")
    prompt = f"\n >>> ⚠️  [MANUAL CHECK] Captcha detected — complete verification in browser, then press ENTER..."
    await asyncio.get_event_loop().run_in_executor(None, input, prompt)
    try:
        await page.goto(product_url, wait_until="domcontentloaded", timeout=60000)
        await human_delay(8.0, 14.0)
    except Exception as e:
        print(f"   ❌ Reload failed: {e}")
        return False
    if await _is_captcha_detected(page):
        print("   ❌ Still showing captcha — skipping")
        return False
    print("   ✅ Recovered from captcha!")
    return True

async def _close_shopee_popups(page):
    popup_selectors = [
        ".shopee-popup__close-btn",
        ".shopee-modal__close",
        ".new-user-campaign-dialog__close-btn",
    ]
    for sel in popup_selectors:
        try:
            btn = page.locator(sel).first
            if await btn.is_visible(timeout=500):
                await btn.click()
                await page.wait_for_timeout(500)
        except Exception:
            pass

async def _find_review_filter_button(page, filter_text: str):
    """Find a review filter button by visible text using fallbacks."""
    patterns = [
        re.compile(rf"{filter_text}", re.IGNORECASE),
    ]
    if "comment" in filter_text.lower():
        patterns.append(re.compile(r"with\s*comments?", re.IGNORECASE))
        patterns.append(re.compile(r"(comment|คอมเมนต์|มีรีวิว|ความคิดเห็น)", re.IGNORECASE))
    roots = [page]
    section = page.locator(".product-rating-overview__filters").first
    if await section.count() > 0:
        roots.insert(0, section)
    selectors = [".product-rating-overview__filter", "button", "a", "div", "span"]
    for root in roots:
        for patt in patterns:
            for sel in selectors:
                try:
                    candidate = root.locator(sel).filter(has_text=patt).first
                    if await candidate.count() > 0:
                        return candidate
                except Exception:
                    continue
    return None

async def _human_like_scroll(page, scroll_amount: int = 600):
    steps = random.randint(2, 4)
    per_step = scroll_amount // steps
    for _ in range(steps):
        jitter = random.randint(-80, 80)
        await page.mouse.wheel(0, per_step + jitter)
        await page.wait_for_timeout(random.randint(200, 500))

async def _move_mouse_randomly(page):
    try:
        x = random.randint(200, 1400)
        y = random.randint(200, 700)
        await page.mouse.move(x, y)
        await page.wait_for_timeout(random.randint(100, 400))
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════
# Product Mapper
# ════════════════════════════════════════════════════════════════
IMG_BASE = "https://down-th.img.susercontent.com/file/"

def _map_product(item_wrap: dict) -> ProductModel:
    info = item_wrap.get("item_basic", {})
    item_config = item_wrap.get("item_config") or {}
    rating = info.get("item_rating") or {}
    rating_counts = rating.get("rating_count", [0] * 6)

    def _safe(lst, i): return lst[i] if len(lst) > i else 0

    product_url = f"https://shopee.co.th/product/{info.get('shopid')}/{info.get('itemid')}"
    ctime_raw = info.get("ctime", 0) or 0
    ctime_dt = datetime.fromtimestamp(ctime_raw, tz=TZ_THAI) if ctime_raw else datetime.now(tz=TZ_THAI)
    product_age_days = (datetime.now(tz=TZ_THAI) - ctime_dt).days

    is_ads = False
    matched_keywords = []
    traffic_source = item_wrap.get("traffic_source", 0)
    try:
        tracking = json.loads(item_wrap.get("bff_item_tracking") or "{}")
        is_ads = tracking.get("is_ads", False)
        matched_keywords = list(set(tracking.get("matched_keywords", [])))
    except Exception:
        pass

    video_url = None
    has_video = False
    video_list = info.get("video_info_list") or []
    if video_list:
        has_video = True
        try:
            video_url = video_list[0].get("default_format", {}).get("url")
        except Exception:
            pass

    bundle_deal_label = None
    bundle_info = info.get("bundle_deal_info")
    if bundle_info:
        bundle_deal_label = bundle_info.get("bundle_deal_label")

    display_price = info.get("item_card_display_price") or {}
    promotion_type = display_price.get("promotion_type")

    return ProductModel(
        itemid=info.get("itemid", 0),
        shopid=info.get("shopid", 0),
        name=info.get("name", ""),
        brand=info.get("brand", ""),
        shop_name=info.get("shop_name", ""),
        shop_location=info.get("shop_location", ""),
        product_url=product_url,
        catid=info.get("catid", 0) or 0,
        price=info.get("price", 0) / 100000,
        price_original=info.get("price_before_discount", 0) / 100000,
        price_min=info.get("price_min", 0) / 100000,
        price_max=info.get("price_max", 0) / 100000,
        discount_pct=info.get("raw_discount", 0) or 0,
        promotion_type=promotion_type,
        bundle_deal_label=bundle_deal_label,
        is_on_flash_sale=info.get("is_on_flash_sale", False) or False,
        is_lowest_price=info.get("is_lowest_price", False) or False,
        sold_monthly=info.get("sold", 0) or 0,
        sold_total=info.get("historical_sold", 0) or 0,
        liked_count=info.get("liked_count", 0) or 0,
        view_count=info.get("view_count"),
        stock=info.get("stock", 0) or 0,
        ctime=ctime_dt,
        product_age_days=product_age_days,
        rating_star=rating.get("rating_star", 0.0) or 0.0,
        rating_count=rating_counts[0] if rating_counts else 0,
        rating_with_text=rating.get("rcount_with_context", 0) or 0,
        rating_with_image=rating.get("rcount_with_image", 0) or 0,
        comment_count=info.get("cmt_count", 0) or 0,
        rating_1star=_safe(rating_counts, 1),
        rating_2star=_safe(rating_counts, 2),
        rating_3star=_safe(rating_counts, 3),
        rating_4star=_safe(rating_counts, 4),
        rating_5star=_safe(rating_counts, 5),
        is_official_shop=info.get("is_official_shop", False) or False,
        is_shopee_verified=info.get("show_shopee_verified_label", False) or False,
        shopee_verified=info.get("shopee_verified", False) or False,
        is_preferred_plus_seller=info.get("is_preferred_plus_seller", False) or False,
        can_use_cod=info.get("can_use_cod", False) or False,
        is_mart=info.get("is_mart", False) or False,
        can_use_wholesale=info.get("can_use_wholesale", False) or False,
        is_ads=is_ads,
        traffic_source=traffic_source,
        matched_keywords=matched_keywords,
        item_identities=item_wrap.get("item_identities") or [],
        label_ids=info.get("label_ids") or [],
        image_url=f"{IMG_BASE}{info['image']}" if info.get("image") else "",
        image_urls=[f"{IMG_BASE}{img}" for img in info.get("images", []) if img],
        has_video=has_video,
        video_url=video_url,
        tier_variations=info.get("tier_variations") or [],
        item_config=item_config,
        collected_at=make_collected_at(),
    )

def _product_to_row(product: ProductModel) -> dict:
    row = product.model_dump()
    row["ctime"] = product.ctime.strftime("%Y-%m-%d %H:%M:%S") if product.ctime else ""
    return row

def _review_to_row(r: ReviewModel) -> dict:
    return r.model_dump()

# ════════════════════════════════════════════════════════════════
# Review Page Parser
# ════════════════════════════════════════════════════════════════
async def _parse_reviews_on_page(page, product_url: str) -> List[ReviewModel]:
    """
    Parse review cards from the current page.
    """
    reviews: List[ReviewModel] = []

    # Primary selector — try with parent, then bare, then legacy, then new structures
    cards = None
    for sel in (
        ".shopee-product-comment-list .q2b7Oq[data-cmtid]",
        ".q2b7Oq[data-cmtid]",
        "div[class*='product-comment'] [data-cmtid]",
        "div[class*='rating-comment'] [data-cmtid]",
        ".shopee-product-rating",
        "div.shopee-comment-item",
        "div[class*='comment-item']",
    ):
        try:
            await page.wait_for_selector(sel, timeout=6000)
            cards = await page.query_selector_all(sel)
            if cards and len(cards) > 0:
                print(f"   ✅ Found reviews using selector: {sel}")
                break
        except Exception:
            continue

    if not cards:
        print("   ⚠️  No reviews found on this page")
        return reviews

    print(f"   📝 Found {len(cards)} reviews")

    for card in cards:
        try:
            # ── Star rating ──────────────────────────────────────────
            rating_star = 0
            star_container = await card.query_selector(".BnXxkm .rGdC5O")
            if star_container:
                svg_stars = await star_container.query_selector_all("svg.YBGCRA")
                rating_star = min(len(svg_stars), 5)
            if rating_star == 0:
                all_stars = await card.query_selector_all("svg.YBGCRA")
                rating_star = min(len(all_stars), 5)

            # ── Date & Option ─────────────────────────────
            raw_comment_date = ""
            for date_sel in (".XYk98l", ".j5ucs4 > div", ".shopee-product-rating__time"):
                el = await card.query_selector(date_sel)
                if el:
                    t = (await el.inner_text()).strip()
                    if t:
                        raw_comment_date = t
                        break

            comment_date = raw_comment_date
            option_from_date = ""

            # Extract Variation from comment_date if present (e.g. "2026-05-26 21:07 | Variation: Solei")
            if " | " in raw_comment_date:
                parts = raw_comment_date.split(" | ", 1)
                comment_date = parts[0].strip()
                var_part = parts[1].strip()
                
                # Clean up prefix like "Variation:" or "Variasi:" to leave only the option name
                option_from_date = re.sub(r'^(Variation|Variasi|ตัวเลือกสินค้า):\s*', '', var_part, flags=re.IGNORECASE).strip()

            # Extract full date/time if available, but keep the time too
            date_match = re.search(r'\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?', comment_date)
            if date_match:
                comment_date = date_match.group(0)

            # ── Username ─────────────────────────────────────────────
            user_name = ""
            for name_sel in (".InK5kS", ".shopeescore__name", ".shopee-product-rating__author", ".shopee-product-rating__author-name"):
                el = await card.query_selector(name_sel)
                if el:
                    t = (await el.inner_text()).strip()
                    if t:
                        user_name = t
                        break

            # ── Variation + Comment ───────────────────────
            raw_comment = ""
            variation = ""

            meq = await card.query_selector(".meQyXP")
            if meq:
                extracted = await meq.evaluate("""node => {
                    const out = { comment: '', variation: '', option: '' };

                    // Comment lives in .YNedDV
                    const cd = node.querySelector('.YNedDV');
                    if (cd) out.comment = cd.innerText.trim();

                    // Variation rows: span.K5v3lN (label) + next sibling span (value)
                    const pairs = [];
                    node.querySelectorAll('span.K5v3lN').forEach(lb => {
                        const label = lb.innerText.replace(/:$/, '').trim();
                        const vEl = lb.nextElementSibling;
                        const value = vEl ? vEl.innerText.trim() : '';
                        if (!label || !value) return;
                        if (/^(Option|Variasi|Variation)$/i.test(label)) {
                            out.option = value;
                        } else {
                            pairs.push(label + ': ' + value);
                        }
                    });
                    if (pairs.length > 0) {
                        out.variation = pairs.join(' | ');
                    }
                    return out;
                }""") or {}
                raw_comment = extracted.get("comment", "")
                variation = extracted.get("variation", "")
                option_from_data = extracted.get("option", "")
                if option_from_data:
                    option_from_date = option_from_data
            else:
                # Legacy layout: comment directly in card
                for sel in (".shopee-product-rating__content",):
                    el = await card.query_selector(sel)
                    if el:
                        raw_comment = (await el.inner_text()).strip()
                        break

            # Join variation and comment as requested
            if variation and raw_comment:
                joined_comment = f"{variation} | {raw_comment}"
            elif variation:
                joined_comment = variation
            else:
                joined_comment = raw_comment

            reviews.append(ReviewModel(
                product_url=product_url,
                user_name=user_name,
                comment_date=comment_date,
                option=option_from_date,
                variation=variation,
                comment=joined_comment,
                rating_star=rating_star,
                collected_at=make_collected_at(),
            ))
        except Exception as e:
            print(f"   ⚠️  Parse review error: {e}")
            continue
            
    return reviews


# ════════════════════════════════════════════════════════════════
# Human-like Navigation Helper
# ════════════════════════════════════════════════════════════════

async def _human_reopen_product(page, product_url: str, label: str) -> bool:
    """แวะ homepage แล้วค่อยเปิดหน้าสินค้าใหม่แบบมนุษย์"""
    try:
        await page.goto("https://shopee.co.th", wait_until="domcontentloaded", timeout=30000)
    except Exception:
        pass

    browse_time = random.uniform(4.0, 9.0)
    deadline = asyncio.get_event_loop().time() + browse_time
    while asyncio.get_event_loop().time() < deadline:
        await _move_mouse_randomly(page)
        await page.mouse.wheel(0, random.randint(100, 350))
        await page.wait_for_timeout(random.randint(600, 1400))

    await asyncio.sleep(random.uniform(2.0, 5.0))

    try:
        await page.goto(product_url, wait_until="domcontentloaded", timeout=60000)
    except Exception as e:
        print(f"   ❌ Re-open failed: {e}")
        return False

    if await _is_captcha_detected(page):
        return False

    await page.wait_for_timeout(random.randint(2500, 5000))
    for _ in range(random.randint(2, 4)):
        await _move_mouse_randomly(page)
        await page.mouse.wheel(0, random.randint(150, 400))
        await page.wait_for_timeout(random.randint(700, 1800))

    print(f"   🖱️  Scrolling to review section ({label})...")
    for _ in range(12):
        await _human_like_scroll(page, random.randint(500, 750))
        await page.wait_for_timeout(random.randint(700, 1300))
        if await page.query_selector(".product-rating-overview__filters"):
            print("   ✅ Found review section!")
            break
    return True


# ════════════════════════════════════════════════════════════════
# Session Setup
# ════════════════════════════════════════════════════════════════

async def create_shopee_session():
    """Login to Shopee and save browser session. Run once on first use or after expiry."""
    context, page = await create_browser_context(block_images=False)
    await page.goto("https://shopee.co.th", wait_until="domcontentloaded", timeout=60000)
    print("\n" + "—" * 60)
    print("⚡ [SESSION] Browser is active.")
    print("—" * 60)
    print(" 1. Login Shopee manually.")
    print(" 2. Complete any verification if prompted.")
    print(" 3. Close browser window when finished.")
    print("—" * 60 + "\n")
    while len(context.pages) > 0:
        await asyncio.sleep(1)
    print(f"✅ [SUCCESS] Session saved to '{USER_DATA_DIR}'.")


# ════════════════════════════════════════════════════════════════
# Scraper 1: Shop Products
# ════════════════════════════════════════════════════════════════

async def run_shop_products(shop_urls: List[str]) -> pd.DataFrame:
    """ดึงรายการสินค้าทั้งหมดจากหน้าร้านค้า Shopee"""
    scraper_name = "shop_products"
    all_products = load_existing_backup("temp_shopee_shop_products", SHOP_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    log_rows = []
    failed_shops = []
    seen = {
        (str(r.get("itemid", "")), str(r.get("shopid", "")), str(r.get("product_url", "")))
        for r in all_products
    }

    print(f"📂 [SESSION] Loading: '{USER_DATA_DIR}'")
    context, page = await create_browser_context(block_images=True)
    async with context:
        try:
            for idx, shop_url in enumerate(shop_urls, start=1):
                base_shop_url = shop_url.split("?")[0]
                shop_name = base_shop_url.rstrip("/").split("/")[-1] or "unknown_shop"
                shop_key_str = shop_name  # Keep both to prevent NameError in logging
                print("\n" + "-" * 60)
                print(f"[{idx}/{len(shop_urls)}] Shop: {shop_name}")

                shop_products_intercepted: dict = {}

                def make_intercept_handler(dst: dict):
                    async def _handler(response):
                        try:
                            if response.request.method == "OPTIONS":
                                return
                            url_lower = response.url.lower()
                            if not any(k in url_lower for k in ["search_items", "get_shop_items", "get_shop_products"]):
                                return
                            body = await response.json()

                            def find_item_wraps(data):
                                res = []
                                if isinstance(data, dict):
                                    if "item_basic" in data:
                                        res.append(data)
                                    elif "itemid" in data and "shopid" in data and "price" in data:
                                        res.append({"item_basic": data})
                                    else:
                                        for v in data.values():
                                            res.extend(find_item_wraps(v))
                                elif isinstance(data, list):
                                    for item in data:
                                        res.extend(find_item_wraps(item))
                                return res

                            for wrap in find_item_wraps(body):
                                try:
                                    product = _map_product(wrap)
                                    if product.itemid and product.itemid not in dst:
                                        dst[product.itemid] = product
                                except Exception:
                                    pass
                        except Exception:
                            pass
                    return _handler

                handler = make_intercept_handler(shop_products_intercepted)
                page.on("response", handler)

                try:
                    await page.goto(base_shop_url, wait_until="domcontentloaded", timeout=60000)
                    await page.wait_for_timeout(random.randint(3000, 5000))

                    if await _is_captcha_detected(page):
                        print("🚨 Captcha detected on shop page")
                        if not await _handle_captcha(page, base_shop_url):
                            failed_shops.append({"shop_url": shop_url, "error": "Captcha not recovered"})
                            add_scrape_log(log_rows, scraper_name, "ERROR", "Captcha not recovered", shop_url=shop_url)
                            continue

                    # Click All Products tab
                    try:
                        all_tab = page.locator("a.navbar-with-more-menu__item").filter(
                            has_text=re.compile(r"^(All Products|สินค้าทั้งหมด)$", re.IGNORECASE)
                        ).first
                        if await all_tab.count() == 0:
                            all_tab = page.locator(
                                "a.navbar-with-more-menu__item[href*='product_list']:not([href*='shopCollection'])"
                            ).first
                        if await all_tab.count() > 0:
                            await _close_shopee_popups(page)
                            await all_tab.scroll_into_view_if_needed()
                            await page.wait_for_timeout(random.randint(500, 1000))
                            await all_tab.click()
                            print("   ✅ Clicked 'All Products' tab")
                            await page.wait_for_timeout(random.randint(2000, 3500))
                    except Exception as e:
                        print(f"   ⚠️ Could not click All Products tab: {e}")

                    # Scroll to section
                    await page.evaluate("""() => {
                        const sec = document.querySelector('.shop-all-product-view');
                        if (sec) sec.scrollIntoView({behavior: 'smooth', block: 'start'});
                    }""")
                    await page.wait_for_timeout(random.randint(2000, 3000))

                    # Read total pages
                    max_pages = 1
                    try:
                        await page.wait_for_selector(".shopee-mini-page-controller__total", timeout=5000)
                        max_pages = int(await page.inner_text(".shopee-mini-page-controller__total"))
                        await page.evaluate("window.scrollBy(0, 600)")
                        await page.wait_for_timeout(random.randint(1500, 2500))
                        print(f"   📊 {max_pages} pages found")
                    except Exception:
                        try:
                            await page.wait_for_selector(".shopee-page-controller", timeout=10000)
                            max_pages = await page.evaluate("""() => {
                                const ctrl = document.querySelector('.shopee-page-controller');
                                if (!ctrl) return 1;
                                const nums = Array.from(ctrl.querySelectorAll('button'))
                                    .map(b => b.innerText.trim())
                                    .filter(t => /^\\d+$/.test(t))
                                    .map(n => parseInt(n, 10));
                                return nums.length > 0 ? Math.max(...nums) : 1;
                            }""")
                            print(f"   📊 {max_pages} pages found (from bottom controller)")
                        except Exception:
                            print("   ⚠️ Pagination not found — assuming 1 page")

                    current_page = 1
                    while current_page <= max_pages:
                        print(f"\n   📄 Page {current_page}/{max_pages}")

                        if await _is_captcha_detected(page):
                            if not await _handle_captcha(page, base_shop_url):
                                break

                        # Scroll to load cards
                        target = page.locator(".shop-all-product-view .shopee_ic")
                        if await target.count() == 0:
                            target = page.locator(".shop-search-result-view__item .shopee_ic")

                        prev_count = 0
                        stuck = 0
                        for _ in range(20):
                            await page.evaluate("window.scrollBy(0, 600)")
                            await page.wait_for_timeout(random.randint(700, 1200))
                            cur = await target.count()
                            if cur == prev_count and cur > 0:
                                stuck += 1
                                if stuck >= 3:
                                    break
                            else:
                                stuck = 0
                            prev_count = cur

                        # DOM fallback for items not caught by interceptor
                        product_cards = await target.all()
                        for card in product_cards:
                            try:
                                a_tag = card.locator("a[href*='-i.']").first
                                if await a_tag.count() == 0:
                                    a_tag = card.locator("a").first
                                if await a_tag.count() == 0:
                                    continue
                                href = await a_tag.get_attribute("href")
                                if not href:
                                    continue
                                m = re.search(r"-i\.(\d+)\.(\d+)", href) or re.search(r"i\.(\d+)\.(\d+)", href)
                                if not m:
                                    continue
                                shopid, itemid = int(m.group(1)), int(m.group(2))
                                if itemid in shop_products_intercepted:
                                    continue
                                card_text = await card.evaluate("node => node.innerText") or ""
                                name = ""
                                img_url = ""
                                img_tag = card.locator("img[alt]").first
                                if await img_tag.count() > 0:
                                    name = await img_tag.get_attribute("alt") or ""
                                # Extract image URL via JS: walk candidate lazy-load attrs,
                                # skip the 1×1 placeholder GIF that appears when 3rd-party
                                # cookies are blocked, then fall back to reconstructing the
                                # Shopee CDN URL from the product href (shopid/itemid path).
                                img_url = await card.evaluate("""(node) => {
                                    const PLACEHOLDER = 'data:image/gif;base64,R0lGODlh';
                                    const imgs = node.querySelectorAll('img');
                                    for (const img of imgs) {
                                        const attrs = ['data-src', 'data-ks-lazyload', 'data-lazy',
                                                        'data-original', 'data-srcset', 'src'];
                                        for (const attr of attrs) {
                                            const v = img.getAttribute(attr) || '';
                                            if (v && !v.startsWith(PLACEHOLDER) && !v.startsWith('data:')) {
                                                // srcset: take the first URL token
                                                const first = v.split(/[,\\s]/)[0].trim();
                                                if (first.startsWith('http') || first.startsWith('//')) {
                                                    return first.startsWith('//') ? 'https:' + first : first;
                                                }
                                            }
                                        }
                                    }
                                    return '';
                                }""") or ""
                                if not name:
                                    name = href.split("?")[0].split("/")[-1].replace("-", " ")
                                prices = re.findall(r"฿\s*([\d,]+(?:\.\d+)?)", card_text)
                                price_val = float(prices[0].replace(",", "")) if prices else 0.0
                                sold_text = await card.evaluate("""node => {
                                    let el = node.querySelector('div.truncate.text-shopee-black87.text-xs, div.text-shopee-black87');
                                    if (!el) {
                                        const divs = Array.from(node.querySelectorAll('div'));
                                        el = divs.find(d => /\\d.*sold|ขาย.*\\d|\\d.*ขาย/i.test(d.innerText.trim()));
                                    }
                                    return el ? el.innerText.trim() : '';
                                }""") or ""
                                shop_products_intercepted[itemid] = ProductModel(
                                    itemid=itemid, shopid=shopid, name=name.strip(),
                                    product_url=f"https://shopee.co.th{href}",
                                    price=price_val, price_original=price_val,
                                    ctime=datetime.fromtimestamp(0, tz=TZ_THAI),
                                    image_url=img_url,
                                    sold_total=parse_sold_count(sold_text),  # Convert the text into a number
                                    shop_location="",  
                                    collected_at=make_collected_at(),
                                )
                            except Exception:
                                pass

                        # Merge intercepted + DOM results for this page
                        new_rows_count = 0
                        for product in shop_products_intercepted.values():
                            row = _product_to_row(product)
                            row["shop_key"] = shop_key_str  # Inject the shop key
                            key = (str(row["itemid"]), str(row["shopid"]), str(row["product_url"]))
                            if key not in seen:
                                all_products.append(row)
                                seen.add(key)
                                new_rows_count += 1

                        print(f"   ✅ Page {current_page}: {new_rows_count} new products | Total: {len(all_products):,}")

                        if current_page % SHOP_CHECKPOINT_EVERY_PAGES == 0:
                            add_scrape_log(log_rows, scraper_name, "INFO", "Checkpoint", shop=shop_name, page=current_page)
                            save_scrape_checkpoint(all_products, "temp_shopee_shop_products", SHOP_DEDUPE_COLS, f"page {current_page}")

                        if current_page < max_pages:
                            next_btn = page.locator(".shopee-page-controller .shopee-icon-button--right").first
                            clicked = False
                            try:
                                if await next_btn.count() > 0 and await next_btn.is_visible() and await next_btn.is_enabled():
                                    await _move_mouse_randomly(page)
                                    await next_btn.hover()
                                    await page.wait_for_timeout(random.randint(200, 500))
                                    await next_btn.click(force=True)
                                    clicked = True
                            except Exception as e:
                                print(f"   ⚠️ Next button error: {e}")

                            if clicked:
                                next_page_num = current_page + 1
                                try:
                                    await page.wait_for_function(
                                        f"""() => {{
                                            const btn = document.querySelector('.shopee-page-controller .shopee-button-solid.shopee-button-solid--primary');
                                            return btn && btn.innerText.trim() === '{next_page_num}';
                                        }}""",
                                        timeout=15000,
                                    )
                                    await page.wait_for_timeout(random.randint(2000, 3500))
                                except Exception:
                                    next_url = f"{base_shop_url}?page={current_page}&sortBy=pop&tab=all#product_list"
                                    await page.goto(next_url, wait_until="domcontentloaded", timeout=60000)
                                    await page.wait_for_timeout(random.randint(3000, 5000))
                            else:
                                next_url = f"{base_shop_url}?page={current_page}&sortBy=pop&tab=all#product_list"
                                try:
                                    await page.goto(next_url, wait_until="domcontentloaded", timeout=60000)
                                    await page.wait_for_timeout(random.randint(3000, 5000))
                                except Exception as e:
                                    print(f"   ❌ URL fallback failed: {e}")
                                    break

                            if current_page % 5 == 0:
                                extra = random.uniform(2,5)
                                print(f"   ⏸️ Long pause {extra:.1f}s...")
                                await asyncio.sleep(extra)

                        current_page += 1
                        shop_products_intercepted.clear()

                    add_scrape_log(log_rows, scraper_name, "INFO", "Shop done",
                                   shop=shop_name, total=len(all_products))

                except Exception as e:
                    print(f"❌ [SKIP] Shop '{shop_name}': {e}")
                    failed_shops.append({"shop_url": shop_url, "error": str(e)})
                    add_scrape_log(log_rows, scraper_name, "ERROR", "Error scraping shop",
                                   shop_url=shop_url, error=str(e))
                    save_scrape_checkpoint(all_products, "temp_shopee_shop_products", SHOP_DEDUPE_COLS, "shop error")
                finally:
                    try:
                        page.remove_listener("response", handler)
                    except Exception:
                        pass

        finally:
            save_scrape_checkpoint(all_products, "temp_shopee_shop_products", SHOP_DEDUPE_COLS, "final backup")

    # Map raw data to the requested output format
    processed_products = []
    processed_products = []
    for row in all_products:
        discount_price = row.get("price", 0.0)
        
        # Robustly check all possible fields for the sold amount
        sold_count = row.get("sold_total", 0)
        if not sold_count:
            sold_count = row.get("sold_monthly", 0)
        if not sold_count and isinstance(row.get("shop_location"), str):
            sold_count = parse_sold_count(row.get("shop_location", ""))
        
        processed_products.append({
            "product_id": row.get("itemid"),
            "sku_id": "",  # Standard shop scrape doesn't yield variation SKU IDs
            "product_name": row.get("name"),
            "brand_name": row.get("brand"),
            "discount_price": discount_price,
            "original_price": row.get("price_original"),
            "sold_count": sold_count,
            "rating_score": row.get("rating_star"),
            "review_count": row.get("rating_count"),
            "in_stock": row.get("stock"),
            "is_sponsored": row.get("is_ads"),
            "shop_id": row.get("shopid"),
            "shop_name": row.get("shop_name"),
            "shop_key": row.get("shop_key", ""),
            "is_mall": row.get("is_official_shop"),
            "location": row.get("shop_location"),
            "product_url": row.get("product_url"),
            "image_url": row.get("image_url"),
            "source_platform": row.get("source_platform", "Shopee"),
            "collected_at": row.get("collected_at"),
            "sales_values": discount_price * sold_count
        })

    SHOP_OUTPUT_COLS = [
        "product_id", "sku_id", "product_name", "brand_name", "discount_price",
        "original_price", "sold_count", "rating_score", "review_count", "in_stock",
        "is_sponsored", "shop_id", "shop_name", "shop_key", "is_mall", "location",
        "product_url", "image_url", "source_platform", "collected_at", "sales_values"
    ]
    
    # Save the strictly formatted data
    df, _ = save_final_data(
        processed_products, 
        "shopee_shop_products", 
        ["product_id", "shop_id", "product_url"], 
        output_cols=SHOP_OUTPUT_COLS
    )
    save_failed_log(failed_shops, "failed_shops", scraper_name)
    return df


# ════════════════════════════════════════════════════════════════
# Scraper 2: Product Detail (Specifications + Description)
# ════════════════════════════════════════════════════════════════

async def run_product_detail(product_urls: List[str]) -> pd.DataFrame:
    """ดึง Specifications และ Product Description จากหน้าสินค้า"""
    scraper_name = "product_detail"
    all_details = load_existing_backup("temp_shopee_details", DETAIL_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    log_rows = []
    failed_urls = []
    done_urls = {str(r.get("product_url", "")) for r in all_details}

    print(f"📂 [SESSION] Loading: '{USER_DATA_DIR}'")
    context, page = await create_browser_context(block_images=False)
    async with context:
        try:
            for idx, url in enumerate(product_urls, start=1):
                if url in done_urls:
                    print(f"   ⏭️ Skip already scraped: {url}")
                    continue
                print("\n" + "-" * 60)
                print(f"[{idx}/{len(product_urls)}] Detail: {url}")

                success = False
                for attempt in range(5):
                    try:
                        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
                        await page.wait_for_timeout(random.randint(2500, 4500))

                        if await _is_captcha_detected(page):
                            print("🚨 Captcha detected on detail page")
                            recovered = await _handle_captcha(page, url)
                            if not recovered:
                                raise Exception("Captcha not recovered")

                        # Scroll until specs or description section is visible
                        for _ in range(9):
                            await _move_mouse_randomly(page)
                            await _human_like_scroll(page, random.randint(400, 700))
                            await page.wait_for_timeout(random.randint(600, 1000))
                            try:
                                found = await page.evaluate("""() =>
                                    document.body.innerText.includes('Product Description') ||
                                    document.body.innerText.includes('Product Specifications') ||
                                    document.body.innerText.includes('ข้อมูลจำเพาะ') ||
                                    document.body.innerText.includes('รายละเอียดสินค้า') ||
                                    document.querySelectorAll('div.ybxj32, label.q9bOvi, label').length > 0
                                """)
                                if found:
                                    break
                            except Exception:
                                pass

                        # Extract specs + description + image via JS
                        # Extract specs + description + image via JS
                        data = await page.evaluate("""() => {
                            const result = { specifications: {}, description: "", image_url: "" };

                            function extractRows(container) {
                                // Shopee's new layout uses <label> for spec keys
                                const labels = container.querySelectorAll("label");
                                if (labels.length > 0) {
                                    labels.forEach(labelEl => {
                                        const key = labelEl.innerText.trim();
                                        const valueEl = labelEl.nextElementSibling;
                                        if (!valueEl) return;
                                        if (key === "Category" || key === "หมวดหมู่") {
                                            const links = valueEl.querySelectorAll("a");
                                            result.specifications[key] = links.length > 0
                                                ? Array.from(links).map(a => a.innerText.trim()).filter(t => t).join(" > ")
                                                : valueEl.innerText.trim();
                                        } else {
                                            result.specifications[key] = valueEl.innerText.trim();
                                        }
                                    });
                                } else {
                                    // Fallback for older layouts
                                    container.querySelectorAll("div.ybxj32").forEach(row => {
                                        const labelEl = row.querySelector("h3");
                                        if (!labelEl) return;
                                        const key = labelEl.innerText.trim();
                                        const valueEl = labelEl.nextElementSibling;
                                        if (!valueEl) return;
                                        if (key === "Category" || key === "หมวดหมู่") {
                                            const links = valueEl.querySelectorAll("a");
                                            result.specifications[key] = links.length > 0
                                                ? Array.from(links).map(a => a.innerText.trim()).filter(t => t).join(" > ")
                                                : valueEl.innerText.trim();
                                        } else {
                                            result.specifications[key] = valueEl.innerText.trim();
                                        }
                                    });
                                }
                            }

                            let foundSpec = false, foundDesc = false;
                            
                            // Find all sections or generic containers by looking at h2 tags
                            document.querySelectorAll("h2").forEach(h2 => {
                                const title = h2.innerText.trim().toLowerCase();
                                const parent = h2.parentElement;
                                if (!parent) return;

                                if (!foundSpec && (title.includes("product specifications") || title.includes("ข้อมูลจำเพาะ") || title.includes("specifications"))) {
                                    extractRows(parent); 
                                    foundSpec = true;
                                }
                                
                                if (!foundDesc && (title.includes("product description") || title.includes("รายละเอียดสินค้า") || title.includes("description"))) {
                                    // The text might be in a nested div, or directly in the parent
                                    const contentDiv = parent.querySelector("div.e8lZp3, div.Gf4Ro0, span[style*='line-clamp']") || parent;
                                    let text = contentDiv.innerText.trim();
                                    
                                    // Clean up if the parent grabbed the h2 title text as well
                                    const rawTitle = h2.innerText.trim();
                                    if (text.startsWith(rawTitle)) {
                                        text = text.substring(rawTitle.length).trim();
                                    }
                                    result.description = text; 
                                    foundDesc = true;
                                }
                            });

                            if (Object.keys(result.specifications).length === 0) {
                                extractRows(document);
                            }

                            // Image Extraction targeting Shopee's new <picture> elements
                            const PLACEHOLDER = 'data:image/gif;base64,R0lGODlh';
                            const imgCandidates = [
                                document.querySelector('img.J3Az6e'),
                                document.querySelector('picture img'),
                                document.querySelector('div[class*="product-img"] img'),
                                document.querySelector('img[class*="product-image"]'),
                                ...Array.from(document.querySelectorAll('div[class*="pdp-"] img, div[class*="product"] img')).slice(0, 5),
                            ].filter(Boolean);
                            
                            for (const img of imgCandidates) {
                                const attrs = ['data-src', 'data-ks-lazyload', 'data-lazy', 'data-original', 'src'];
                                for (const attr of attrs) {
                                    const v = img.getAttribute(attr) || '';
                                    if (v && !v.startsWith(PLACEHOLDER) && !v.startsWith('data:') && v.startsWith('http')) {
                                        result.image_url = v.split('?')[0];
                                        break;
                                    }
                                }
                                if (result.image_url) break;
                            }

                            const s = result.specifications;
                            const knownAliases = new Set([
                                "Category","หมวดหมู่","Discount stock","Stock","คลัง","Other Stock",
                                "Brand","แบรนด์","Country of Origin","ประเทศต้นกำเนิด",
                                "Volume","ปริมาณ","Formulation","สูตร","Shelf Life","อายุการเก็บรักษา",
                                "Ships From","ส่งจาก","FDA Registration No.","หมายเลขใบอนุญาต/อย.",
                                "Ingredient Preference","Ingredient","ส่วนประกอบ"
                            ]);
                            const mapped = {};
                            mapped["Category"]           = s["Category"] || s["หมวดหมู่"] || "";
                            mapped["Discount stock"]     = s["Discount stock"] || s["Stock"] || s["คลัง"] || "";
                            mapped["Other Stock"]        = s["Other Stock"] || "";
                            mapped["Brand"]              = s["Brand"] || s["แบรนด์"] || "";
                            mapped["Country of Origin"]  = s["Country of Origin"] || s["ประเทศต้นกำเนิด"] || "";
                            mapped["Volume"]             = s["Volume"] || s["ปริมาณ"] || "";
                            mapped["Formulation"]        = s["Formulation"] || s["สูตร"] || "";
                            mapped["Shelf Life"]         = s["Shelf Life"] || s["อายุการเก็บรักษา"] || "";
                            mapped["Ships From"]         = s["Ships From"] || s["ส่งจาก"] || "";
                            mapped["Ingredient Preference"] = s["Ingredient Preference"] || s["Ingredient"] || s["ส่วนประกอบ"] || "Other";
                            mapped["FDA Registration No."]  = s["FDA Registration No."] || s["หมายเลขใบอนุญาต/อย."] || "Other";
                            mapped["Description"]        = result.description;
                            const otherParts = [];
                            Object.entries(s).forEach(([k, v]) => {
                                if (!knownAliases.has(k) && v) otherParts.push(k + ": " + v);
                            });
                            mapped["Other"] = otherParts.join(" | ");
                            result.specifications = mapped;
                            
                            return result;
                        }""")

                        specs = data.get("specifications", {})
                        if not specs:
                            if await _is_captcha_detected(page):
                                raise Exception("Captcha after empty specs")
                            raise Exception("Empty specs — page may not have loaded")

                        row = {
                            "product_url": url,
                            "image_url": data.get("image_url", ""),
                            **specs,
                            "collected_at": make_collected_at(),
                        }
                        all_details.append(row)
                        done_urls.add(url)
                        print(f"   ✅ [{idx}] Detail scraped | specs={len(specs)} fields")
                        success = True
                        break

                    except Exception as e:
                        err = str(e).splitlines()[0]
                        print(f"   ⚠️ Attempt {attempt + 1}/{5}: {err}")
                        if attempt < 4:
                            await asyncio.sleep(random.uniform(5.0, 8.0))

                if not success:
                    failed_urls.append({"product_url": url, "error": "Max retries exceeded"})
                    add_scrape_log(log_rows, scraper_name, "ERROR", "Max retries exceeded", product_url=url)

                if idx % DETAIL_CHECKPOINT_EVERY_URLS == 0:
                    add_scrape_log(log_rows, scraper_name, "INFO", "Checkpoint", url_index=idx)
                    save_scrape_checkpoint(all_details, "temp_shopee_details", DETAIL_DEDUPE_COLS, f"every {DETAIL_CHECKPOINT_EVERY_URLS} urls")

                await asyncio.sleep(random.uniform(1.0, 2.5))

        finally:
            save_scrape_checkpoint(all_details, "temp_shopee_details", DETAIL_DEDUPE_COLS, "final backup")

    df, _ = save_final_data(all_details, "shopee_product_detail", DETAIL_DEDUPE_COLS)
    save_failed_log(failed_urls, "failed_details", scraper_name)
    return df


# ════════════════════════════════════════════════════════════════
# Scraper 3: Reviews — With Comments
# ════════════════════════════════════════════════════════════════

async def run_product_reviews_with_comments(product_urls: List[str]) -> pd.DataFrame:
    """ดึงรีวิวที่มี comment จากปุ่ม 'with comments' filter"""
    global with_comments_count_overflow
    scraper_name = "reviews"
    all_reviews = load_existing_backup("temp_shopee_reviews_comments", REVIEW_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    log_rows = []
    failed_urls = []
    seen = {
        (str(r.get("product_url", "")), str(r.get("user_name", "")),
         str(r.get("comment_date", "")), str(r.get("comment", "")))
        for r in all_reviews
    }
    MAX_CAPTCHA_RETRY = 8
    filter_text = "with comments"

    print(f"📂 [SESSION] Loading: '{USER_DATA_DIR}'")
    context, page = await create_browser_context(block_images=False)
    async with context:
        try:
            for idx, url in enumerate(product_urls, start=1):
                print("\n" + "-" * 60)
                print(f"[{idx}/{len(product_urls)}] Reviews (with comments): {url}")

                try:
                    reopen_ok = await _human_reopen_product(page, url, filter_text)
                    if not reopen_ok or await _is_captcha_detected(page):
                        recovered = await _handle_captcha(page, url)
                        if not recovered:
                            failed_urls.append({"product_url": url, "error": "Captcha not recovered"})
                            add_scrape_log(log_rows, scraper_name, "ERROR", "Captcha not recovered", product_url=url)
                            continue
                        for _ in range(12):
                            await _human_like_scroll(page, random.randint(500, 750))
                            await page.wait_for_timeout(random.randint(700, 1300))
                            if await page.query_selector(".product-rating-overview__filters"):
                                break

                    # Wait for filter section
                    filter_container = page.locator(".product-rating-overview__filters").first
                    try:
                        await filter_container.wait_for(state="visible", timeout=20000)
                        await filter_container.scroll_into_view_if_needed()
                        await page.wait_for_timeout(random.randint(1500, 3000))
                    except Exception as e:
                        add_scrape_log(log_rows, scraper_name, "WARNING", "Filter section not visible", product_url=url, error=str(e))
                        failed_urls.append({"product_url": url, "error": "Filter section timeout"})
                        continue

                    # Click "with comments" button
                    comment_btn = await _find_review_filter_button(page, filter_text)
                    if comment_btn is None:
                        add_scrape_log(log_rows, scraper_name, "WARNING", "with comments button not found", product_url=url)
                        failed_urls.append({"product_url": url, "error": "Button not found"})
                        continue

                    await _close_shopee_popups(page)
                    await comment_btn.wait_for(state="visible", timeout=10000)
                    btn_label = (await comment_btn.inner_text()).strip()

                    m = re.search(r"\(([\d\.]+)([kKmM]?)\)", btn_label)
                    if not m:
                        add_scrape_log(log_rows, scraper_name, "INFO", "No count on button — skip", product_url=url)
                        continue

                    num_val = float(m.group(1))
                    unit = m.group(2).lower()
                    if unit == "k":
                        total_count = int(num_val * 1_000)
                    elif unit == "m":
                        total_count = int(num_val * 1_000_000) 
                    else:
                        total_count = int(num_val)

                    if total_count == 0:
                        add_scrape_log(log_rows, scraper_name, "INFO", "0 reviews — skip", product_url=url)
                        continue

                    if total_count > 3000:
                        with_comments_count_overflow = True
                        add_scrape_log(log_rows, scraper_name, "INFO",
                                       f"with comments > 3000 ({total_count}) — use run_product_reviews_by_stars",
                                       product_url=url)
                        continue

                    max_pages = min(math.ceil(total_count / 6), 2000)
                    print(f"   📊 {btn_label} → {total_count} reviews ({max_pages} pages)")

                    await _move_mouse_randomly(page)
                    await page.wait_for_timeout(random.randint(400, 900))
                    await comment_btn.click(force=True, timeout=10000)
                    await page.wait_for_timeout(random.randint(2500, 4000))

                    page_num = 0
                    consecutive_captcha = 0
                    product_reviews = []

                    while True:
                        page_num += 1
                        print(f"\n   📄 Review page {page_num}/{max_pages}")

                        if await _is_captcha_detected(page):
                            consecutive_captcha += 1
                            if consecutive_captcha >= MAX_CAPTCHA_RETRY:
                                add_scrape_log(log_rows, scraper_name, "ERROR", "Too many captchas", product_url=url)
                                break
                            recovered = await _handle_captcha(page, url)
                            if not recovered:
                                break
                            # After manual captcha recovery, re-open the filter and start from page 1
                            for _ in range(12):
                                try:
                                    await page.wait_for_selector(".product-rating-overview__filters", timeout=5000)
                                    cbtn = await _find_review_filter_button(page, filter_text)
                                    if cbtn is not None:
                                        await _close_shopee_popups(page)
                                        try:
                                            await cbtn.click(force=True, timeout=10000)
                                        except Exception:
                                            try:
                                                await cbtn.evaluate("node => node.click()")
                                            except Exception:
                                                pass
                                        await page.wait_for_timeout(random.randint(2500, 4000))
                                        break
                                except Exception:
                                    await asyncio.sleep(1)
                            # reset pagination to start from first page
                            page_num = 0
                            consecutive_captcha = 0
                            continue
                        else:
                            consecutive_captcha = 0

                        await _human_like_scroll(page, random.randint(500, 800))
                        await page.wait_for_timeout(random.randint(2500, 4000))

                        page_revs = await _parse_reviews_on_page(page, url)
                        for r in page_revs:
                            row = _review_to_row(r)
                            key = (str(row["product_url"]), str(row["user_name"]),
                                   str(row["comment_date"]), str(row["comment"]))
                            if key not in seen:
                                product_reviews.append(row)
                                all_reviews.append(row)
                                seen.add(key)

                        if not page_revs:
                            print("   ⚠️ No reviews on this page — stop")
                            break
                        if page_num >= max_pages:
                            break

                        # Find next pagination button with better selectors
                        next_btn = None
                        for next_sel in (
                            ".shopee-icon-button.shopee-icon-button--right:not([disabled])",
                            "button[aria-label*='next']:not([disabled])",
                            "button[title*='Next']:not([disabled])",
                            ".shopee-icon-button.shopee-icon-button--right",
                        ):
                            candidate = page.locator(next_sel).first
                            if await candidate.count() > 0:
                                try:
                                    if await candidate.is_visible(timeout=2000):
                                        is_enabled = await candidate.evaluate("node => !node.disabled && node.offsetParent !== null")
                                        if is_enabled:
                                            next_btn = candidate
                                            print(f"   ✅ Found next button using: {next_sel}")
                                            break
                                except Exception:
                                    continue

                        if next_btn is None:
                            print("   ⚠️ No next button found")
                            break

                        await _move_mouse_randomly(page)
                        await page.wait_for_timeout(random.randint(500, 1200))
                        try:
                            await next_btn.click(force=True, timeout=15000)
                        except Exception as e:
                            print(f"   ⚠️ Next button click failed: {e}")
                            break
                        await page.evaluate(f"window.scrollBy(0, -{random.randint(400, 600)})")
                        await page.wait_for_timeout(random.randint(1800, 3500))

                        if page_num % 5 == 0:
                            extra = random.uniform(2, 5)
                            print(f"   ⏸️ Long pause {extra:.1f}s...")
                            await asyncio.sleep(extra)

                        if page_num % REVIEW_CHECKPOINT_EVERY_PAGES == 0:
                            save_scrape_checkpoint(all_reviews, "temp_shopee_reviews_comments", REVIEW_DEDUPE_COLS, f"page {page_num}")

                    print(f"   ✅ Got {len(product_reviews)} reviews for this product")

                except Exception as e:
                    print(f"   ❌ [ERROR] {e}")
                    failed_urls.append({"product_url": url, "error": str(e)})
                    add_scrape_log(log_rows, scraper_name, "ERROR", "Error scraping reviews", product_url=url, error=str(e))
                    save_scrape_checkpoint(all_reviews, "temp_shopee_reviews_comments", REVIEW_DEDUPE_COLS, "error")

        finally:
            save_scrape_checkpoint(all_reviews, "temp_shopee_reviews_comments", REVIEW_DEDUPE_COLS, "final backup")

    REVIEW_OUTPUT_COLS = ["product_url", "user_name", "comment_date", "option", "variation",
                          "comment", "rating_star", "source", "collected_at"]
    df, _ = save_final_data(all_reviews, "shopee_reviews_with_comments", REVIEW_DEDUPE_COLS, output_cols=REVIEW_OUTPUT_COLS)
    save_failed_log(failed_urls, "failed_reviews_comments", scraper_name)
    return df[REVIEW_OUTPUT_COLS] if not df.empty else df


# ════════════════════════════════════════════════════════════════
# Scraper 4: Reviews — By Stars
# ════════════════════════════════════════════════════════════════

async def run_product_reviews_by_stars(product_urls: List[str]) -> pd.DataFrame:
    """ดึงรีวิวแยกตาม star rating (1–5 ดาว)"""
    scraper_name = "reviews"
    all_reviews = load_existing_backup("temp_shopee_reviews_by_stars", REVIEW_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    log_rows = []
    failed_urls = []
    seen = {
        (str(r.get("product_url", "")), str(r.get("user_name", "")),
         str(r.get("comment_date", "")), str(r.get("comment", "")))
        for r in all_reviews
    }
    STAR_FILTERS = [5, 4, 3, 2, 1]
    MAX_CAPTCHA_RETRY = 8

    print(f"📂 [SESSION] Loading: '{USER_DATA_DIR}'")
    context, page = await create_browser_context(block_images=False)
    async with context:
        try:
            for idx, url in enumerate(product_urls, start=1):
                print("\n" + "=" * 60)
                print(f"[{idx}/{len(product_urls)}] Reviews (by stars): {url}")
                session_blocked = False

                for star in STAR_FILTERS:
                    filter_text = f"{star} star"
                    print(f"\n{'='*50}\n⭐ Star {star}...")

                    if session_blocked:
                        cooldown = random.uniform(180.0, 300.0)
                        print(f"🔴 Session blocked — cooling down {cooldown/60:.1f} min...")
                        await asyncio.sleep(cooldown)
                        session_blocked = False

                    reopen_ok = await _human_reopen_product(page, url, filter_text)
                    if not reopen_ok or await _is_captcha_detected(page):
                        recovered = await _handle_captcha(page, url)
                        if not recovered:
                            session_blocked = True
                            continue
                        for _ in range(12):
                            await _human_like_scroll(page, random.randint(500, 750))
                            await page.wait_for_timeout(random.randint(700, 1300))
                            if await page.query_selector(".product-rating-overview__filters"):
                                break

                    try:
                        fc = page.locator(".product-rating-overview__filters").first
                        await fc.wait_for(state="visible", timeout=20000)
                        await fc.scroll_into_view_if_needed()
                        await page.wait_for_timeout(random.randint(1500, 3000))
                    except Exception as e:
                        add_scrape_log(log_rows, scraper_name, "WARNING", "Filter section not visible",
                                       product_url=url, star=star, error=str(e))
                        session_blocked = True
                        continue

                    # Find and click the star button
                    star_btn = await _find_review_filter_button(page, filter_text)
                    if star_btn is None:
                        add_scrape_log(log_rows, scraper_name, "WARNING", "Star button not found",
                                       product_url=url, star=star)
                        continue

                    await _close_shopee_popups(page)
                    await star_btn.wait_for(state="visible", timeout=10000)
                    btn_label = (await star_btn.inner_text()).strip()

                    m = re.search(r"\(([\d\.]+)([kKmM]?)\)", btn_label)
                    if not m:
                        add_scrape_log(log_rows, scraper_name, "INFO", "No count on star button — skip",
                                       product_url=url, star=star)
                        continue

                    num_val = float(m.group(1))
                    unit = m.group(2).lower()
                    if unit == "k":
                        total_count = int(num_val * 1_000)
                    elif unit == "m":
                        total_count = int(num_val * 1_000_000)
                    else:
                        total_count = int(num_val)

                    if total_count == 0:
                        add_scrape_log(log_rows, scraper_name, "INFO", "0 reviews — skip", product_url=url, star=star)
                        continue

                    max_pages = min(math.ceil(total_count / 6), 2000)
                    print(f"   📊 {btn_label} → {total_count} reviews ({max_pages} pages)")

                    try:
                        await star_btn.hover()
                        await page.wait_for_timeout(random.randint(300, 700))
                    except Exception:
                        pass
                    await _move_mouse_randomly(page)
                    await page.wait_for_timeout(random.randint(400, 900))
                    await star_btn.click(force=True, timeout=10000)
                    await page.wait_for_timeout(random.randint(2500, 4000))

                    page_num = 0
                    consecutive_captcha = 0
                    star_reviews = []

                    while True:
                        page_num += 1
                        print(f"\n   📄 Page {page_num}/{max_pages} (⭐{star})")

                        if await _is_captcha_detected(page):
                            consecutive_captcha += 1
                            if consecutive_captcha >= MAX_CAPTCHA_RETRY:
                                session_blocked = True
                                break
                            recovered = await _handle_captcha(page, url)
                            if not recovered:
                                # try to reopen, but if still blocked mark session and continue
                                reopen_ok = await _human_reopen_product(page, url, filter_text)
                                if not reopen_ok or await _is_captcha_detected(page):
                                    if consecutive_captcha >= MAX_CAPTCHA_RETRY:
                                        session_blocked = True
                                        break
                                    await page.wait_for_timeout(random.randint(5000, 10000))
                                    continue
                                # try to re-acquire filters
                                try:
                                    fc2 = page.locator(".product-rating-overview__filters").first
                                    await fc2.wait_for(state="visible", timeout=15000)
                                    await fc2.scroll_into_view_if_needed()
                                    await page.wait_for_timeout(random.randint(1500, 3000))
                                except Exception:
                                    session_blocked = True
                                    break
                                consecutive_captcha = 0
                                continue
                            # recovered True: reapply the star filter and restart from page 1
                            for _ in range(12):
                                try:
                                    await page.wait_for_selector(".product-rating-overview__filters", timeout=5000)
                                    star_btn2 = await _find_review_filter_button(page, filter_text)
                                    if star_btn2 is not None:
                                        await _close_shopee_popups(page)
                                        try:
                                            await star_btn2.click(force=True, timeout=10000)
                                        except Exception:
                                            try:
                                                await star_btn2.evaluate("node => node.click()")
                                            except Exception:
                                                pass
                                        await page.wait_for_timeout(random.randint(2500, 4000))
                                        break
                                except Exception:
                                    await asyncio.sleep(1)
                            page_num = 0
                            consecutive_captcha = 0
                            continue
                        else:
                            consecutive_captcha = 0

                        await _human_like_scroll(page, random.randint(500, 800))
                        await page.wait_for_timeout(random.randint(2500, 4000))

                        page_revs = await _parse_reviews_on_page(page, url)
                        for r in page_revs:
                            row = _review_to_row(r)
                            row["star_group"] = star
                            row["filter_label"] = btn_label
                            key = (str(row["product_url"]), str(row["user_name"]),
                                   str(row["comment_date"]), str(row["comment"]))
                            if key not in seen:
                                star_reviews.append(row)
                                all_reviews.append(row)
                                seen.add(key)

                        if not page_revs:
                            print("   ⚠️ No reviews — stop")
                            break
                        if page_num >= max_pages:
                            break

                        # Find next pagination button with better selectors
                        next_btn = None
                        for next_sel in (
                            ".shopee-icon-button.shopee-icon-button--right:not([disabled])",
                            "button[aria-label*='next']:not([disabled])",
                            "button[title*='Next']:not([disabled])",
                            ".shopee-icon-button.shopee-icon-button--right",
                        ):
                            candidate = page.locator(next_sel).first
                            if await candidate.count() > 0:
                                try:
                                    if await candidate.is_visible(timeout=2000):
                                        is_enabled = await candidate.evaluate("node => !node.disabled && node.offsetParent !== null")
                                        if is_enabled:
                                            next_btn = candidate
                                            print(f"   ✅ Found next button using: {next_sel}")
                                            break
                                except Exception:
                                    continue

                        if next_btn is None:
                            print("   ⚠️ No next button found")
                            break

                        try:
                            await next_btn.hover()
                            await page.wait_for_timeout(random.randint(200, 500))
                        except Exception:
                            pass
                        await _move_mouse_randomly(page)
                        await page.wait_for_timeout(random.randint(500, 1200))
                        try:
                            await next_btn.click(force=True, timeout=15000)
                        except Exception as e:
                            print(f"   ⚠️ Next button click failed: {e}")
                            break
                        await page.evaluate(f"window.scrollBy(0, -{random.randint(400, 600)})")
                        await page.wait_for_timeout(random.randint(1800, 3500))

                        if page_num % 5 == 0:
                            extra = random.uniform(6, 12)
                            print(f"   ⏸️ Pause {extra:.1f}s...")
                            await asyncio.sleep(extra)

                        if page_num % REVIEW_CHECKPOINT_EVERY_PAGES == 0:
                            save_scrape_checkpoint(all_reviews, "temp_shopee_reviews_by_stars", REVIEW_DEDUPE_COLS, f"star{star} page{page_num}")

                    print(f"   ✅ ⭐{star}: {len(star_reviews)} reviews collected")

                    if star > 1 and not session_blocked:
                        inter = random.uniform(8.0, 15.0)
                        print(f"\n⏸️ Inter-star pause {inter:.1f}s...")
                        await asyncio.sleep(inter)

        finally:
            save_scrape_checkpoint(all_reviews, "temp_shopee_reviews_by_stars", REVIEW_DEDUPE_COLS, "final backup")

    REVIEW_OUTPUT_COLS = ["product_url", "user_name", "comment_date", "option", "variation",
                          "comment", "rating_star", "star_group", "filter_label", "source", "collected_at"]
    df, _ = save_final_data(all_reviews, "shopee_reviews_by_stars", REVIEW_DEDUPE_COLS, output_cols=REVIEW_OUTPUT_COLS)
    save_failed_log(failed_urls, "failed_reviews_by_stars", scraper_name)
    return df[[c for c in REVIEW_OUTPUT_COLS if c in df.columns]] if not df.empty else df


# ════════════════════════════════════════════════════════════════
# Scraper 5: Search by Keyword
# ════════════════════════════════════════════════════════════════

async def run_search_keyword(keywords: List[str], max_pages: int = 5) -> pd.DataFrame:
    """ดึงสินค้าจาก Shopee search ผ่าน API intercept + requests fallback"""
    scraper_name = "search_keyword"
    all_products = load_existing_backup("temp_shopee_search", SEARCH_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    log_rows = []
    failed_keywords = []
    seen = {
        (str(r.get("search_keyword", "")), str(r.get("itemid", "")),
         str(r.get("shopid", "")), str(r.get("product_url", "")))
        for r in all_products
    }

    print(f"📂 [SESSION] Loading: '{USER_DATA_DIR}'")
    context, page = await create_browser_context(block_images=True)
    async with context:
        try:
            for kw_idx, keyword in enumerate(keywords, start=1):
                print("\n" + "-" * 60)
                print(f"[{kw_idx}/{len(keywords)}] Keyword: '{keyword}'")

                intercepted_pages: dict = {}
                last_token: dict = {"value": None}
                browser_cookies: dict = {}

                async def _on_request(req):
                    if "api/v4/search/search_items" in req.url:
                        token = req.headers.get("af-ac-enc-dat")
                        if token:
                            last_token["value"] = token

                async def _on_response(res):
                    if "api/v4/search/search_items" in res.url:
                        try:
                            data = await res.json()
                            items = data.get("items")
                            if items:
                                # Extract page number from URL
                                m = re.search(r"newest=(\d+)", res.url)
                                newest = int(m.group(1)) if m else 0
                                pg = newest // 60 + 1
                                if pg not in intercepted_pages:
                                    intercepted_pages[pg] = []
                                intercepted_pages[pg].extend(items)
                        except Exception:
                            pass

                page.on("request", _on_request)
                page.on("response", _on_response)

                try:
                    # Navigate to Shopee first, then search
                    print("🌐 Navigating to Shopee homepage...")
                    await page.goto("https://shopee.co.th", wait_until="domcontentloaded", timeout=60000)
                    await asyncio.sleep(random.uniform(6, 10))

                    search_input = "input.shopee-searchbar-input__input"
                    search_button = "button.btn-solid-primary"
                    typed = False
                    try:
                        print(f"⌨️  Typing keyword: {keyword}")
                        await page.click(search_input)
                        await asyncio.sleep(random.uniform(1.5, 2.5))
                        for char in keyword:
                            await page.type(search_input, char, delay=random.randint(50, 200))
                        await asyncio.sleep(random.uniform(7, 12))
                        await page.hover(search_button)
                        await asyncio.sleep(random.uniform(1.5, 2.5))
                        await page.click(search_button)
                        await page.wait_for_load_state("domcontentloaded")
                        await asyncio.sleep(5)
                        typed = True
                    except Exception as e:
                        print(f"⚠️ Search type failed: {e} — fallback goto")
                        await page.goto(
                            f"https://shopee.co.th/search?keyword={quote(keyword)}",
                            wait_until="domcontentloaded", timeout=30000
                        )
                        await asyncio.sleep(5)

                    # Read total pages
                    total_pages_found = 1
                    try:
                        await page.wait_for_selector(".shopee-mini-page-controller__total", timeout=5000)
                        total_pages_found = int(await page.inner_text(".shopee-mini-page-controller__total"))
                        print(f"📑 Found {total_pages_found} pages (scraping up to {max_pages})")
                    except Exception:
                        await page.mouse.wheel(0, 2000)
                        await page.wait_for_timeout(3000)
                        try:
                            total_pages_found = int(await page.inner_text(".shopee-mini-page-controller__total"))
                        except Exception:
                            print("⚠️ Pagination not found — assuming 1 page")

                    total_pages_capped = min(total_pages_found, max_pages)

                    for current_pg in range(1, total_pages_capped + 1):
                        print(f"\n📄 Page {current_pg}/{total_pages_capped}")
                        if current_pg not in intercepted_pages:
                            print("🖱️ Scrolling to trigger API...")
                            for _ in range(8):
                                await page.mouse.wheel(0, 600)
                                await page.wait_for_timeout(1200)
                                if current_pg in intercepted_pages:
                                    break

                        items = intercepted_pages.get(current_pg, [])
                        print(f"   ⚡ {len(items)} items intercepted")

                        new_count = 0
                        for item_wrap in items:
                            if not item_wrap:
                                continue
                            try:
                                product = _map_product(item_wrap)
                                row = _product_to_row(product)
                                row["search_keyword"] = keyword
                                key = (keyword, str(row["itemid"]), str(row["shopid"]), str(row["product_url"]))
                                if key not in seen:
                                    all_products.append(row)
                                    seen.add(key)
                                    new_count += 1
                            except Exception:
                                pass

                        print(f"   > Page {current_pg}: +{new_count} new products | Total: {len(all_products):,}")

                        pages_done = current_pg
                        if pages_done % SEARCH_CHECKPOINT_EVERY_PAGES == 0 or current_pg == total_pages_capped:
                            add_scrape_log(log_rows, scraper_name, "INFO", "Checkpoint",
                                           keyword=keyword, page=current_pg)
                            save_scrape_checkpoint(all_products, "temp_shopee_search", SEARCH_DEDUPE_COLS, f"page {current_pg}")

                        if current_pg < total_pages_capped:
                            try:
                                next_btn = page.locator(".shopee-mini-page-controller__next-btn").first
                                if await next_btn.is_enabled():
                                    await next_btn.click()
                                    await page.wait_for_timeout(6000)
                                else:
                                    print("   ⛔ Next button disabled — stop")
                                    break
                            except Exception as e:
                                print(f"   ⚠️ Next button error: {e} — stop")
                                break

                    # Fallback: pages where API wasn't intercepted
                    missing = [pg for pg in range(1, total_pages_capped + 1) if pg not in intercepted_pages or not intercepted_pages[pg]]
                    if missing and last_token["value"]:
                        print(f"\n🔄 Requests fallback for pages: {missing}")
                        browser_cookies = {c["name"]: c["value"] for c in await context.cookies()}
                        session = requests.Session()
                        session.cookies.update(browser_cookies)
                        headers = {
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/136.0.0.0 Safari/537.36",
                            "Accept": "application/json",
                            "Accept-Language": "th-TH,th;q=0.9,en;q=0.8",
                            "Referer": f"https://shopee.co.th/search?keyword={quote(keyword)}",
                            "x-api-source": "pc",
                            "af-ac-enc-dat": last_token["value"],
                            "x-shopee-language": "th",
                            "x-requested-with": "XMLHttpRequest",
                        }
                        limit = 60
                        for pg in missing:
                            newest = (pg - 1) * limit
                            params = {
                                "by": "relevancy", "keyword": keyword,
                                "limit": str(limit), "newest": str(newest),
                                "order": "desc", "page_type": "search",
                                "scenario": "PAGE_GLOBAL_SEARCH", "version": "2",
                            }
                            try:
                                res = session.get(
                                    "https://shopee.co.th/api/v4/search/search_items",
                                    headers=headers, params=params, timeout=15,
                                )
                                if res.status_code == 200:
                                    for item_wrap in (res.json().get("items") or []):
                                        if not item_wrap:
                                            continue
                                        try:
                                            product = _map_product(item_wrap)
                                            row = _product_to_row(product)
                                            row["search_keyword"] = keyword
                                            key = (keyword, str(row["itemid"]), str(row["shopid"]), str(row["product_url"]))
                                            if key not in seen:
                                                all_products.append(row)
                                                seen.add(key)
                                        except Exception:
                                            pass
                                    await asyncio.sleep(random.uniform(2, 4))
                            except Exception as e:
                                add_scrape_log(log_rows, scraper_name, "WARNING", "Fallback error", keyword=keyword, page=pg, error=str(e))

                    print(f"   >>> Collected for '{keyword}': Total so far {len(all_products):,}")

                except Exception as e:
                    print(f"❌ [SKIP] Keyword '{keyword}': {e}")
                    failed_keywords.append({"keyword": keyword, "error": str(e)})
                    add_scrape_log(log_rows, scraper_name, "ERROR", "Error", keyword=keyword, error=str(e))
                    save_scrape_checkpoint(all_products, "temp_shopee_search", SEARCH_DEDUPE_COLS, "keyword error")
                finally:
                    page.remove_listener("request", _on_request)
                    page.remove_listener("response", _on_response)
                    intercepted_pages.clear()

        finally:
            save_scrape_checkpoint(all_products, "temp_shopee_search", SEARCH_DEDUPE_COLS, "final backup")

    df, _ = save_final_data(all_products, "shopee_search", SEARCH_DEDUPE_COLS)
    save_failed_log(failed_keywords, "failed_keywords", scraper_name)
    return df