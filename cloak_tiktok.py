"""
cloak_tiktok.py
────────────────────────────────────────────────────────────────
TikTok Shop product scraper (CloakBrowser + BeautifulSoup) — same public
entry-points / output format as cloak_konvy.py and cloak_watsons.py so it
plugs straight into scrap_agent.py.

⚠️  TikTok Shop can ONLY be scraped from a PRODUCT URL.
    There is no keyword search and no shop / brand listing scrape here
    (so no "action 1" / "action 2" in scrap_agent.py). Paste product URLs
    (…/pdp/<slug>/<product_id>) or load them from a file / the memory JSON.

Install:
    pip install cloakbrowser beautifulsoup4 lxml pandas openpyxl

Public entry-points (async, same shape as the other platforms):
  run_product_detail(product_urls, df_product)  → pd.DataFrame
        one row per product: information + description in one pass
        (title, price, seller, sold, rating, variants, stock, description…)
  run_product_reviews(product_urls, df_product) → pd.DataFrame
        one row per review, standard comment schema:
        comment_date, option, comment, product_url, product_name,
        rating_star, source, collected_at
  run_product_review = run_product_reviews      (alias, mirrors konvy naming)

Low-level scrapers (each takes a Playwright `page` already on a product page):
  get_information(page)  -> sticky info panel
  get_description(page)  -> "Product description" expandable section
  get_review(page)       -> #pdp-review-section (clicks "Next" page by page)

Every get_* grabs the element's HTML from the live page and hands it to a
pure parser (parse_*_html), so the parsers can also be tested on a saved
HTML file:   python cloak_tiktok.py --html page.html

Standalone testing:
  python cloak_tiktok.py "<URL>"                    # raw JSON (information/description/reviews)
  python cloak_tiktok.py "<URL>" --mode detail      # run_product_detail()  -> xlsx/csv
  python cloak_tiktok.py "<URL>" --mode reviews     # run_product_reviews() -> xlsx/csv
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd
from bs4 import BeautifulSoup, Tag

# ════════════════════════════════════════════════════════════════
# Directories & Config  (same layout as the other platforms)
# ════════════════════════════════════════════════════════════════
OUTPUT_DIR = "./tiktok/collected_data"
TEMP_DIR = "./tiktok/collected_data/temp"
LOG_DIR = "./tiktok/log"
SESSION_DIR = "./tiktok/browser_session"

REQUEST_DELAY_MIN = 1.5
REQUEST_DELAY_MAX = 4.0
CHECKPOINT_EVERY_PRODUCTS = 10
RESUME_FROM_BACKUP = True

# Hard ceilings per product — guard against a stalled page / captcha hanging the run.
PRODUCT_DETAIL_TIMEOUT = 120
PRODUCT_REVIEW_TIMEOUT = 3600  # ~126 pages for a 377-review product

for _folder in (OUTPUT_DIR, TEMP_DIR, LOG_DIR):
    Path(_folder).mkdir(parents=True, exist_ok=True)

TZ_THAI = timezone(timedelta(hours=7))

DETAIL_DEDUPE_COLS = ["product_url"]
# TikTok reviews have no id and masked names -> rows are NOT deduped (a re-scraped URL replaces its old rows)
REVIEW_DEDUPE_COLS = None

PRODUCT_OUTPUT_COLS = [
    "product_name", "brand_name", "product_size", "sold_count",
    "product_url", "image_url", "sales_values", "source_platform",
    "collected_at",
]
COMMENT_OUTPUT_COLS = [
    "comment_date", "option", "comment", "product_url", "product_name",
    "rating_star", "source", "collected_at",
]

# --------------------------------------------------------------------------- #
# Selectors (taken from the saved page layout)
# --------------------------------------------------------------------------- #
REVIEW_SELECTOR = "#pdp-review-section"
DESCRIPTION_SELECTOR = ".expandableSection-AfpLUG"
# The CSS-module hash suffix (-AfpLUG) changes between TikTok deployments.
DESCRIPTION_FALLBACK_SELECTOR = "[class*='expandableSection-']"
INFO_SELECTOR = "div.sticky.h-full.overflow-y-auto.max-h-screen.pl-16"

# The pager is: [Previous] [1 2 3 ... 126] [Next]. "Next" is located by POSITION
# (last child of the pager row), not by its text, so it works in any page language.
REVIEWS_PER_PAGE = 3  # TikTok shows 3 reviews per page
NEXT_SELECTOR = (
    f"{REVIEW_SELECTOR} div.flex.gap-12:has(> div.flex.gap-6 > div.w-32.h-32) > div:last-child"
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(msg: str, level: str = "INFO") -> None:
    """Timestamped terminal message so every action is visible while the scraper runs."""
    print(f"[{datetime.now(TZ_THAI).strftime('%H:%M:%S')}] [{level:<5}] {msg}", flush=True)


def _make_timestamp() -> str:
    return datetime.now(TZ_THAI).strftime("%Y%m%d_%H%M")


def _scraped_date() -> str:
    return datetime.now(TZ_THAI).strftime("%d/%m/%Y")


def _collected_at() -> str:
    return datetime.now(TZ_THAI).strftime("%Y-%m-%d %H:%M:%S")


def _text(el: Optional[Tag]) -> Optional[str]:
    """Clean text of a tag, or None."""
    if el is None:
        return None
    t = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
    return t or None


def _to_int(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    m = re.search(r"[\d,]+", s)
    if not m:
        return None
    digits = m.group().replace(",", "")
    return int(digits) if digits else None


def _to_float(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    m = re.search(r"\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def _to_number(val) -> float:
    """Best-effort numeric coercion (same behaviour as the other platforms)."""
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


_COUNT_MULT = {
    "k": 1_000, "m": 1_000_000, "b": 1_000_000_000,
    "พัน": 1_000, "หมื่น": 10_000, "แสน": 100_000, "ล้าน": 1_000_000,
}


def _parse_count(raw) -> float:
    """'จำหน่ายไป 26.2K' -> 26200 · '1.2M sold' -> 1200000 · '3,450' -> 3450 · '1.5 หมื่น' -> 15000."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|m|b|พัน|หมื่น|แสน|ล้าน)?", s, re.I)
    if not m:
        return 0.0
    mult = _COUNT_MULT.get((m.group(2) or "").lower(), 1)
    return round(float(m.group(1)) * mult)


_SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kg|g|gm|gram|grams|ml|l|oz|กรัม|กก\.?|มล\.?|มิลลิลิตร|ลิตร)(?![a-z])",
    re.I,
)


def _extract_size(title: Optional[str]) -> str:
    """TikTok has no attribute box — pull '9g' / '50 ml' out of the product title instead."""
    if not title:
        return ""
    m = _SIZE_RE.search(title)
    return f"{m.group(1)} {m.group(2)}".strip() if m else ""


def _product_id_from_url(url: str) -> str:
    """…/pdp/<slug>/1729428717684754935?source=…  ->  1729428717684754935"""
    m = re.search(r"/pdp/(?:[^/?#]+/)?(\d{8,})", url or "")
    if m:
        return m.group(1)
    ids = re.findall(r"\d{8,}", (url or "").split("?")[0])
    return ids[-1] if ids else ""


def _soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    return soup


# --------------------------------------------------------------------------- #
# Page grabbing (async)
# --------------------------------------------------------------------------- #
async def _outer_html(page, selector: str, timeout: int = 20_000) -> str:
    """Wait for `selector`, scroll it into view (lazy content) and return its outerHTML."""
    loc = page.locator(selector).first
    await loc.wait_for(state="attached", timeout=timeout)
    try:
        await loc.scroll_into_view_if_needed(timeout=5_000)
    except Exception:
        pass
    return await loc.evaluate("el => el.outerHTML")


async def _grab(page, selector: str, what: str, timeout: int = 20_000) -> str:
    """_outer_html with terminal messages (waiting -> found -> HTML size)."""
    log(f"Waiting for {what}  ({selector})")
    html = await _outer_html(page, selector, timeout=timeout)
    log(f"Found {what}; captured {len(html):,} chars of HTML")
    return html


async def _scroll_page(page, max_rounds: int = 10) -> None:
    """Scroll down until the page height stops growing so lazy sections (description,
    reviews) are rendered, then return to the top."""
    last_h = 0
    for _ in range(max_rounds):
        try:
            h = await page.evaluate("document.documentElement.scrollHeight")
            await page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
        except Exception:
            break
        await asyncio.sleep(0.8)
        if h == last_h:
            break
        last_h = h
    try:
        await page.evaluate("window.scrollTo(0, 0)")
    except Exception:
        pass
    await asyncio.sleep(0.4)


async def _dump_debug(page, tag: str) -> None:
    """Save a screenshot + HTML when a product page does not render (captcha / block)."""
    try:
        stem = Path(LOG_DIR) / f"debug_{tag}_{_make_timestamp()}"
        await page.screenshot(path=f"{stem}.png", full_page=False)
        Path(f"{stem}.html").write_text(await page.content(), encoding="utf-8")
        log(f"Debug dump saved: {stem}.png / .html", "WARN")
    except Exception as e:
        log(f"Could not write debug dump: {type(e).__name__}", "WARN")


# --------------------------------------------------------------------------- #
# 1) REVIEWS  -> id="pdp-review-section"
# --------------------------------------------------------------------------- #
def parse_review_html(html: str) -> dict[str, Any]:
    root = _soup(html)
    section = root.find(id="pdp-review-section") or root

    # ---- summary: average rating, "377 global reviews", star distribution ----
    summary: dict[str, Any] = {
        "average_rating": None,
        "total_reviews_text": None,
        "total_reviews": None,
        "distribution": {},
    }
    head = section.select_one("div.flex.items-center.gap-8")
    if head:
        summary["average_rating"] = _to_float(_text(head.select_one("div.H1-Bold")))
        summary["total_reviews_text"] = _text(head.select_one("div.H2-Semibold"))
        summary["total_reviews"] = _to_int(summary["total_reviews_text"])

    for row in section.select("div.flex.flex-col.gap-12 > div.flex.items-center.gap-12"):
        star = _text(row.select_one("div.H3-Bold"))
        count = _text(row.select_one("div.w-32"))
        bar = row.select_one("div.rounded-100 > div.rounded-100")
        width = re.search(r"width:\s*([\d.]+)%", bar.get("style", "")) if bar else None
        if star:
            summary["distribution"][star] = {
                "count": _to_int(count),
                "percent": float(width.group(1)) if width else None,
            }

    # ---- "Photos from reviews" carousel ----
    photos = []
    for tile in section.select("div.snap-start"):
        imgs = tile.select("img")
        if not imgs:
            continue
        photos.append({"image": imgs[0].get("src"), "reviewer": _text(tile.select_one("div.P3-Semibold"))})

    # ---- "Displaying 377 of 377 reviews" ----
    displaying = _text(section.select_one("div.Headline-Regular.text-color-UIText3"))

    # ---- individual reviews ----
    reviews = []
    list_box = None
    for cand in section.select("div.relative > div.flex.flex-col.gap-20"):
        if cand.select_one("div.H4-Regular"):
            list_box = cand
            break
    total_pages = None
    if list_box:
        for item in list_box.find_all("div", class_=re.compile(r"\bflex-col\b"), recursive=False):
            body = item.select_one("div.H4-Regular.text-color-UIText1")
            if body is None:  # pagination block etc.
                continue
            name_row = item.select_one("div.flex.gap-4")
            name_cells = [_text(d) for d in name_row.find_all("div", recursive=False)] if name_row else []
            avatar = item.select_one("img.rounded-20")
            stars = item.select_one("[aria-label^='Rating']")
            rating = _to_int(stars.get("aria-label")) if stars else None

            # "Item :" line -> variant/SKU name is the text after the label div
            item_line = item.select_one("div.flex.items-center.gap-4.H4-Regular")
            sku = None
            if item_line:
                label = item_line.find("div")
                sku = (_text(item_line) or "").replace(_text(label) or "", "", 1).strip(" :-") or None

            date_el = item.select_one("div.H4-Regular.text-color-UIText3:not(.flex)")
            reviews.append(
                {
                    "reviewer": name_cells[0] if name_cells else None,
                    # [name, "·", "Verified purchase"] -> label present when 3 cells (any language)
                    "verified_purchase": len([c for c in name_cells if c]) >= 3,
                    "country": _text(item.select_one("div.H3-Regular.text-color-UIText2")),
                    "avatar": avatar.get("src") if avatar else None,
                    "rating": rating,
                    "text": _text(body),
                    "images": [i.get("src") for i in item.select("img.w-60")],
                    "item": sku,
                    "date": _text(date_el),
                }
            )

        pager = [_text(d) for d in list_box.select("div.w-32.h-32.Headline-Semibold")]
        pages = [_to_int(p) for p in pager if p and p.isdigit()]
        total_pages = max(pages) if pages else None

    return {
        "summary": summary,
        "review_photos": photos,
        "displaying": displaying,
        "total_pages": total_pages,
        "reviews": reviews,
    }


def _review_sig(review: dict[str, Any]) -> tuple:
    return (review.get("reviewer"), review.get("date"), (review.get("text") or "")[:60])


def _page_sig(reviews: list[dict[str, Any]]) -> tuple:
    return tuple(_review_sig(r) for r in reviews)


async def _blocker_info(nxt) -> str:
    """Describe the element that is sitting on top of the 'Next' button (for the log)."""
    try:
        return await nxt.evaluate(
            """el => {
                const r = el.getBoundingClientRect();
                const t = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                if (!t || el.contains(t)) return 'nothing (button is on top)';
                const cls = (t.className && t.className.toString ? t.className.toString() : '').slice(0, 80);
                return t.tagName.toLowerCase() + '.' + cls + ' | text=' + (t.innerText || '').slice(0, 40);
            }"""
        )
    except Exception:
        return "unknown"


async def _click_next(nxt, state: dict, verbose: bool = True) -> bool:
    """
    Click the pager's 'Next' button.

    1. Scroll it to the CENTRE of the screen (so sticky header / bottom bar do not cover it).
    2. Normal (humanized) click  -> fails when another element overlaps the button.
    3. Fallback: DOM click (element.click()), which ignores overlapping elements.
       Once step 2 fails, later pages go straight to step 3 (state["dom_click"]).
    """
    try:
        await nxt.evaluate("el => el.scrollIntoView({block: 'center', inline: 'center'})")
        await asyncio.sleep(0.4)
    except Exception:
        pass

    if not state.get("dom_click"):
        try:
            await nxt.click(timeout=4_000)
            if verbose:
                log("Clicked 'Next' with a normal mouse click")
            return True
        except Exception as e:
            state["dom_click"] = True
            if verbose:
                log(f"Normal click failed ({type(e).__name__}); covered by: {await _blocker_info(nxt)}", "WARN")
                log("Switching to DOM click (element.click()) for the next pages", "WARN")

    try:
        await nxt.evaluate("el => el.click()")
        if verbose:
            log("Clicked 'Next' with a DOM click")
        return True
    except Exception as e:
        if verbose:
            log(f"DOM click failed: {type(e).__name__}", "ERROR")
        return False


async def get_review(
    page,
    delay: float = 1.5,
    verbose: bool = True,
    max_pages: Optional[int] = None,
    collected: Optional[list] = None,
) -> dict[str, Any]:
    """
    Scrape #pdp-review-section, clicking the pager's "Next" button page by page.

    Pages to scrape = ceil(total_reviews / REVIEWS_PER_PAGE)   e.g. ceil(377 / 3) = 126
    delay     : base pause (seconds) between pages; random jitter is added.
    max_pages : optional cap (handy for testing).
    collected : optional list that receives each review AS SOON AS it is scraped, so the
                caller still has the partial result if the run is cancelled / times out.
    Returned dict has "complete" = True only when every expected page was reached.
    """
    html = await _grab(page, REVIEW_SELECTOR, "review section")
    log("Parsing review summary and first page of reviews...")
    data = parse_review_html(html)

    all_reviews: list[dict[str, Any]] = collected if collected is not None else []
    all_reviews.extend(data["reviews"])

    total_reviews = data["summary"].get("total_reviews")
    if total_reviews:
        limit = math.ceil(total_reviews / REVIEWS_PER_PAGE)
    else:  # fallback if the total could not be read
        limit = data["total_pages"] or 1
    if max_pages:
        limit = min(limit, max_pages)
    total_pages = limit
    if verbose:
        log(f"Total reviews = {total_reviews}  ->  pages to scrape = {limit}")

    page_no = 1
    click_state: dict = {}
    current_sig = _page_sig(data["reviews"])
    if verbose:
        log(f"Reviews page 1/{total_pages}: {len(all_reviews)} review(s) so far")

    while page_no < limit:
        nxt = page.locator(NEXT_SELECTOR).first
        try:  # the pager can take a moment to render after the previous page change
            await nxt.wait_for(state="attached", timeout=5_000)
        except Exception:
            if verbose:
                log("'Next' button not found -> reached the last page", "WARN")
            break

        new_data = None
        for attempt in range(1, 4):  # up to 3 tries for each page
            if verbose:
                log(f"Clicking 'Next'  (page {page_no} -> {page_no + 1}, try {attempt}/3)")
            if not await _click_next(nxt, click_state, verbose):
                continue

            deadline = asyncio.get_event_loop().time() + 10
            while asyncio.get_event_loop().time() < deadline:
                await asyncio.sleep(0.4)
                try:
                    # read the HTML directly (no scrolling) so the page does not jump around
                    parsed = parse_review_html(await page.eval_on_selector(REVIEW_SELECTOR, "el => el.outerHTML"))
                except Exception:
                    continue
                if parsed["reviews"] and _page_sig(parsed["reviews"]) != current_sig:
                    new_data = parsed
                    break
            if new_data is not None:
                break
            if verbose:
                log("Reviews did not change after the click", "WARN")

        if new_data is None:
            if verbose:
                log(f"Could not move past page {page_no} after 3 tries -> stopping", "ERROR")
            break

        page_no += 1
        current_sig = _page_sig(new_data["reviews"])
        # TikTok masks reviewer names ("A**n") and has no review id, so two genuine reviews can
        # look identical. The page-change check above already stops the same page being read
        # twice, so keep every review of a NEW page (no cross-page dedupe -> no lost reviews).
        added = len(new_data["reviews"])
        all_reviews.extend(new_data["reviews"])

        if verbose:
            log(f"Reviews page {page_no}/{total_pages}: +{added} (total {len(all_reviews)})")
        await asyncio.sleep(delay + random.uniform(0, delay))

    data["reviews"] = list(all_reviews)
    data["pages_scraped"] = page_no
    data["scraped_review_count"] = len(all_reviews)
    data["complete"] = page_no >= limit
    log(f"Finished reviews: {len(all_reviews)} collected from {page_no} page(s)", "OK")
    return data


# --------------------------------------------------------------------------- #
# 2) DESCRIPTION  -> class="expandableSection-AfpLUG"
# --------------------------------------------------------------------------- #
def parse_description_html(html: str) -> dict[str, Any]:
    root = _soup(html)
    block = root.select_one(DESCRIPTION_SELECTOR) or root.select_one(DESCRIPTION_FALLBACK_SELECTOR) or root

    title = _text(block.select_one("[class*='sectionHeader-'] span"))
    content = block.select_one("[class*='sectionContent-']") or block

    paragraphs = []
    for p in content.select("div.font-sans"):
        t = _text(p)
        if t:
            paragraphs.append(t)
    if not paragraphs:  # fallback: whole text
        t = _text(content)
        paragraphs = [t] if t else []

    return {
        "title": title,
        "paragraphs": paragraphs,
        "text": "\n".join(paragraphs),
        "images": [i.get("src") for i in content.select("img") if i.get("src")],
    }


async def get_description(page) -> dict[str, Any]:
    """Scrape the 'Product description' expandable section."""
    try:
        html = await _grab(page, DESCRIPTION_SELECTOR, "product description", timeout=10_000)
    except Exception:
        log("Exact description class not found -> trying fallback selector", "WARN")
        html = await _grab(page, DESCRIPTION_FALLBACK_SELECTOR, "product description (fallback)", timeout=10_000)
    data = parse_description_html(html)
    log(f"Finished description: {len(data['paragraphs'])} paragraph(s)", "OK")
    return data


# --------------------------------------------------------------------------- #
# 3) INFORMATION  -> class="sticky h-full overflow-y-auto max-h-screen pl-16"
# --------------------------------------------------------------------------- #
def parse_information_html(html: str) -> dict[str, Any]:
    root = _soup(html)
    panel = root.select_one(INFO_SELECTOR) or root

    # ---- price block ----
    price_box = panel.select_one("div.flex.flex-row.items-baseline.mt-8")
    discount = current_price = original_price = None
    if price_box:
        discount = _text(price_box.select_one("span.font-light"))
        cur = price_box.select_one("span.flex.flex-row.items-baseline > span.flex.flex-row.items-baseline")
        cur_text = _text(cur)
        current_price = cur_text.replace(" ", "") if cur_text else None
        original_price = _text(price_box.select_one("span.line-through"))

    # ---- title / seller / ratings / sold ----
    title = _text(panel.select_one("h1"))
    seller = _text(panel.select_one("span.H3-Regular.text-color-UIText2"))
    if seller:
        seller = re.sub(r"^(Sold by|ขายโดย)\s*", "", seller)

    rating = _to_float(_text(panel.select_one("span.H2-Semibold.mr-2")))
    review_count = _to_int(_text(panel.select_one("span.ml-6.H3-Regular")))
    # "26.2K sold" sits right after the thin separator that follows the rating (language-independent)
    sold = None
    sep = panel.select_one("span.w-1.h-14")
    if sep is not None:
        sold_box = sep.find_next_sibling("div")
        if sold_box is not None:
            sold = _text(sold_box.select_one("span.H3-Regular"))

    shipping = _text(panel.select_one("div.my-12 span.H2-Semibold"))

    # ---- variants (e.g. color / size selectors) ----
    variants = []
    var_root = panel.select_one("div.flex.flex-col.mt-20 > div.flex.flex-col.gap-20")
    if var_root:
        for group in var_root.find_all("div", recursive=False):
            head = group.select_one("div.flex.flex-row.items-center.mb-12")
            if head is None:
                continue
            spans = head.select("span")
            label = (_text(spans[0]) or "").rstrip(" :") if spans else None
            selected = _text(spans[1]) if len(spans) > 1 else None
            options = []
            for opt in group.select("div.flex-wrap > div"):
                img = opt.select_one("img")
                name = _text(opt.select_one("span")) or (img.get("alt") if img else None)
                options.append(
                    {"name": None if name in (None, "", "-") else name, "image": img.get("src") if img else None}
                )
            variants.append({"name": label, "selected": selected if selected != "-" else None, "options": options})

    # ---- stock / call to action ----
    stock_status = _text(panel.select_one("div.flex.flex-col.gap-12.mt-20 > span"))
    # the button class carries a CSS-module hash (tux-button__element-ZBq38f) -> match by prefix
    buy_button = _text(panel.select_one("button[class*='tux-button__element']")) or _text(
        panel.select_one("[class*='tux-button__text']")
    )

    return {
        "title": title,
        "seller": seller,
        "price": {"current": current_price, "original": original_price, "discount": discount},
        "shipping": shipping,
        "rating": rating,
        "review_count": review_count,
        "sold": sold,
        "variants": variants,
        "stock_status": stock_status,
        "buy_button": buy_button,
    }


async def get_information(page) -> dict[str, Any]:
    """Scrape the sticky product-information panel (title, price, seller, variants...)."""
    html = await _grab(page, INFO_SELECTOR, "product information panel")
    data = parse_information_html(html)
    log(f"Finished information: {data.get('title')!r} | {data['price']['current']}", "OK")
    return data


# ════════════════════════════════════════════════════════════════
# Browser / navigation
# ════════════════════════════════════════════════════════════════
async def _create_browser_context(headless: bool = False, proxy: Optional[str] = None, locale: str = "th-TH"):
    """Persistent CloakBrowser context (same pattern as cloak_konvy.py). TikTok Shop
    blocks plain headless browsers far more often, so headed is the default."""
    from cloakbrowser import launch_persistent_context_async  # lazy: parsers work without it

    kwargs: dict[str, Any] = dict(
        headless=headless,
        viewport={"width": 1366, "height": 768},
        locale=locale,
        timezone_id="Asia/Bangkok",
        humanize=True,
    )
    if proxy:
        kwargs["proxy"] = proxy
    context = await launch_persistent_context_async(SESSION_DIR, **kwargs)
    page = context.pages[0] if context.pages else await context.new_page()
    return context, page


async def _human_delay(min_d: float = REQUEST_DELAY_MIN, max_d: float = REQUEST_DELAY_MAX):
    await asyncio.sleep(random.uniform(min_d, max_d))


async def _open_product(page, url: str) -> None:
    """Navigate to a product URL and wait until the info panel is rendered."""
    log(f"Navigating to {url}")
    await page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    log(f"Page loaded (final URL: {page.url})", "OK")
    try:
        await page.wait_for_selector(INFO_SELECTOR, timeout=30_000)
    except Exception:
        await _dump_debug(page, "no_info_panel")
        raise RuntimeError("product panel did not render (captcha / block / wrong URL?)")
    await page.wait_for_timeout(2_000)  # let the page finish hydrating


async def _product_name_from_page(page) -> str:
    try:
        return ((await page.locator("h1").first.inner_text(timeout=3_000)) or "").strip()
    except Exception:
        return ""


# ════════════════════════════════════════════════════════════════
# Row builders / finalizers  (standardized cross-platform schema)
# ════════════════════════════════════════════════════════════════
def _finalize_detail_rows(rows: list) -> list:
    """Raw TikTok detail rows -> same shape as cloak_konvy._finalize_detail_rows:
    keeps every raw field and adds the standardized columns
    (brand_name, product_size, sold_count, sales_values, source_platform)."""
    finalized = []
    for row in rows:
        sale_price = _to_number(row.get("sale_price"))
        sold_count = _parse_count(row.get("sold"))
        out = dict(row)
        out.update({
            "brand_name":      out.pop("brand", "") or "",
            "product_size":    _extract_size(row.get("product_name")),
            "sold_count":      sold_count,
            "sales_values":    round(sale_price * sold_count, 2),
            "source_platform": out.pop("source", "TikTok"),
        })
        out.pop("sold", None)  # superseded by numeric sold_count
        finalized.append(out)
    return finalized


def _finalize_comment_rows(rows: list) -> list:
    """Raw TikTok review rows -> standardized cross-platform comment schema."""
    return [
        {
            "comment_date": r.get("comment_date", ""),
            "option":       r.get("option", ""),
            "comment":      r.get("comment", ""),
            "product_url":  r.get("product_url", ""),
            "product_name": r.get("product_name", ""),
            "rating_star":  r.get("rating_star", ""),
            "source":       r.get("source", "TikTok"),
            "collected_at": r.get("collected_at", ""),
        }
        for r in rows
    ]


def _build_detail_row(url: str, info: dict, desc: dict) -> dict:
    price = info.get("price") or {}
    variants = info.get("variants") or []
    image_url = ""
    for v in variants:  # first variant image, else first description image
        for o in v.get("options", []):
            if o.get("image"):
                image_url = o["image"]
                break
        if image_url:
            break
    if not image_url and (desc or {}).get("images"):
        image_url = desc["images"][0]

    return {
        "scraped_date":     _scraped_date(),
        "product_name":     info.get("title") or "",
        # TikTok pages carry no brand field — `seller_name` is the shop (e.g. "Konvy"), not the brand.
        "brand":            "",
        "product_id":       _product_id_from_url(url),
        "seller_name":      info.get("seller") or "",
        "sale_price":       price.get("current") or "",
        "original_price":   price.get("original") or "",
        "discount_percent": price.get("discount") or "",
        "shipping":         info.get("shipping") or "",
        "stock":            info.get("stock_status") or "",
        "sold":             info.get("sold") or "",
        "review_count":     info.get("review_count") if info.get("review_count") is not None else "",
        "rating_score":     info.get("rating") if info.get("rating") is not None else "",
        "variants":         json.dumps(variants, ensure_ascii=False),
        "image_url":        image_url,
        "product_url":      url,
        "description":      (desc or {}).get("text", ""),
        "source":           "TikTok",
        "collected_at":     _collected_at(),
    }


# ════════════════════════════════════════════════════════════════
# Checkpoint / save helpers  (same behaviour as cloak_konvy.py)
# ════════════════════════════════════════════════════════════════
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

    ts = _make_timestamp()
    xlsx = Path(OUTPUT_DIR) / f"{final_prefix}_{ts}.xlsx"
    csv = Path(OUTPUT_DIR) / f"{final_prefix}_{ts}.csv"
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
        df = pd.read_csv(path).fillna("")  # empty cells come back as NaN -> keep them ""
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
    Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(TEMP_DIR) / f"{data_prefix}_done.json"
    path.write_text(json.dumps(sorted(keys), ensure_ascii=False, indent=2), encoding="utf-8")


def _merge_urls(product_urls: Optional[List[str]], df_product: Optional[pd.DataFrame]) -> List[str]:
    urls = list(product_urls or [])
    if df_product is not None and not df_product.empty and "product_url" in df_product.columns:
        urls += df_product["product_url"].dropna().unique().tolist()
    return list(dict.fromkeys(u.strip() for u in urls if u and u.strip()))


# ════════════════════════════════════════════════════════════════
# Public API: Product Detail  (information + description, one pass)
# ════════════════════════════════════════════════════════════════
async def _scrape_product_detail(page, item: dict) -> Optional[dict]:
    url = item.get("product_url", "")
    try:
        await _open_product(page, url)
        info = await get_information(page)
        await _scroll_page(page)  # description is lazy-rendered lower on the page
        try:
            desc = await get_description(page)
        except Exception as e:
            log(f"description failed: {type(e).__name__}: {e}", "WARN")
            desc = {}
        return _build_detail_row(url, info, desc)
    except Exception as e:
        print(f"   ❌ Error scraping detail {url}: {e}")
        return None


async def run_product_detail(
    product_urls: Optional[List[str]] = None,
    df_product: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Scrape TikTok Shop product pages (information + description) for a list of
    PRODUCT URLs. TikTok has no keyword / shop-listing scrape — product URLs only.
    """
    product_urls = _merge_urls(product_urls, df_product)
    if not product_urls:
        print("❌ run_product_detail: no URLs provided.")
        return pd.DataFrame()

    all_rows: List[dict] = (
        _load_backup("temp_tiktok_detail", DETAIL_DEDUPE_COLS) if RESUME_FROM_BACKUP else []
    )
    seen_urls = {r["product_url"] for r in all_rows}

    print(f"\n📝 TikTok — Product Detail  ({len(product_urls)} URL(s))")
    context, page = await _create_browser_context()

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
                    _save_checkpoint(all_rows, "temp_tiktok_detail", DETAIL_DEDUPE_COLS, "auto")

            await _human_delay()

    _save_checkpoint(all_rows, "temp_tiktok_detail", DETAIL_DEDUPE_COLS, "final")
    return _save_final(_finalize_detail_rows(all_rows), "tiktok_detail", DETAIL_DEDUPE_COLS)


# ════════════════════════════════════════════════════════════════
# Public API: Product Reviews
# ════════════════════════════════════════════════════════════════
def _review_rows(url: str, product_name: str, reviews: list) -> list:
    stamp = _collected_at()
    return [
        {
            "comment_date": r.get("date") or "",
            "option":       r.get("item") or "",
            "comment":      r.get("text") or "",
            "product_url":  url,
            "product_name": product_name,
            "rating_star":  r.get("rating") if r.get("rating") is not None else "",
            "source":       "TikTok",
            "collected_at": stamp,
            "user_name":    r.get("reviewer") or "",  # dedupe only — dropped from the final file
        }
        for r in reviews
    ]


async def run_product_reviews(
    product_urls: Optional[List[str]] = None,
    df_product: Optional[pd.DataFrame] = None,
    max_pages: Optional[int] = None,
) -> pd.DataFrame:
    """
    Scrape all customer reviews for TikTok Shop PRODUCT URLs (clicks the pager
    page by page). Output uses the standard comment schema shared by every platform:
        comment_date, option, comment, product_url, product_name,
        rating_star, source, collected_at
    max_pages : optional cap on review pages per product (for quick tests).
    """
    product_urls = _merge_urls(product_urls, df_product)
    if not product_urls:
        print("❌ run_product_reviews: no URLs provided.")
        return pd.DataFrame()

    all_reviews: List[dict] = (
        _load_backup("temp_tiktok_reviews") if RESUME_FROM_BACKUP else []
    )
    done_urls = _load_done_keys("temp_tiktok_reviews") if RESUME_FROM_BACKUP else set()

    print(f"\n💬 TikTok — Product Reviews  ({len(product_urls)} URL(s))")
    context, page = await _create_browser_context()

    async with context:
        for i, url in enumerate(product_urls, 1):
            if url in done_urls:
                print(f"\n⏭️  [{i}/{len(product_urls)}] Already fully scraped — skip. | URL: {url}")
                continue

            print(f"\n⏳ [{i}/{len(product_urls)}] Scraping reviews | URL: {url}")
            all_reviews = [r for r in all_reviews if r.get("product_url") != url]  # drop stale partial rows
            partial: list = []  # filled live by get_review, so a timeout still keeps what was collected
            name = ""
            try:
                await _open_product(page, url)
                name = await _product_name_from_page(page)
                await _scroll_page(page)  # review section is lazy-rendered
                data = await asyncio.wait_for(
                    get_review(page, max_pages=max_pages, collected=partial),
                    timeout=PRODUCT_REVIEW_TIMEOUT,
                )
                all_reviews.extend(_review_rows(url, name, data["reviews"]))
                if data.get("complete") and not max_pages:
                    done_urls.add(url)
                    _save_done_keys("temp_tiktok_reviews", done_urls)
            except asyncio.TimeoutError:
                print(f"   ⏱️  Timed out after {PRODUCT_REVIEW_TIMEOUT}s — keeping {len(partial)} partial review(s).")
                all_reviews.extend(_review_rows(url, name, partial))
            except Exception as e:
                print(f"   ❌ Error scraping reviews {url}: {type(e).__name__}: {e}")
                all_reviews.extend(_review_rows(url, name, partial))

            _save_checkpoint(all_reviews, "temp_tiktok_reviews", REVIEW_DEDUPE_COLS, "per product")
            await _human_delay()

    df = pd.DataFrame(_finalize_comment_rows(all_reviews), columns=COMMENT_OUTPUT_COLS)
    final_list = df.to_dict(orient="records") if not df.empty else []
    return _save_final(final_list, "tiktok_reviews", dedupe_cols=None)


run_product_review = run_product_reviews  # alias — scrap_agent calls konvy.run_product_review the same way


# ════════════════════════════════════════════════════════════════
# Standalone runner (raw JSON — original behaviour — plus test modes)
# ════════════════════════════════════════════════════════════════
async def scrape_product(url: str, headless: bool = False, proxy: Optional[str] = None,
                         locale: str = "th-TH", max_pages: Optional[int] = None) -> dict[str, Any]:
    """Scrape one product into the raw nested dict (information / description / reviews)."""
    log(f"Launching CloakBrowser (headless={headless}, locale={locale}{', proxy=on' if proxy else ''})...")
    context, page = await _create_browser_context(headless=headless, proxy=proxy, locale=locale)
    log("Browser started", "OK")
    async with context:
        await _open_product(page, url)
        result: dict[str, Any] = {"url": url}
        steps = (
            ("information", "STEP 1/3  Scraping product information", get_information),
            ("description", "STEP 2/3  Scraping product description", get_description),
            ("reviews", "STEP 3/3  Scraping reviews (clicking through the pages)",
             lambda p: get_review(p, max_pages=max_pages)),
        )
        for key, title, fn in steps:
            log(title)
            try:
                if key == "description":
                    await _scroll_page(page)
                result[key] = await fn(page)
            except Exception as e:  # keep going if one section fails
                log(f"{key} failed: {type(e).__name__}: {e}", "ERROR")
                result[key] = {"error": f"{type(e).__name__}: {e}"}
        return result


def ask_url() -> str:
    """Prompt the user until a valid product URL is entered."""
    while True:
        url = input("Enter the TikTok Shop product URL: ").strip().strip("\"'")
        if re.match(r"^https?://", url, re.I):
            return url
        log("Invalid URL. It must start with http:// or https://", "ERROR")


async def main() -> None:
    ap = argparse.ArgumentParser(description="Scrape a TikTok Shop product page (product URL only)")
    ap.add_argument("url", nargs="?", help="Product URL (if omitted you will be asked for it)")
    ap.add_argument("--mode", choices=["json", "detail", "reviews"], default="json",
                    help="json = raw nested JSON · detail = run_product_detail() · reviews = run_product_reviews()")
    ap.add_argument("--html", help="Parse a saved HTML file instead of opening a browser (for testing)")
    ap.add_argument("--headless", action="store_true", help="Run without a visible window (more likely to be blocked)")
    ap.add_argument("--proxy", help="e.g. http://user:pass@host:port")
    ap.add_argument("--max-pages", type=int, help="Cap review pages (quick test)")
    ap.add_argument("--out", default="product.json", help="Output file for --mode json")
    args = ap.parse_args()

    log("Scraper started")
    if args.html:
        log(f"Offline mode: parsing saved HTML file {args.html}")
        html = Path(args.html).read_text(encoding="utf-8", errors="ignore")
        data = {
            "information": parse_information_html(html),
            "description": parse_description_html(html),
            "reviews": parse_review_html(html),
        }
    else:
        url = args.url or ask_url()
        log(f"URL accepted: {url}")
        if args.mode == "detail":
            df = await run_product_detail([url])
            print(df.T.to_string() if not df.empty else "No data")
            return
        if args.mode == "reviews":
            df = await run_product_reviews([url], max_pages=args.max_pages)
            print(df.head(10).to_string() if not df.empty else "No data")
            return
        data = await scrape_product(url, headless=args.headless, proxy=args.proxy, max_pages=args.max_pages)

    log(f"Saving results to {args.out} ...")
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Saved {args.out}", "OK")

    info = data.get("information", {})
    print("\n=== Summary ===")
    print("Title      :", info.get("title"))
    print("Price      :", (info.get("price") or {}).get("current"))
    print("Seller     :", info.get("seller"))
    rv = data.get("reviews") or {}
    print("Reviews    :", rv.get("scraped_review_count", len(rv.get("reviews", []))))


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n🛑 Interrupted by user. Exiting gracefully.")
        sys.exit(0)