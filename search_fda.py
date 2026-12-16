import os
import subprocess
import time
import re
import urllib3

import requests
from bs4 import BeautifulSoup

# Selenium and Undetected Chromedriver
import undetected_chromedriver as uc
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By

# Suppress insecure request warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

FDA_SEARCH_URL = 'https://api.oryor.com/productSerial/search'
FDA_SEARCH_HEADERS = {
    'accept': 'application/json, text/plain, */*',
    'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'x-authorization': 'keeneye'
}


def _is_valid_fda_noti(val) -> bool:
    """True only if val plausibly looks like a real FDA notification/license
    number (needs several digits somewhere in it). Filters out placeholder
    / sentinel strings such as 'Other', 'N/A', '-', 'Unknown', etc. so they
    never get sent to api.oryor.com as a literal search keyword — the API
    doesn't reject a nonsense keyword, it fuzzy-matches something unrelated
    and returns it as if it were a real hit."""
    s = str(val or "").strip()
    if not s or s.lower() in ("nan", "none", "other", "n/a", "na", "-", "unknown"):
        return False
    return bool(re.search(r"\d{4,}", s))

# How many times to retry one keyword's detail-page scrape before giving up.
MAX_RETRIES = 2


def _requests_session():
    """A requests.Session with retry/backoff so a slow or briefly-down
    api.oryor.com doesn't just time out and drop the keyword."""
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _is_dead_session_error(exc) -> bool:
    """True if the Chrome/webdriver *session itself* died (crashed, closed,
    or was killed by anti-bot), so the driver must be recreated rather than
    just retried on the same (now-broken) connection."""
    msg = str(exc).lower()
    return any(
        s in msg
        for s in (
            "invalid session id",
            "session deleted",
            "not connected to devtools",
            "chrome not reachable",
            "disconnected",
            "no such window",
            "target window already closed",
        )
    )


def _is_cosmetic_category(typepro) -> bool:
    """The Oryor search API covers every FDA-regulated category (food,
    drugs, medical devices, cosmetics, ...), but the DetailNotify page we
    scrape only exists for the cosmetics registry. Only scrape it when the
    matched product actually is a cosmetic — otherwise every field on the
    page is legitimately blank and label-to-label pairing produces garbage."""
    return "เครื่องสำอาง" in str(typepro or "")


def _normalize_oryor_item(item: dict) -> dict:
    """Map the Oryor productSerial search API result onto the same
    FDA_Status / FDA_License_No / FDA_Notify_Type / FDA_Company_Name schema
    used for cosmetics detail-page results — this is the ONLY source of
    data for non-cosmetic categories (food, drugs, medical devices, ...),
    since the cosmetics detail portal has nothing for them. Still in raw
    Thai here; _anglicize_fda_row() translates Status/Notify_Type below."""
    out = {}
    typepro = str(item.get("typepro", "") or "").strip()
    lcnno = item.get("lcnno") or item.get("IDA")
    company = item.get("thanm") or item.get("licen")
    status = item.get("cncnm")

    if typepro:
        out["FDA_Notify_Type"] = typepro
    if lcnno:
        out["FDA_License_No"] = str(lcnno).strip()
    if company:
        out["FDA_Company_Name"] = str(company).strip()
    if status:
        out["FDA_Status"] = str(status).replace("\\", " / ").strip()
    return out


# --- English output formatting -------------------------------------------
# The registry itself only speaks Thai, so every FDA_Status / FDA_Notify_Type
# value that comes back from the Oryor API (used for every non-cosmetics
# category, and as the fallback for cosmetics before/without a successful
# detail-page scrape) is translated here. Company names are deliberately
# left in Thai — they're legal entity names as registered with the
# government, and translating/transliterating them risks no longer
# matching official records.
FDA_STATUS_TRANSLATIONS = {
    "คงอยู่": "Active",
    "อนุมัติ": "Approved",
    "ยกเลิก": "Cancelled",
    "เพิกถอน": "Revoked",
    "ถูกเพิกถอน": "Revoked",
    "พ้นระยะเวลา": "Expired",
    "หมดอายุ": "Expired",
    "ระงับ": "Suspended",
    "รอดำเนินการ": "Pending",
    "ไม่อนุมัติ": "Not Approved",
    "ไม่อนุญาต": "Rejected",
}

FDA_CATEGORY_TRANSLATIONS = {
    "เครื่องสำอาง": "Cosmetics",
    "อาหาร (สบ.5/สบ.7)": "Food (Sor.Bor.5/Sor.Bor.7)",
    "อาหาร": "Food",
    "ยา": "Drug",
    "เครื่องมือแพทย์": "Medical Device",
    "วัตถุอันตราย": "Hazardous Substance",
    "ผลิตภัณฑ์สมุนไพร": "Herbal Product",
    "วัตถุเสพติด": "Narcotic Substance",
    "ผลิต": "Manufactured",
    "นำเข้า": "Imported",
}


def _translate_fda_status(raw: str) -> str:
    """Turn a raw Thai status into one clean English word/phrase. Handles:
      - the compound form the Oryor API returns for other categories (e.g.
        'สถานะผลิตภัณฑ์(คงอยู่) /  สถานะสถานที่ (คงอยู่)' — literally
        "Product status (Active) / Location status (Active)"). When both
        halves agree, collapse to one word; when they differ, show both.
      - the single-value form scraped off the cosmetics detail page's own
        status pill, which is sometimes just the status word (e.g.
        'คงอยู่') and sometimes the status word followed by a Thai date in
        parentheses (e.g. 'ยกเลิก (27 กุมภาพันธ์ 2569)' = "Cancelled (27
        February 2026)"). That trailing parenthetical is a date, not a
        second status — it must NOT be dictionary-looked-up as one, which
        previously made the raw untranslated Thai date leak out as the
        "status" (e.g. status showing as '27 กุมภาพันธ์ 2569')."""
    raw = str(raw or "").strip()
    if not raw:
        return raw

    parts = re.findall(r"\(([^)]+)\)", raw)

    # Compound Oryor form: both parenthesized parts are recognized status
    # words (not dates).
    if len(parts) >= 2 and all(p.strip() in FDA_STATUS_TRANSLATIONS for p in parts[:2]):
        product_status = FDA_STATUS_TRANSLATIONS.get(parts[0].strip(), parts[0].strip())
        location_status = FDA_STATUS_TRANSLATIONS.get(parts[1].strip(), parts[1].strip())
        return product_status if product_status == location_status else (
            f"Product: {product_status} / Location: {location_status}"
        )

    # "<status> (<date>)" form: only the leading word is the status.
    leading = re.split(r"\s*\(", raw, maxsplit=1)[0].strip()
    if leading in FDA_STATUS_TRANSLATIONS:
        translated = FDA_STATUS_TRANSLATIONS[leading]
        if parts:
            return f"{translated} ({_parse_fda_date(parts[0].strip())})"
        return translated

    # Single parenthesized status with no leading word, e.g. "(คงอยู่)".
    if len(parts) == 1 and parts[0].strip() in FDA_STATUS_TRANSLATIONS:
        return FDA_STATUS_TRANSLATIONS[parts[0].strip()]

    return FDA_STATUS_TRANSLATIONS.get(raw, raw)


def _translate_fda_category(raw: str) -> str:
    """Translate a category/notify-type string, substituting any known Thai
    term found inside it."""
    raw = str(raw or "").strip()
    if not raw:
        return raw
    if raw in FDA_CATEGORY_TRANSLATIONS:
        return FDA_CATEGORY_TRANSLATIONS[raw]
    translated = raw
    for th, en in FDA_CATEGORY_TRANSLATIONS.items():
        if th in translated:
            translated = translated.replace(th, en)
    return translated


def _anglicize_fda_row(row: dict) -> dict:
    """Apply the English translations to one result dict's FDA_Status /
    FDA_Notify_Type / FDA_Search_Error fields. Leaves everything else
    (license numbers, dates, company name, URLs) untouched."""
    row = dict(row)
    if row.get("FDA_Status"):
        row["FDA_Status"] = _translate_fda_status(row["FDA_Status"])
    if row.get("FDA_Notify_Type"):
        row["FDA_Notify_Type"] = _translate_fda_category(row["FDA_Notify_Type"])
    if row.get("category_note"):
        row["category_note"] = _translate_fda_category(row["category_note"])
    return row


def _launch_driver():
    # Known undetected_chromedriver bug on Windows: its __del__ tries to
    # quit() an already-closed process handle during garbage collection,
    # raising "OSError: WinError 6 The handle is invalid". We always quit()
    # explicitly ourselves, so disable the double-quit in __del__.
    uc.Chrome.__del__ = lambda self: None

    # We keep headless disabled by default so you can see the browser and
    # pass any GDCC / security check manually if one appears.
    options = uc.ChromeOptions()
    # options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--no-first-run")
    options.add_argument("--no-default-browser-check")

    chrome_version = None
    for exe in (
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files\\Google\\Chrome Beta\\Application\\chrome.exe",
        "C:\\Program Files\\Google\\Chrome Dev\\Application\\chrome.exe",
    ):
        if not os.path.exists(exe):
            continue
        try:
            out = subprocess.check_output([exe, "--version"], stderr=subprocess.STDOUT, text=True)
            m = re.search(r"(\d+)\.", out)
            if m:
                chrome_version = int(m.group(1))
                break
        except Exception:
            continue

    try:
        if chrome_version is not None:
            return uc.Chrome(options=options, version_main=chrome_version)
        return uc.Chrome(options=options)
    except Exception:
        return uc.Chrome(options=options)


FDA_ENGLISH_LABELS = {
    "FDA_Status":        ["Cosmetic notification status"],
    "FDA_License_No":    ["Notification Number"],
    "FDA_Notify_Type":   ["Notification Type"],
    "FDA_Approve_Date":  ["Issued on"],
    "FDA_Expire_Date":   ["Valid until"],
    # FDA_Company_Name now prefers English too. Falls back to the Thai
    # "ชื่อผู้ประกอบการ" (FDA_THAI_LABELS below) only if none of these
    # English label variants are present on the page.
    "FDA_Company_Name": [
        "Name of the Contract Manufacturer",
        "Name of the Manufacturer",
        "Name of Manufacturer",
        "Name and address of the foreign manufacturer",
    ],
}
FDA_THAI_LABELS = {
    "FDA_Status":       ["สถานะใบรับจดแจ้ง"],
    "FDA_License_No":   ["เลขที่ใบรับจดแจ้ง"],
    "FDA_Notify_Type":  ["ประเภทการจดแจ้ง"],
    "FDA_Approve_Date": ["วันที่อนุญาต"],
    "FDA_Expire_Date":  ["วันที่หมดอายุ"],
    "FDA_Company_Name": ["ชื่อผู้ประกอบการ"],
}
THAI_MONTHS = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4,
    "พฤษภาคม": 5, "มิถุนายน": 6, "กรกฎาคม": 7, "สิงหาคม": 8,
    "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12,
}


def _norm_label(s):
    s = re.sub(r"\s*:\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_fda_date(raw):
    """Normalize an FDA date string to 'YYYY-MM-DD'. Handles the English
    panel's Gregorian 'DD Month YYYY' and the Thai panel's Buddhist-calendar
    'DD <Thai month> YYYY' (subtracting 543 for the Gregorian year). Leaves
    the string unchanged if it can't be confidently parsed."""
    from datetime import datetime

    raw = str(raw or "").strip()
    if not raw or raw == "-":
        return raw

    try:
        return datetime.strptime(raw, "%d %B %Y").strftime("%Y-%m-%d")
    except ValueError:
        pass

    m = re.match(r"^(\d{1,2})\s+(\S+)\s+(\d{4})$", raw)
    if m:
        day, month_th, year_be = m.groups()
        month = THAI_MONTHS.get(month_th.strip())
        if month:
            try:
                return datetime(int(year_be) - 543, month, int(day)).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return raw


def _extract_fda_panel(panel_soup):
    """label -> value for one detail panel, read off the real DOM: every
    field is a <div class="row"> with a <div class="col-4 ... fw-bold">
    label and a <div class="col"> value (plain text, a status pill
    <span class="status">, or a list of <div class="ms-2"> variant lines)."""
    fields = {}
    for row in panel_soup.select("div.row"):
        label_el = row.select_one("div.col-4")
        value_el = row.select_one("div.col:not(.col-4)")
        if not label_el or not value_el:
            continue
        label = _norm_label(label_el.get_text(strip=True))
        if not label:
            continue
        status_span = value_el.select_one("span.status")
        if status_span:
            value = status_span.get_text(strip=True)
        else:
            variant_lines = value_el.select("div.ms-2")
            value = (
                "; ".join(v.get_text(strip=True) for v in variant_lines)
                if variant_lines else value_el.get_text(strip=True)
            )
        fields[label] = value
    return fields


def _split_thai_english_panels(soup):
    """The DetailNotify page renders a Thai panel and the FDA's own
    official English translation side by side. Split by content (mostly
    ASCII labels = English) rather than position."""
    panels = soup.select("div.card > div.row > div[class*='col-md-6']")
    english_fields, thai_fields = {}, {}
    for panel in panels:
        fields = _extract_fda_panel(panel)
        if not fields:
            continue
        if sum(k.isascii() for k in fields) / len(fields) > 0.5:
            english_fields = fields
        else:
            thai_fields = fields
    return english_fields, thai_fields


# Placeholder / sentinel text the FDA site itself sometimes renders in a
# field instead of real data — most commonly the English panel's
# "Cosmetic notification status" literally showing the word "Unknown"
# when the FDA's staff never filled in an English translation for that
# notification (see fda.txt: every other English field on that page is
# simply blank, but this one renders the placeholder word "Unknown"
# instead). Treating these the same as an empty/"-" field lets it fall
# back to the Thai panel, which reliably does have the real value.
_FDA_PLACEHOLDER_VALUES = {"", "-", "n/a", "na", "unknown", "none", "null", "undefined"}


def _is_missing_fda_value(val) -> bool:
    if val is None:
        return True
    return str(val).strip().lower() in _FDA_PLACEHOLDER_VALUES


def _first_present(fields, labels):
    for label in labels:
        val = fields.get(label)
        if not _is_missing_fda_value(val):
            return val
    return None


def parse_fda_html_to_json(html_content):
    """Parse a rendered DetailNotify page into a clean dict. Every field —
    including company name — prefers the page's own official English
    panel, falling back to Thai only when English is missing a value for
    that product; dates are normalized to 'YYYY-MM-DD'."""
    soup = BeautifulSoup(html_content, 'html.parser')
    english_fields, thai_fields = _split_thai_english_panels(soup)

    details_json = {}
    for col in FDA_THAI_LABELS:
        eng_labels = FDA_ENGLISH_LABELS.get(col)
        val = _first_present(english_fields, eng_labels) if eng_labels else None
        if val is None:
            val = _first_present(thai_fields, FDA_THAI_LABELS[col])
        if val is not None:
            details_json[col] = val

    for date_col in ("FDA_Approve_Date", "FDA_Expire_Date"):
        if date_col in details_json:
            details_json[date_col] = _parse_fda_date(details_json[date_col])

    return details_json


def get_full_details(regnos, driver):
    detail_url = f"https://cosmetica.fda.moph.go.th/CMT_SEARCH_FRONT_NEW/DetailNotify?regnos={regnos}&checkpage=2"

    try:
        driver.get(detail_url)
        print(f"  -> Waiting 15 seconds... (If you see a security check or CAPTCHA, click it now!)")
        time.sleep(15)

        # Check for annoying popup alerts and close them automatically
        try:
            alert = driver.switch_to.alert
            print(f"  -> POPUP ALERT DETECTED: '{alert.text}'. Clicking OK...")
            alert.accept()
            time.sleep(2)
        except Exception:
            pass  # No alert popup was found, which is fine

        # Wait up to 20 seconds for the real data to appear
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'สถานะใบรับจดแจ้ง')]"))
        )

        # Extract the rendered HTML
        html_content = driver.page_source
        extracted_data = parse_fda_html_to_json(html_content)
        extracted_data['detail_url'] = detail_url

        return extracted_data

    except Exception as e:
        print(f"  -> Error fetching details for {regnos}: {e}")

        # Take a screenshot so you can see exactly what blocked it (best-effort —
        # this itself will fail if the browser session is already dead).
        try:
            screenshot_name = f"error_screenshot_{regnos}.png"
            driver.save_screenshot(screenshot_name)
            print(f"  -> 📸 SAVED SCREENSHOT: Check '{screenshot_name}' in your folder to see what went wrong.")
        except Exception:
            pass

        return {
            'detail_url': detail_url,
            'detail_error': str(e),
        }


def get_fda(keywords):
    """
    Search the Thai FDA registry for one or more notification numbers /
    keywords. Covers every category the Oryor API returns (cosmetics,
    food/supplements, drugs, medical devices, ...) — the cosmetics detail
    portal (cosmetica.fda.moph.go.th) is only scraped when the match is
    actually a cosmetics registration, since that page has no data for
    other categories.

    Args:
        keywords: a single notification number as a string (e.g.
            '1140074650003'), OR a list of them. Passing a bare string used
            to silently get iterated character-by-character — that's fixed
            here.

    Returns:
        list[dict]: one merged result per keyword.
    """
    # Accept a single string as a convenience.
    if isinstance(keywords, str):
        keywords = [keywords]

    http = _requests_session()
    driver = None  # launched lazily, only when we actually hit a cosmetic
    all_results = []

    try:
        for keyword in keywords:
            keyword = str(keyword).strip()
            if not keyword or keyword.lower() in ("nan", "none"):
                continue
            if not _is_valid_fda_noti(keyword):
                # Not a real notification number — a placeholder/sentinel
                # value like "Other", "N/A", "-", etc. Searching it against
                # api.oryor.com can still return a spurious fuzzy match
                # (an unrelated product), so skip it entirely rather than
                # let that bogus result get attached to this row.
                print(f"Skipping non-numeric placeholder keyword: {keyword!r}")
                continue

            print(f"\nSearching keyword: {keyword}")
            row_result = {'query': keyword}

            # The registry's own search API and detail portal expect the
            # plain digit string (e.g. '1140074650003'), not a dashed
            # display format some source files already use (e.g.
            # '11-4-00746-5-0003') — searching with dashes left in returns
            # no match at all, so strip them before searching. 'query' above
            # still keeps the original as written for reference.
            search_keyword = keyword.replace('-', '').strip()
            if search_keyword != keyword:
                print(f"  -> Searching as: {search_keyword} (dashes removed)")

            # 1. Base search results from the fast JSON API (retried/backed-off).
            item = None
            try:
                response = http.get(FDA_SEARCH_URL, params={'keyword': search_keyword},
                                     headers=FDA_SEARCH_HEADERS, timeout=45)
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                    item = payload[0]
                elif isinstance(payload, dict):
                    item = payload
            except requests.exceptions.RequestException as e:
                print(f"Error searching keyword {keyword}: {e}")
                payload = None
                row_result['api_error'] = str(e)

            # 2. Full details from the cosmetica portal via Selenium — only
            #    when the match is actually a cosmetics registration.
            detail_data = {}
            if item and _is_cosmetic_category(item.get('typepro')):
                if driver is None:
                    driver = _launch_driver()
                for attempt in range(1, MAX_RETRIES + 1):
                    detail_data = get_full_details(search_keyword, driver)
                    err = detail_data.get('detail_error', '')
                    if not err:
                        break
                    if _is_dead_session_error(err):
                        print(f"  -> Browser session died, restarting Chrome "
                              f"(attempt {attempt}/{MAX_RETRIES}) ...")
                        try:
                            driver.quit()
                        except Exception:
                            pass
                        driver = _launch_driver()
                        continue
                    if attempt < MAX_RETRIES:
                        time.sleep(3)
            elif item:
                print(f"  -> Category '{item.get('typepro', '?')}' is not cosmetics — "
                      f"skipping cosmetics detail portal.")
                detail_data = {
                    'category_note': f"Not a cosmetics registration (category: {item.get('typepro', '?')})"
                }

            # 3. Build one normalized result row from the fast API's match
            #    (Thai; covers every category) plus the cosmetics detail
            #    scrape (English; cosmetics only) — then translate to
            #    English throughout. This used to merge the raw Thai API
            #    payload verbatim for anything the detail scrape didn't
            #    cover (i.e. every non-cosmetics category), which is why
            #    those results came back in Thai — fixed here.
            if item:
                row_result.update(_normalize_oryor_item(item))
            # Only let scraped values override the API fallback when
            # they're real values, not the page's own "-" / "Unknown"
            # placeholders.
            row_result.update({k: v for k, v in detail_data.items() if not _is_missing_fda_value(v)})
            row_result = _anglicize_fda_row(row_result)
            all_results.append(row_result)

            # Brief delay before moving to the next keyword
            time.sleep(2)
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass

    return all_results


if __name__ == "__main__":
    # Example: get_fda("1140074650003") or get_fda(["1140074650003", "11-4-00746-5-0027"])
    results = get_fda("1140074650003")
    print(f"\nFound {len(results)} results")
    for r in results[:3]:
        print(r)