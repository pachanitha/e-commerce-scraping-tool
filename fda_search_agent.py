"""
FDA Search Agent - ดึงข้อมูลผลิตภัณฑ์จาก FDA (อย. ประเทศไทย)
ใช้ Selenium + Requests เพื่อค้นหาและดึงรายละเอียดจาก cosmetica.fda.moph.go.th
"""

import time
import re
import requests
import urllib3
import pandas as pd
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

FDA_SEARCH_URL = "https://api.oryor.com/productSerial/search"
FDA_DETAIL_BASE = "https://cosmetica.fda.moph.go.th/CMT_SEARCH_FRONT_NEW/DetailNotify"

FDA_HEADERS = {
    "accept": "application/json, text/plain, */*",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "x-authorization": "keeneye",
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

FDA_ENGLISH_LABELS = {
    "FDA_Status":        ["Cosmetic notification status"],
    "FDA_License_No":    ["Notification Number"],
    "FDA_Notify_Type":   ["Notification Type"],
    "FDA_Approve_Date":  ["Issued on"],
    "FDA_Expire_Date":   ["Valid until"],
    # FDA_Company_Name now prefers English too. The site's English panel
    # calls this "Name of the Contract Manufacturer" for domestically
    # contract-manufactured products; other notification types phrase it
    # slightly differently, so a few label variants are listed. Falls back
    # to the Thai "ชื่อผู้ประกอบการ" (FDA_THAI_LABELS below) only if none
    # of these are present on the page.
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


def _clean_fda_company_name(name) -> str:
    """Some FDA registry entries — mainly imported/foreign-manufactured
    products under labels like 'Name and address of the foreign
    manufacturer' — glue the manufacturer's address directly onto the
    company name with no separator, e.g.:
        'NOX BELLCOW COSMETICS CO., LTD.NO.50 DONGFU NORTH ROAD, ...'
    A real company name never continues straight into more text right
    after 'CO., LTD.' / 'CORP.,LTD.' / 'LTD.' with no space, so cut there
    when it happens. Names that already end cleanly (e.g. 'Fc Laboratories
    Co.,ltd.') are returned unchanged."""
    if name is None:
        return name
    try:
        import math
        if isinstance(name, float) and math.isnan(name):
            return name
    except TypeError:
        pass
    if not str(name).strip():
        return name
    name = str(name).strip()
    m = re.search(r"(CO\.,?\s*LTD\.|CORP\.,?\s*LTD\.?|LTD\.)(?=[A-Za-z0-9])", name, flags=re.IGNORECASE)
    if m:
        name = name[:m.end()]
    return re.sub(r"\s+", " ", name).strip()


def _anglicize_fda_row(row: dict) -> dict:
    """Apply the English translations to one result dict's FDA_Status /
    FDA_Notify_Type / FDA_Search_Error fields, and clean up FDA_Company_Name.
    Leaves everything else (license numbers, dates, URLs) untouched."""
    row = dict(row)
    if row.get("FDA_Status"):
        row["FDA_Status"] = _translate_fda_status(row["FDA_Status"])
    if row.get("FDA_Notify_Type"):
        row["FDA_Notify_Type"] = _translate_fda_category(row["FDA_Notify_Type"])
    if row.get("category_note"):
        row["category_note"] = _translate_fda_category(row["category_note"])
    if row.get("FDA_Company_Name"):
        row["FDA_Company_Name"] = _clean_fda_company_name(row["FDA_Company_Name"])
    return row


def _norm_label(s: str) -> str:
    s = re.sub(r"\s*:\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_fda_panel(panel_soup) -> dict:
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


def _first_present(fields: dict, labels: list):
    for label in labels:
        val = fields.get(label)
        if not _is_missing_fda_value(val):
            return val
    return None


# Thai month name -> number, for converting Buddhist-calendar dates
# (e.g. '17 ธันวาคม 2568', where 2568 = 2025 CE) when the English panel's
# date isn't available and we have to fall back to the Thai one.
THAI_MONTHS = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4,
    "พฤษภาคม": 5, "มิถุนายน": 6, "กรกฎาคม": 7, "สิงหาคม": 8,
    "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12,
}


def _parse_fda_date(raw: str) -> str:
    """Normalize an FDA date string to 'YYYY-MM-DD'. Handles the English
    panel's Gregorian 'DD Month YYYY' (e.g. '17 December 2025') and the
    Thai panel's Buddhist-calendar 'DD <Thai month> YYYY' (e.g.
    '17 ธันวาคม 2568', subtracting 543 to get the Gregorian year). Returns
    the original string unchanged if it can't be confidently parsed —
    never fabricates a date."""
    from datetime import datetime

    raw = str(raw or "").strip()
    if not raw or raw == "-":
        return raw

    try:  # English Gregorian, e.g. "17 December 2025"
        return datetime.strptime(raw, "%d %B %Y").strftime("%Y-%m-%d")
    except ValueError:
        pass

    m = re.match(r"^(\d{1,2})\s+(\S+)\s+(\d{4})$", raw)  # Thai Buddhist calendar
    if m:
        day, month_th, year_be = m.groups()
        month = THAI_MONTHS.get(month_th.strip())
        if month:
            try:
                return datetime(int(year_be) - 543, month, int(day)).strftime("%Y-%m-%d")
            except ValueError:
                pass

    return raw  # leave as-is rather than guess


def _parse_fda_html_to_json(html_content: str) -> dict:
    """Parse a rendered DetailNotify page. Every field — including company
    name — prefers the page's own official English panel, falling back to
    Thai only when English is missing a value for that product; dates are
    normalized to 'YYYY-MM-DD'."""
    soup = BeautifulSoup(html_content, "html.parser")
    english_fields, thai_fields = _split_thai_english_panels(soup)

    details = {}
    for col in FDA_THAI_LABELS:
        eng_labels = FDA_ENGLISH_LABELS.get(col)
        val = _first_present(english_fields, eng_labels) if eng_labels else None
        if val is None:
            val = _first_present(thai_fields, FDA_THAI_LABELS[col])
        if val is not None:
            details[col] = val

    for date_col in ("FDA_Approve_Date", "FDA_Expire_Date"):
        if date_col in details:
            details[date_col] = _parse_fda_date(details[date_col])

    return details


def _get_full_details_selenium(regnos: str, driver) -> dict:
    """ดึงรายละเอียด FDA ด้วย Selenium (driver ต้องถูก inject เข้ามา)"""
    detail_url = f"{FDA_DETAIL_BASE}?regnos={regnos}&checkpage=2"
    try:
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.common.by import By

        driver.get(detail_url)
        time.sleep(15)

        try:
            alert = driver.switch_to.alert
            alert.accept()
            time.sleep(2)
        except Exception:
            pass

        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'สถานะใบรับจดแจ้ง')]"))
        )
        extracted = _parse_fda_html_to_json(driver.page_source)
        extracted["detail_url"] = detail_url
        return extracted
    except Exception as e:
        try:
            driver.save_screenshot(f"error_fda_{regnos}.png")
        except Exception:
            pass
        return {"detail_url": detail_url, "detail_error": str(e)}


class FDASearchAgent:
    """
    FDA Search Agent - ค้นหาข้อมูลผลิตภัณฑ์เครื่องสำอางจากฐานข้อมูล อย.
    รองรับการค้นหาด้วยหมายเลขจดแจ้ง (regnos / keywords)
    """

    def __init__(self, use_selenium: bool = True, headless: bool = False):
        self.use_selenium = use_selenium
        self.headless = headless
        self._driver = None
        self._http = _requests_session()

    def _launch_driver(self):
        import os
        import re
        import subprocess
        import undetected_chromedriver as uc
        # Known undetected_chromedriver bug on Windows: its __del__ tries to
        # quit() an already-closed process handle during garbage collection,
        # raising "OSError: WinError 6 The handle is invalid". We always
        # quit() explicitly ourselves, so disable the double-quit in __del__.
        uc.Chrome.__del__ = lambda self: None

        options = uc.ChromeOptions()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--no-first-run")
        options.add_argument("--no-default-browser-check")

        chrome_version = None
        candidates = [
            os.environ.get("CHROME_BIN"),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\Google\Chrome Beta\Application\chrome.exe",
            r"C:\Program Files\Google\Chrome Dev\Application\chrome.exe",
        ]
        for exe in candidates:
            if not exe or not os.path.exists(exe):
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

    def _get_driver(self):
        if self._driver is None:
            self._driver = self._launch_driver()
        return self._driver

    def _restart_driver(self):
        try:
            if self._driver is not None:
                self._driver.quit()
        except Exception:
            pass
        self._driver = self._launch_driver()
        return self._driver

    def search(self, keywords) -> list:
        """
        ค้นหาข้อมูล FDA สำหรับรายการ keywords/regnos ที่ให้มา ครอบคลุมทุกหมวด
        ที่ Oryor API คืนค่า (เครื่องสำอาง, อาหาร, ยา, เครื่องมือแพทย์ ฯลฯ)
        โดยจะเปิดเบราว์เซอร์ไปที่ cosmetica.fda.moph.go.th ก็ต่อเมื่อผลลัพธ์ที่
        จับคู่ได้เป็นการจดแจ้งเครื่องสำอางจริง ๆ เท่านั้น เพราะหน้านั้นไม่มีข้อมูล
        สำหรับหมวดอื่น

        Args:
            keywords: หนึ่ง keyword/regnos เป็น string เดี่ยว หรือ list ของ
                หลาย keyword ก็ได้ (เดิมถ้าใส่ string เดี่ยวจะถูกวนตัวอักษร
                ทีละตัวโดยไม่ตั้งใจ — แก้ไขแล้ว)

        Returns:
            list[dict]: ผลลัพธ์รวมพร้อมรายละเอียด
        """
        if isinstance(keywords, str):
            keywords = [keywords]

        driver = None  # launched lazily, only when we hit a cosmetic match
        all_results = []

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
                print(f"  Skipping non-numeric placeholder keyword: {keyword!r}")
                continue

            # The registry's own search API and detail portal expect the
            # plain digit string (e.g. '1140074650003'), not a dashed
            # display format some source files already use (e.g.
            # '11-4-00746-5-0003') — searching with dashes left in returns
            # no match at all, so strip them before searching. "query" in
            # the result still keeps the original as written for reference.
            search_keyword = keyword.replace("-", "").strip()

            try:
                print(f"[FDASearchAgent] Searching: {keyword}"
                      + (f" (as: {search_keyword})" if search_keyword != keyword else ""))
                response = self._http.get(
                    FDA_SEARCH_URL,
                    params={"keyword": search_keyword},
                    headers=FDA_HEADERS,
                    timeout=45,
                    verify=False,
                )
                response.raise_for_status()
                payload = response.json()
            except requests.exceptions.RequestException as e:
                all_results.append({"query": keyword, "error": str(e)})
                time.sleep(2)
                continue

            item = None
            if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                item = payload[0]
            elif isinstance(payload, dict):
                item = payload

            detail_data = {}
            if self.use_selenium and item and _is_cosmetic_category(item.get("typepro")):
                if driver is None:
                    driver = self._get_driver()
                for attempt in range(1, MAX_RETRIES + 1):
                    detail_data = _get_full_details_selenium(search_keyword, driver)
                    err = detail_data.get("detail_error", "")
                    if not err:
                        break
                    if _is_dead_session_error(err):
                        print(f"[FDASearchAgent] Browser session died, restarting Chrome "
                              f"(attempt {attempt}/{MAX_RETRIES}) ...")
                        driver = self._restart_driver()
                        continue
                    if attempt < MAX_RETRIES:
                        time.sleep(3)
            elif item:
                print(f"[FDASearchAgent] Category '{item.get('typepro', '?')}' is not "
                      f"cosmetics — skipping cosmetics detail portal.")
                detail_data = {
                    "category_note": f"Not a cosmetics registration (category: {item.get('typepro', '?')})"
                }

            # Build one normalized result row from the fast API's match
            # (Thai; covers every category) plus the cosmetics detail scrape
            # (English; cosmetics only) — then translate to English
            # throughout. This used to merge the raw Thai API payload
            # verbatim for anything the detail scrape didn't cover (i.e.
            # every non-cosmetics category), which is why those results
            # came back in Thai — fixed here.
            row_result = {"query": keyword}
            if item:
                row_result.update(_normalize_oryor_item(item))
            # Only let scraped values override the API fallback when
            # they're real values, not the page's own "-" / "Unknown"
            # placeholders.
            row_result.update({k: v for k, v in detail_data.items() if not _is_missing_fda_value(v)})
            row_result = _anglicize_fda_row(row_result)
            all_results.append(row_result)

            time.sleep(2)

        if driver:
            try:
                driver.quit()
            except Exception:
                pass
            self._driver = None

        return all_results

    def execute(self, keywords) -> dict:
        """
        Agent entry-point — ค้นหาข้อมูล FDA และคืนผลในรูปแบบ dict

        Args:
            keywords: string เดี่ยวหรือ list ของ keyword / เลขที่ใบรับจดแจ้ง

        Returns:
            dict: { "keywords": [...], "results": [...], "total": int }
        """
        try:
            results = self.search(keywords)
            return {
                "keywords": keywords if isinstance(keywords, list) else [keywords],
                "results": results,
                "total": len(results),
            }
        except Exception as e:
            import traceback
            return {"error": f"FDASearchAgent error: {e}", "traceback": traceback.format_exc()}


# Convenience function matching pattern of other agents
def get_fda(keywords, use_selenium: bool = True) -> list:
    """ดึงข้อมูล FDA สำหรับ keyword เดียว (string) หรือหลาย keyword (list) ที่ให้มา"""
    agent = FDASearchAgent(use_selenium=use_selenium)
    return agent.search(keywords)


# ── DataFrame-level FDA enrichment (shared by every product-related topic) ──
# Columns across the three e-commerce platforms that may carry an explicit
# FDA/health-product notification number (mirrors clean_name.py's
# FDA_RAW_COLUMN_ALIASES so both modules recognize the same column).
FDA_NOTI_COLUMN_ALIASES = [
    "fda_noti", "fda registration no.", "registration_number", "qualification_info",
]

FDA_ENRICHMENT_OUTPUT_COLUMNS = [
    "FDA_Company_Name", "FDA_Status", "FDA_Notify_Type",
    "FDA_License_No", "FDA_Approve_Date", "FDA_Expire_Date",
]


def _find_fda_noti_column(df):
    lower_cols = {str(c).strip().lower(): c for c in df.columns}
    for alias in FDA_NOTI_COLUMN_ALIASES:
        if alias in lower_cols:
            return lower_cols[alias]
    return None


def enrich_dataframe_with_fda(
    df,
    fda_noti_col: str = None,
    use_selenium: bool = True,
):
    """
    Enrich a product dataframe with FDA registry data by looking up each
    *unique* FDA_Noti value once (not once per row) and merging the result
    back in as FDA_Company_Name / FDA_Status / FDA_Notify_Type /
    FDA_License_No / FDA_Approve_Date / FDA_Expire_Date columns.

    This is the single shared enrichment step every product-related report
    topic (FDA Notification/OEM, Product Sales & Series Performance, ...)
    should run against once — call it upstream (e.g. per-platform, right
    after scraping/cleaning) and every downstream topic-builder that combines
    the platforms will already have FDA_Company_Name available, with no
    repeat registry lookups.

    Returns a COPY of df with those columns added. If df already has an
    FDA_Company_Name column (case-insensitively), no new registry lookup is
    performed — this function never re-scrapes an already-enriched dataframe
    — but existing FDA_Company_Name values still get run through
    _clean_fda_company_name() (harmless/no-op on already-clean names), since
    dataframes enriched by other pipelines (e.g. clean_name.py's
    enrich_fda_info, or an older run before that cleanup existed) may still
    have glued-on address text. If there's no FDA_Noti-like column or no
    usable values in it, df is returned unchanged (not an error — plenty of
    source data legitimately has none).
    """
    if df is None or df.empty:
        return df

    existing_company_col = next((c for c in df.columns if c.strip().lower() == "fda_company_name"), None)
    if existing_company_col:
        out = df.copy()
        out[existing_company_col] = out[existing_company_col].apply(_clean_fda_company_name)
        return out

    fda_col = fda_noti_col or _find_fda_noti_column(df)
    if not fda_col:
        return df

    # NOTE: df[fda_col].astype(str) alone is NOT enough to guarantee every
    # value becomes a real Python str — on an object-dtype column (the
    # normal case here, mixed real strings + real NaN/None cells), pandas'
    # astype(str) leaves genuine missing values as an actual float NaN
    # instead of stringifying them to "nan" (it only does that reliably on
    # a purely-numeric dtype column). The .replace({"nan": ""}) below never
    # matches those leftover floats, so a later `.lower()` call on one of
    # them blows up with "'float' object has no attribute 'lower'". Using
    # pd.isna() up front avoids relying on the dtype-dependent stringification.
    raw_values = df[fda_col].apply(lambda v: "" if pd.isna(v) else str(v).strip())
    raw_values = raw_values.replace({"nan": "", "None": "", "none": ""})
    unique_notis = sorted({v for v in raw_values if v and v.lower() not in ("nan", "none")})
    if not unique_notis:
        return df

    agent = FDASearchAgent(use_selenium=use_selenium)
    try:
        results = agent.search(unique_notis)
    finally:
        try:
            if agent._driver is not None:
                agent._driver.quit()
        except Exception:
            pass

    lookup = {}
    for r in results:
        noti = str(r.get("query", "")).strip()
        if noti:
            lookup[noti] = r

    out = df.copy()
    for col in FDA_ENRICHMENT_OUTPUT_COLUMNS:
        out[col] = raw_values.map(lambda v: lookup.get(v, {}).get(col))
    return out