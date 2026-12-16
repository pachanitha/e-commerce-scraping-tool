"""
Product Name & Feature Extractor using Typhoon AI  v9
- Extracts base English Product Name, Size (ml/g), and Pieces.
- Saves progress every 10 rows (checkpoint).
- Ctrl+C safely saves and exits — resume anytime.
- v9: Step 1 naming now optionally consults the row's scraped description
  (product_content/description) to resolve special-edition/collab/gift-set
  WRAPPER titles down to the real underlying product — see
  ════ WHEN A DESCRIPTION IS PROVIDED ════ in SYSTEM_PROMPT. Also:
  validate_category() now logs every category guess it has to blank out
  (CATEGORY_REJECTIONS / print_category_rejection_summary()) instead of
  silently dropping mismatched main/sub/group/leaf_category guesses.
"""

import json
import re
import random
import subprocess
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional
import os
from dotenv import load_dotenv
import pandas as pd
import requests

env_path = ".env"

# 2. Explicitly load the .env file from the api directory
#
#    NOTE: this used to call load_dotenv(".env") — a cwd-relative path that
#    silently loaded whichever (or no) .env happened to sit in the current
#    working directory, instead of the .env this script actually lives next
#    to. Depending on where the script was launched from, that meant env
#    vars like PRODUCT_CATEGORY_FILE resolved inconsistently (or not at
#    all) even with a correct .env file in place. Fixed to always use the
#    script-relative env_path computed above, matching product_agent.py and
#    health_check_agent.py.
load_dotenv(dotenv_path=env_path)

# ── Rate limiter config ───────────────────────────────────────────────────────
RATE_LIMIT_RPM       = 60
BASE_DELAY           = 60 / RATE_LIMIT_RPM
MAX_DELAY            = 120.0
BATCH_COOLDOWN       = 65.0
CONSECUTIVE_429_CAP  = 3
PER_ROW_RETRIES      = 3

# ── API config ────────────────────────────────────────────────────────────────
# Switched from OpenRouter to Typhoon (opentyphoon.ai) — Typhoon's REST API
# is OpenAI-compatible (same /chat/completions shape: model/messages/
# max_tokens/temperature in, choices[0].message.content out), so the
# existing requests.post() call sites below didn't need to change — only
# the endpoint, key, headers, and model names did.
# API key: reads TYPHOON_API_KEY from .env, falling back to TYPHOON_API for
# anyone who named the variable that way instead.
API_URL = "https://api.opentyphoon.ai/v1/chat/completions"
API_KEY = os.getenv("TYPHOON_API_KEY") or os.getenv("TYPHOON_API")

# When a category guess doesn't match product_category.xlsx, try one extra
# LLM call asking the model to pick the closest EXISTING path in the
# taxonomy instead of immediately blanking Sub_category/Segment (see
# _llm_repair_category() below). Costs one extra API call per rejected
# row, only when a rejection actually happens. Set
# ENABLE_CATEGORY_REPAIR=0 to disable and fall back to the old
# blank-on-rejection behavior.
ENABLE_CATEGORY_REPAIR = os.getenv("ENABLE_CATEGORY_REPAIR", "1").strip().lower() not in ("0", "false", "no")

# ── Model selection ────────────────────────────────────────────────────────
# Two separate models, tuned to the two very different jobs this script does:
#
# NAME_MODEL   — call_llm() / clean_product_data(): a short, mechanical
#   extraction (title -> name/brand/size/unit/pieces). An 8B model handles
#   this fine and keeps per-row cost/latency low.
#
# INSIGHT_MODEL — analyze_product_batch(): translation of mixed Thai/English
#   text, closed 4-level taxonomy classification (exact-string match against
#   product_category.xlsx), and 15 structured output fields per product.
#   This is a much harder constrained-generation task, and an 8B model was
#   observed to (a) mistranslate Thai terms (e.g. "คาร์มมิ่ง"/"Calming" ->
#   "Camming"), (b) drift on brand casing between calls ("MizuMi" vs
#   "Mizumi"), and (c) produce category guesses that don't survive
#   validate_category()'s exact-match check nearly as often as a larger
#   model does. Override via the INSIGHT_MODEL env var if you want to swap
#   providers/models without editing code.

# FIX: NAME_MODEL used to default to "typhoon-v2.1-12b-instruct", but that
# id has been observed returning HTTP 400 {"detail": "Model not found"} on
# this account/tier — confirmed by the run log, where EVERY row (not just
# some) logged "[LLM] Switching model 'typhoon-v2.1-12b-instruct' ->
# 'typhoon-v2.5-30b-a3b-instruct' after 1 failed attempt(s)". That's not a
# fallback safety net firing occasionally, it's the primary model failing
# 100% of the time and silently doubling the API calls (and latency) for
# every single row in the file, for no benefit — the fallback always ends
# up doing the real work anyway. Swapped the default so the model that
# actually works is tried FIRST; v2.1 is kept as a fallback (in case a
# different account/tier does have access to it) rather than dropped
# entirely. Override either via NAME_MODEL / NAME_MODEL_FALLBACKS env vars
# if your account's access differs.
NAME_MODEL    = os.getenv("NAME_MODEL", "typhoon-v2.5-30b-a3b-instruct")
INSIGHT_MODEL = os.getenv("INSIGHT_MODEL", "typhoon-v2.5-30b-a3b-instruct")

NAME_MODEL_FALLBACKS = [
    m.strip() for m in os.getenv(
        "NAME_MODEL_FALLBACKS",
        "typhoon-v2.1-12b-instruct",
    ).split(",") if m.strip()
]

# ── NVIDIA (build.nvidia.com NIM) as an additional provider ─────────────────
# build.nvidia.com's endpoints are OpenAI-compatible too (same request/
# response shape as Typhoon), so they can sit alongside Typhoon as extra
# fallback models without touching any of the parsing/retry code below —
# only the base URL, auth header, and model id differ per call. Routing is
# per MODEL NAME (see _endpoint_for_model() below), not a single global
# switch, so NAME_MODEL/INSIGHT_MODEL/INSIGHT_MODEL_FALLBACKS/QA_MODEL can
# each independently be a "typhoon-..." id or an NVIDIA "<publisher>/<model>"
# id (e.g. "deepseek-ai/deepseek-v4-flash-0731", "openai/gpt-oss-20b",
# "meta/llama-3.2-90b-vision-instruct") and every call automatically hits
# the right API.
#
# Whether it's actually "better" than Typhoon depends on the job: NVIDIA's
# catalog here is general-purpose (reasoning/coding/vision-tuned), while
# Typhoon is specifically tuned for Thai fluency — which is why an 8B
# general model used to mistranslate Thai terms (see the INSIGHT_MODEL note
# above). For THIS script's mixed Thai/English e-commerce text, Typhoon is
# kept as the default; NVIDIA's deepseek-v4-flash-0731 (a strong, free,
# general MoE model) is wired in as a fallback for resilience. Swap the
# defaults below (or set NAME_MODEL/INSIGHT_MODEL directly) to try an
# NVIDIA model as primary and compare quality yourself.
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY") or os.getenv("NVIDIA_KEY") or os.getenv("NVIDIA_API")


def _endpoint_for_model(model: str) -> tuple:
    """
    Returns (url, headers) for whichever provider `model` belongs to.
    Typhoon model ids all look like "typhoon-...". Anything else is assumed
    to be an NVIDIA build.nvidia.com NIM model id, which are always
    "<publisher>/<model-name>" (e.g. "deepseek-ai/deepseek-v4-flash-0731",
    "openai/gpt-oss-20b") — a shape Typhoon's ids never take, so this is a
    safe way to route without a separate per-model provider table.
    """
    if model and not model.startswith("typhoon-"):
        return NVIDIA_API_URL, {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        }
    return API_URL, HEADERS


def _prepare_request_payload(payload: dict) -> dict:
    """
    NVIDIA NIM's DeepSeek-V4 family (e.g. deepseek-ai/deepseek-v4-flash-0731)
    reasons by default and, per NVIDIA's own examples, expects an explicit
    chat_template_kwargs block on every request — omitting it is a known NIM
    failure mode where the call hangs/times out instead of returning
    (reported against several OpenAI-compatible clients that don't forward
    unrecognized fields). reasoning_effort is kept at "low": this script only
    wants the final structured JSON, which lands in message.content — the
    model's reasoning goes into a separate message.reasoning /
    reasoning_content field (per NVIDIA docs) and never pollutes what we
    parse — "low" just avoids burning the max_tokens budget (and the request
    latency) on deliberation for what is a mechanical extraction task. Every
    other model (Typhoon, other NVIDIA models) is passed through unchanged.
    Returns a shallow copy so the caller's payload/model-switching loop in
    analyze_product_batch() is never mutated by this.
    """
    model = payload.get("model", "")
    if "deepseek-v4" in model:
        payload = dict(payload)
        payload["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": "low"}
    return payload


def _safe_message_content(choice: dict) -> str:
    """
    choice["message"]["content"] is normally a string, but reasoning models
    (e.g. NVIDIA NIM's DeepSeek-V4 family) can legitimately return content:
    null when max_tokens is spent entirely on reasoning before any answer is
    written — NVIDIA's own docs call this out as expected behavior, not an
    error. Calling .strip() straight on that None used to raise an unhelpful
    AttributeError instead of being recognized as a truncation; this
    normalizes null/missing content to "" so callers can treat it exactly
    like the existing empty-response / finish_reason == "length" handling.
    """
    message = (choice or {}).get("message") or {}
    return (message.get("content") or "").strip()


def _raise_for_status_verbose(resp: "requests.Response") -> None:
    """
    Like resp.raise_for_status(), but the raised exception's message also
    includes the response body. requests' own HTTPError only ever says
    something like "400 Client Error: Bad Request for url: ..." — it drops
    the JSON error body the provider actually sent, which is where the real
    reason lives (invalid model id, over the token budget, bad payload
    field, auth issue, etc.). Every [ERROR] log line downstream that prints
    str(exc) is now self-diagnosing instead of requiring a fresh repro with
    print-debugging added just to see the body.
    """
    if resp.ok:
        return
    try:
        detail = resp.json()
    except ValueError:
        detail = resp.text[:500]
    raise requests.exceptions.HTTPError(
        f"{resp.status_code} {resp.reason} for url: {resp.url} — body: {detail}",
        response=resp,
    )

# FIX: analyze_product_batch() used to retry the SAME model up to
# max_retries times on a malformed/truncated JSON response — if that
# particular model was having a bad run (or is just unreliable at strict
# JSON for a given batch), every retry hit the identical failure mode and
# the batch was eventually dropped entirely (see the "Rows [...] never
# came back from analyze_product_batch()" / "STEP 2 INCOMPLETE" log
# lines). INSIGHT_MODEL_FALLBACKS gives analyze_product_batch() a second
# (and third, etc.) model to fall back to partway through its retries
# instead of just hammering the same model harder. Comma-separated,
# in priority order. Defaults to two cheap, structured-output-reliable
# models so this works out of the box even if the env var isn't set.
# Typhoon offers two chat models (typhoon-v2.5-30b-a3b-instruct and
# typhoon-v2.1-12b-instruct). For the NVIDIA cross-provider fallback, model
# choice was checked against each candidate's own model card for an
# explicit, official Thai-language claim (not just "multilingual" —
# mistranslated Thai is exactly the failure mode this script has hit
# before, see the INSIGHT_MODEL note above), since this pipeline's whole
# job is mixed Thai/English text:
#   • meta/llama-3.2-90b-vision-instruct — Meta's own model card explicitly
#     lists Thai as one of 8 officially-supported languages for TEXT-ONLY
#     tasks (image+text is English-only, but every call here is text-only).
#     This is the only model in the given NVIDIA lineup with a named,
#     official Thai claim — picked as the primary NVIDIA fallback.
#   • deepseek-ai/deepseek-v4-flash-0731 — kept as a second-tier fallback
#     (strong general MoE model, free) but its card only advertises
#     coding/reasoning/agentic use, with no official Thai claim.
#   • Not used at all: gpt-oss-20b (no published language list, English/
#     reasoning-oriented), gemma-4-31b-it (140+ languages pretrained but no
#     Thai named explicitly), diffusiongemma-26b-a4b-it (experimental
#     diffusion LLM, no language guarantees), paligemma (vision/OCR model,
#     not built for this kind of structured text extraction),
#     llama-guard-4-12b (a safety classifier, not a generation model — it
#     can't do this task at all), muse-glimmer-30b (no published model card
#     found to verify language support against).
# See _endpoint_for_model() above for how each id is routed to the right
# API automatically.
INSIGHT_MODEL_FALLBACKS = [
    m.strip() for m in os.getenv(
        "INSIGHT_MODEL_FALLBACKS",
        "typhoon-v2.1-12b-instruct,meta/llama-3.2-90b-vision-instruct,deepseek-ai/deepseek-v4-flash-0731",
    ).split(",") if m.strip()
]

# Back-compat alias: any external code importing MODEL still gets the
# name-cleaning model (its historical behavior).
MODEL = NAME_MODEL

NEW_COLUMNS = [
    "Industry",
    "Category",
    "Sub_category",
    "Segment",
    "Product_Type",
    "Key_Benefits",
    "Primary_Use_Case",
    "Texture_Finish",
    "Target_Users",
    "Ingredient_Functions",
    "Performance_Claims",
    "Additional_Attributes",
    "Product_Insights",
    "FDA_Noti",
]

# FDA_Noti is legitimately blank on almost every row (it's only ever filled
# when a real registration/notification number is explicitly present in the
# scraped text — see analyze_product_batch()'s prompt). Lumping it in with
# the other NEW_COLUMNS in the "returned EMPTY" debug check made that check
# fire on ~90% of rows regardless of whether anything was actually wrong,
# burying the fields (Segment, etc.) that the prompt says should never be
# blank. Split so the debug log only flags genuinely unexpected blanks.
OPTIONAL_COLUMNS = ["FDA_Noti", "Additional_Attributes"]
REQUIRED_COLUMNS = [c for c in NEW_COLUMNS if c not in OPTIONAL_COLUMNS]

# ── Category taxonomy (loaded from product_category.xlsx) ────────────────────
# Resolution order:
#   1. PRODUCT_CATEGORY_FILE env var, taken as-is (works for an absolute
#      path, or a relative path when the script happens to be launched from
#      the expected cwd).
#   2. The same env var, but resolved relative to THIS SCRIPT's directory
#      instead of the current working directory. This covers the common
#      failure mode where PRODUCT_CATEGORY_FILE is a relative path in .env
#      (e.g. "workspace/memory/product_category.xlsx") but the script gets
#      launched from a different cwd (a scheduler, a different terminal, a
#      VS Code debug config with its own "cwd" setting, etc.) — the file
#      exists, but not relative to wherever the process happened to start.
#   3. The project's actual memory/ folder: <workspace_root>/memory/
#      product_category.xlsx, where workspace_root is two levels up from
#      this script (api/tools/clean_name.py -> api -> workspace root). This
#      is the SAME "tools/../../memory/" convention health_check_agent.py
#      already uses to find its own memory/ folder (visible in its own
#      report-output paths) — added because a stale/incorrect
#      PRODUCT_CATEGORY_FILE value (e.g. a literal
#      "workspace/memory/product_category.xlsx" left over from a different
#      folder layout) doesn't resolve under candidates 1 or 2 either, since
#      it re-prepends "workspace" onto a path that's already inside
#      workspace/. This candidate is layout-based rather than env-value-
#      based, so it still finds the real file even when the env var is
#      simply wrong.
#   4. product_category.xlsx sitting next to this script (portable default —
#      works the same on Windows, Linux, S3-mounted paths, etc.).
# The old hardcoded "workspace/memory/product_category.xlsx" fallback has
# been removed: it only ever worked on the original dev's Windows machine and
# would silently fail (→ empty taxonomy → blank categories) everywhere else.
def _resolve_category_file() -> tuple:
    """Returns (resolved_path, candidates_tried) for diagnostics."""
    script_dir = Path(__file__).resolve().parent
    env_value = os.getenv("PRODUCT_CATEGORY_FILE")
    candidates = []
    if env_value:
        candidates.append(Path(env_value))
        if not Path(env_value).is_absolute():
            candidates.append(script_dir / env_value)
    # workspace_root/memory/product_category.xlsx, matching the
    # tools/../../memory/ convention used elsewhere in this codebase.
    candidates.append(script_dir.parent.parent / "memory" / "product_category.xlsx")
    candidates.append(script_dir / "product_category.xlsx")

    for c in candidates:
        if c.exists():
            return str(c), candidates
    # Nothing found on disk — return the first (most-intended) candidate so
    # the error message in load_category_taxonomy() below points at it, but
    # keep the full candidate list so that error message can show everywhere
    # else it looked too.
    return str(candidates[0]), candidates


CATEGORY_FILE, _CATEGORY_FILE_CANDIDATES = _resolve_category_file()


def _build_lower_cols(df) -> dict:
    """
    Build a lowercase-name -> actual-column-name lookup dict, used
    throughout this file wherever a column needs to be found regardless of
    its exact casing.

    This exists because platform exports can contain TWO columns that
    collide once lowercased — e.g. this script's own AI-computed
    'Sub_category' (from NEW_COLUMNS) alongside a platform's raw, often-
    unpopulated native 'sub_category' scrape field. Confirmed in practice:
    watsons_brand_..._extracted.xlsx has both 'Category'/'category' and
    'Sub_category'/'sub_category' pairs, with the lowercase raw versions
    100% blank. A plain `{c.lower(): c for c in df.columns}` dict
    comprehension lets whichever column comes LAST in column order win
    silently — which happened to be the blank raw column every time,
    discarding the real AI-generated category data through every
    downstream lookup (_lookup(), MASTER_COLUMN_ALIASES, etc.) without any
    error or warning.

    Fix: when two (or more) columns collide case-insensitively, keep
    whichever one actually has more non-null data, rather than whichever
    happens to sit later in the sheet.
    """
    best: dict = {}
    best_nonnull: dict = {}
    for c in df.columns:
        key = str(c).strip().lower()
        try:
            nonnull = int(df[c].notna().sum())
        except Exception:
            nonnull = 0
        if key not in best or nonnull > best_nonnull[key]:
            best[key] = c
            best_nonnull[key] = nonnull
    return best


def _title_fix(value: str) -> str:
    """Normalise inconsistent casing (e.g. 'Personal care' vs 'Personal Care')."""
    small_words = {"and", "of", "for", "&"}
    words = value.split()
    return " ".join(w if w.lower() in small_words else w[:1].upper() + w[1:] for w in words)


class CategoryTaxonomyError(RuntimeError):
    """Raised when product_category.xlsx can't be found/read/parsed.

    This is intentionally a hard failure rather than a silent [] fallback:
    if the taxonomy fails to load, the LLM prompt tells the model there is
    no taxonomy and to leave main_category/sub_category/group_category/leaf_category blank,
    and validate_category() stops validating anything. That combination used
    to fail *silently* (just a console [WARN] easy to miss in a batch log),
    so every row in the run would quietly get blank categories. Raising here
    forces the caller to notice immediately instead of discovering it after
    processing thousands of rows.
    """


def load_category_taxonomy(path: str = CATEGORY_FILE, strict: bool = True) -> dict:
    """
    Load the L1 -> L2 -> [L3, ...] taxonomy from product_category.xlsx.

    If strict=True (default), raises CategoryTaxonomyError when the file is
    missing/unreadable/malformed instead of silently returning {}. Pass
    strict=False only for tooling that intentionally wants to run without a
    taxonomy (e.g. a quick ad-hoc script) and is prepared for blank
    main_category/sub_category/group_category/leaf_category output.
    """
    try:
        df = pd.read_excel(path, sheet_name=0)
    except Exception as e:
        tried = "\n  - ".join(str(c) for c in _CATEGORY_FILE_CANDIDATES) if path == CATEGORY_FILE else path
        msg = (
            f"Could not load category taxonomy from '{path}': {e}. "
            f"Paths tried, in order:\n  - {tried}\n"
            f"Set the PRODUCT_CATEGORY_FILE environment variable to the "
            f"correct location of product_category.xlsx, or place the file "
            f"next to clean_name.py."
        )
        if strict:
            raise CategoryTaxonomyError(msg) from e
        print(f"  [WARN] {msg}", flush=True)
        return {}

    if df.shape[1] < 4:
        msg = f"'{path}' does not have 4 columns — category taxonomy disabled."
        if strict:
            raise CategoryTaxonomyError(msg)
        print(f"  [WARN] {msg}", flush=True)
        return {}

    df = df.iloc[:, :4].copy()
    df.columns = ["l1", "l2", "l3", "l4"]
    df = df.fillna("").astype(str)
    for col in df.columns:
        df[col] = df[col].str.strip()
    df = df[(df["l1"] != "") & (df["l2"] != "") & (df["l3"] != "") & (df["l4"] != "")]
    # Normalise casing at every level (not just l1) so that e.g. "Bath and
    # Shower" / "bath and shower" in the source sheet merge into one branch
    # instead of silently becoming two separate, duplicate tree branches.
    df["l1"] = df["l1"].apply(_title_fix)
    df["l2"] = df["l2"].apply(_title_fix)
    df["l3"] = df["l3"].apply(_title_fix)
    df["l4"] = df["l4"].apply(_title_fix)

    # tree: l1 -> l2 -> l3(group_category) -> [l4(leaf_category), ...]
    tree: dict = {}
    for _, row in df.iterrows():
        l1, l2, l3, l4 = row["l1"], row["l2"], row["l3"], row["l4"]
        tree.setdefault(l1, {}).setdefault(l2, {}).setdefault(l3, set()).add(l4)

    # Convert leaf sets to sorted lists for deterministic prompt text.
    for l1, l2_map in tree.items():
        for l2, l3_map in l2_map.items():
            for l3, l4_set in l3_map.items():
                l3_map[l3] = sorted(l4_set)
    return tree


def format_taxonomy_for_prompt(tree: dict) -> str:
    """Render the taxonomy as an indented text block for the system prompt."""
    if not tree:
        return "(No category taxonomy available — leave main_category/sub_category/group_category/leaf_category blank.)"
    lines = []
    for l1 in sorted(tree):
        lines.append(f"- {l1}")
        for l2 in sorted(tree[l1]):
            lines.append(f"    - {l2}")
            l3_map = tree[l1][l2]
            for l3 in sorted(l3_map):
                l4_list = ", ".join(l3_map[l3])
                lines.append(f"        - {l3}: {l4_list}")
    return "\n".join(lines)


# Set PRODUCT_CATEGORY_OPTIONAL=1 in the environment to allow the module to
# import even without a taxonomy (categories will just come out blank). This
# should stay UNSET in normal extraction runs — the whole point is to catch
# a missing/misconfigured product_category.xlsx immediately, not after a
# multi-hour batch job has finished writing blank categories for every row.
_CATEGORY_STRICT = os.getenv("PRODUCT_CATEGORY_OPTIONAL", "").strip().lower() not in (
    "1", "true", "yes",
)
try:
    CATEGORY_TREE = load_category_taxonomy(strict=_CATEGORY_STRICT)
except CategoryTaxonomyError as e:
    raise CategoryTaxonomyError(
        f"{e}\n\n"
        f"Refusing to continue: main_category/sub_category/group_category/leaf_category would "
        f"silently come out blank for every row otherwise. If this is "
        f"intentional (e.g. a run that doesn't need categories), set "
        f"PRODUCT_CATEGORY_OPTIONAL=1 in the environment to proceed anyway."
    ) from e

CATEGORY_TAXONOMY_TEXT = format_taxonomy_for_prompt(CATEGORY_TREE)

# Reverse index: sub_category (L2) name -> list of main_category (L1) keys
# that contain it. Built once from whatever CATEGORY_TREE actually loaded, so
# it stays correct no matter what product_category.xlsx contains. Used by
# validate_category()'s level-shift fallback below — see that function's
# docstring for why this is needed.
L2_NAME_TO_L1S: dict = {}
for _l1, _l2map in CATEGORY_TREE.items():
    for _l2 in _l2map:
        L2_NAME_TO_L1S.setdefault(_l2.lower(), []).append(_l1)

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT v9
# v9 changes: explicit rules to stop the LLM inconsistently dropping trailing
# variant/model words (Pore/Tightening/Balancing/Acne, X/Plus, flavor names,
# numeric line codes like 16.8/20.10/Vol.2) and to stop leaving count-unit
# words (Tablets/Capsules/Softgels/Sachets) inside product_name_clean instead
# of product_size/size_unit. See _canonicalize_name() guardrail below for the
# code-level backstop, and clean_product_data()'s cache for exact-duplicate
# titles, which previously could get two different answers from two separate
# (non-cached) LLM calls.
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a product data extractor. Given a raw e-commerce product title (Thai/English mix), return ONLY a JSON object:
{"product_name_clean": <string or "Other">, "brand_name": <string or null>, "product_size": <"40"/"30"/null (NUMBER ONLY, no unit)>, "size_unit": <"ml"/"g"/null>, "product_pieces": <integer or null>}

════ WHEN TO OUTPUT "Other" ════

Output product_name_clean = "Other" when ANY of these is true:

1. FREE-GIFT keywords anywhere in title:
   ของแถมห้ามซื้อ | แถมฟรี | รับฟรี | Free Gift | Not for sale | มูลค่า | รับสินค้าฟรี | Coming Soon

2. MULTI-SKU BUNDLE — two or more DIFFERENT product types joined by & / + / และ:
   e.g. "Essence & Gel Cream", "Serum & Gel Cream & Essence", "Serum + Moisturizer",
        "เซรั่ม & เจล ครีม", "น้ำตบ & เจล ครีม & เซรั่ม"
   → Always "Other"

3. VAGUE SET — title is a set/เซต/Box set with ONLY Thai marketing description and NO
   specific English product name (no product line like Serum, Cream, Essence, etc.):
   • "Srichand set คืนบาลานซ์ผิวพร้อมปรับสมดุล 2 ชิ้น"   → Other
   • "SRICHAND เซตลดฝ้ากระพร้อมเติมน้ำให้ผิว 2 ชิ้น"     → Other
   • "SRICHAND เซตคู่หูน้ำตบผิวชุ่มชื้นคืนความบาลานซ์"   → Other
   • "SRICHAND เซตผิวแข็งชุ่มชื้น 72 ชม. 2 ชิ้น"         → Other
   • "Srichand Box set เอ็นชานเท็ด Enchanted"              → Other
   • "[Set 3Pcs] SRICHAND ศรีจันทร์ ฟื้นฟูกระจ่างใสยาวนาน" → Other
   RULE: Do NOT translate Thai marketing copy into a product name.
   If you cannot name a specific product type in English, output "Other".

4. GLOWolution / combined-line sets:
   e.g. "Set SRICHAND Phyto Camellia PDRN GLOWolution" → Other

════ WHAT TO KEEP (non-Other) ════
• Brand + product line + variant. Always start with the Brand.
• A multi-pack of ONE product (same SKU) is NOT "Other" — extract base SKU name.
• Keep SPF numbers (SPF50, SPF50+) — they identify the product.
• Keep PA ratings (PA+, PA++, PA+++, PA++++) right alongside the SPF number
  (e.g. "SPF50+ PA++++") — two products that differ only by PA rating are
  DIFFERENT SKUs of the same line and must not be collapsed into one name.
• Translate Thai product names to English ONLY when a clear English equivalent exists
  in the title or the product type is unambiguous.
• KEEP EVERY ENGLISH VARIANT/MODEL WORD that identifies a genuinely different
  FORMULA or PRODUCT LINE — these distinguish one SKU from another. NEVER
  shorten or drop them, even if they look like filler:
    - Skin-concern / function words: Pore, Tightening, Balancing, Acne, Brightening,
      Firming, Whitening, etc. (e.g. "Toner Pad Pore Tightening" is NOT the same
      product as "Toner Pad Pore" or "Toner Pad" — keep the full phrase).
    - Version letters/words: X, Plus, +, Pro, Max.
    - Numeric model/line codes that sit right after the brand or product line
      (e.g. "16.8", "20.10", "Vol.2", a trailing "6" in "Asta Concentrate 6") —
      these are NOT sizes/pieces, they are part of the product's identity and
      must be kept exactly where they appear, in EVERY title for that product —
      including titles that are otherwise mostly in Thai. Do not drop the code
      just because the rest of the sentence around it is in Thai.
• DROP shade/color names and flavor/scent names entirely — these are the SAME
  base SKU merely sold in different colors/flavors, and must ALL collapse to
  ONE shared product_name_clean:
    - Shade/color names, with or without a leading "#": #Baby Blue, #Peach,
      #Deep Peach, #Super Deep Peach, #Light Peach, #01 Light, #02 Medium, etc.
      Drop the ENTIRE shade token (the "#", any leading shade code number, and
      the shade name) — "Gentle Colors AI Concealer 4.6g #01 Light" and
      "Gentle Colors AI Concealer 4.6g #04 Deep" must BOTH produce the exact
      same product_name_clean: "Gentle Colors AI Concealer".
    - Flavor/scent names immediately followed by the word "Flavor"/"Flavour":
      Chocolate Malt Flavor, Vanilla Flavor, Natural Flavor, Rose Flavor, etc.
      Drop the flavor word(s) AND the trailing "Flavor"/"Flavour" itself, but
      keep any version word (Plus, X, Pro, Max) that sits in front of it —
      "... Fiber Plus Chocolate Malt Flavor" and "... Fiber Plus Natural Flavor"
      must BOTH produce "... Fiber Plus".
• STOP the name at the last true SKU-identifying word (brand + product line +
  numeric code + variant/shade/flavor). Do NOT continue into a marketing
  tagline or benefit-description sentence that follows it — e.g. a translated
  Thai description like "Advanced Probiotics Formula. Adjusts Fluctuating
  Conditions, Restores Intestinal Balance." is descriptive copy, not part of
  the SKU name, even though it reads as plain English with no Thai mixed in.
• CONSISTENCY RULE: if the same product line/variant appears in the title, the
  wording of product_name_clean must be complete and stable — do not sometimes
  include a variant word and sometimes omit it. When in doubt, KEEP the word
  rather than drop it; omitting words is the more common mistake.
• "BUY X, FREE Y" BUNDLES (bare "free"/"ฟรี", not the FREE-GIFT keywords in
  rule 1 above, and not joined by & / + / และ so rule 2 doesn't apply either):
  when a title names a paid product X and then a bare "free"/"ฟรี" followed
  by a DIFFERENT product Y, extract ONLY X — brand, product line, and SPF/PA
  if X's own formula has one — and completely ignore Y and its piece count.
  product_pieces reflects ONLY X's own count; if a count for X isn't stated
  separately from Y's, default it to 1. Never let Y's piece count leak into
  X's product_pieces just because it's the last number in the title.
  e.g. "MizuMi UV Water Serum 40g free MizuMi UV Sport 2 ชิ้น" → the "2 ชิ้น"
  belongs to the free "MizuMi UV Sport", not to Water Serum, so
  product_pieces is 1, not 2.

════ WHAT TO STRIP from product_name_clean ════
• All Thai text (unless translating a known product type)
• Pack tags: [6pcs], [3pcs], [แพ็ค5], [ใหม่], [Bogo], [1 FREE 1], [1FREE1], [Set NPcs]
• Shade/SKU codes: "120 BEIGE", "(CMO)", "(CNW1)"
• Suffixes: "(AMS)", ขนาด, แบบซอง
• Count/unit words that describe HOW MANY units are in the pack — these belong in
  product_size + size_unit, never in the name: Tablets, Capsules, Softgels,
  Sachets, Pieces, เม็ด, แคปซูล, ซอง (e.g. "30 Tablets" → product_size "30",
  size_unit "Tablets" — do NOT leave "30 Tablets" inside product_name_clean).

════ WHEN A DESCRIPTION IS PROVIDED ════
Some inputs include a DESCRIPTION section (the scraped product-detail-page
text) in addition to TITLE. Use it ONLY for this purpose: resolving which
real product a TITLE is describing when the title itself is a
special-edition / collab / gift-set WRAPPER around one underlying product.

  Example pattern: "[Special Set] Mizumi X Pp Krit Box Sleeve Special
  Edition Vol.2 Pdrn Black Mask That Elevates Skin to Look Youthful Skin
  Is Firm and Plump in One Sheet." — the title is packaging/marketing
  language (collab partner name "Pp Krit", "Box Sleeve", "Special Edition",
  "Vol.2") wrapped around one real product. If the DESCRIPTION identifies
  that product more precisely (e.g. as "MizuMi PDRN Platinum Black Mask"),
  use the description's naming — do not keep the collab/edition wrapper
  language in product_name_clean.

Rules:
- The description NEVER overrides the "Other" rules above — a title that is
  a genuine multi-SKU bundle or a vague Thai set (════ WHEN TO OUTPUT
  "Other" ════) is still "Other" even if the description discusses one
  product's ingredients or benefits at length.
- Never invent a product name that isn't grounded in EITHER the title or
  the description — do not guess a plausible-sounding name from category
  knowledge alone.
- If TITLE alone already gives a clear, confident product_name_clean per
  the rules above, keep it — a differently-worded description is not a
  reason to override an already-correct title-based name.
- Still apply every other rule above (brand-first, keep SPF/PA, keep
  variant/model words, drop shade/flavor, stop before marketing taglines)
  to whichever name you settle on.

════ BRAND NAME ════
• Extract ONLY the brand — the same brand token that starts product_name_clean —
  as its own field, normalised to the brand's standard Latin spelling/casing
  (e.g. "ศรีจันทร์" / "Srichand" / "SRICHAND" → "SRICHAND").
• Known brand casings you MUST use exactly, regardless of how the raw title
  spells them: "MizuMi" (not "Mizumi"/"MIZUMI"), "SRICHAND" (all caps),
  "Gentle Colors", "Bomi", "Sureeporn" (the raw title spells this brand only
  in Thai script, "สุรีย์พร" — always romanize it as "Sureeporn"; NEVER as
  "Suriyaporn", "Sriraporn", "Srirayaporn", or any other guess). Every row
  for the same brand must use the SAME casing — this matters even across
  separate, independent extractions of different rows, since two spellings
  of one brand split it into two brands downstream.
• brand_name is independent of the "Other" decision: extract it whenever the
  brand is identifiable in the title, EVEN IF product_name_clean is "Other".
• null only if no brand can be identified anywhere in the title.

════ PRODUCT SIZE & SIZE UNIT ════
• product_size is the NUMBER ONLY (as a string, no unit attached): "40", "30", "4.5"
• size_unit is the unit ONLY: "ml", "g", etc.
• Convert Thai units first: "4.5 กรัม" → size "4.5", unit "g"; "150 มล." → size "150", unit "ml"
• Both null if no size is found. Never merge them back into one string.

════ PRODUCT PIECES ════
• [6pcs/Box]=6, [3pcs]=3, [แพ็ค5]=5, x7ชิ้น=7, N ชิ้น=N, N กล่อง=N, N ซอง=N
• [1 FREE 1] or [1FREE1] = 2, [Bogo] alone = 2, [Bogo][12pcs/Box] = 12
• Default 1 when no pack indicator (non-Other rows only)
• "Other" rows: extract pieces count if clearly stated, else null

════ EXAMPLES ════

Input: Srichand set คืนบาลานซ์ผิวพร้อมปรับสมดุล 2 ชิ้น
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": 2}

Input: SRICHAND เซตลดฝ้ากระพร้อมเติมน้ำให้ผิว 2 ชิ้น
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": 2}

Input: SRICHAND เซตคู่หูน้ำตบผิวชุ่มชื้นคืนความบาลานซ์ 2 ชิ้น
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": 2}

Input: SRICHAND เซตผิวแข็งชุ่มชื้น 72 ชม. 2 ชิ้น
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": 2}

Input: Srichand Box set เอ็นชานเท็ด Enchanted
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": null}

Input: SRICHAND ศรีจันทร์ น้ำตบ สกิน มอยส์เจอร์ เบิร์ส เอสเซนส์ & เจล ครีม / Skin Moisture Burst Essence & Gel Cream
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": null}

Input: SRICHAND Skin Moisture Burst Essence 150 ml. & Skin Moisture Burst Gel Cream 10ml (Sachet)
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": null}

Input: [Set 3Pcs] SRICHAND ศรีจันทร์ ฟื้นฟูกระจ่างใสยาวนานขั้นสุด
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": 3}

Input: Set SRICHAND Phyto Camellia PDRN GLOWolution
Output: {"product_name_clean": "Other", "brand_name": "SRICHAND", "product_size": null, "size_unit": null, "product_pieces": null}

Input: [ของแถมห้ามซื้อ] Sunlution Rosia Ultra Protection Serum SPF50+PA++++ 7ml 5ซอง
Output: {"product_name_clean": "Other", "brand_name": null, "product_size": null, "size_unit": null, "product_pieces": null}

Input: [6pcs/Box] SRICHAND ศรีจันทร์น้ำตบสกิน มอยส์เจอร์ เบิร์ส เอสเซนส์ Skin Moisture Burst Essence (7ml.)
Output: {"product_name_clean": "SRICHAND Skin Moisture Burst Essence", "brand_name": "SRICHAND", "product_size": "7", "size_unit": "ml", "product_pieces": 6}

Input: [1 FREE 1] SRICHAND ซันลูชั่น แอคเน่ แคร์ ซันสกรีน เอสพีเอฟ 50+ พีเอ++++ ขนาด 40 มล.
Output: {"product_name_clean": "SRICHAND Sunlution Acne Care Sunscreen SPF50+ PA++++", "brand_name": "SRICHAND", "product_size": "40", "size_unit": "ml", "product_pieces": 2}

Input: [3pcs] SRICHAND ศรีจันทร์ สกิน มอยส์เจอร์ เบิร์ส เจลครีม ขนาด 10 มล. Skin Moisture Burst Gel Cream 10ml
Output: {"product_name_clean": "SRICHAND Skin Moisture Burst Gel Cream", "brand_name": "SRICHAND", "product_size": "10", "size_unit": "ml", "product_pieces": 3}

Input: SRICHAND ซันลูชั่น โรเซีย อัลตร้า โปรเทคชั่น เซรั่ม ซันสกรีน เอสพีเอฟ50+ พีเอ++++ 40ml Rosia
Output: {"product_name_clean": "SRICHAND Rosia Ultra Protection Sunscreen Serum SPF50+ PA++++", "brand_name": "SRICHAND", "product_size": "40", "size_unit": "ml", "product_pieces": 1}

Input: SRICHAND ศรีจันทร์แบร์ทูเพอเฟค ทรานซ์ลูเซนท์ คอมแพค พาวเดอร์ ขนาด 4.5 กรัม Bare To Perfect Translucent Compact Powder
Output: {"product_name_clean": "SRICHAND Bare To Perfect Translucent Compact Powder", "brand_name": "SRICHAND", "product_size": "4.5", "size_unit": "g", "product_pieces": 1}

Input: SRICHAND ศรีจันทร์ ฟิลลิน มี แมทต์ ลิควิด ลิป 10 เฉดสี / Feelin' Me Matte Liquid Lip (3 g)
Output: {"product_name_clean": "SRICHAND Feelin Me Matte Liquid Lip", "brand_name": "SRICHAND", "product_size": "3", "size_unit": "g", "product_pieces": 1}

Input [1 หลอด] MizuMi UV Water Serum SPF50+ PA++++ 40g  No.1 Best Selling Sunscreen เซรั่มกันแดด บางเบา ไม่อุดตัน ปกป้องสูงสุด.
Output: {"product_name_clean": "MizuMi UV Water Serum SPF50+ PA++++", "brand_name": "MizuMi", "product_size": "40", "size_unit": "g", "product_pieces": 1}

Input: แป้งพัฟ สุรีย์พร 10 ตลับ 1,500 บาท - Sureeporn Powder แป้งพัฟสุรีย์พร 10 ตลับ
Output: {"product_name_clean": "Sureeporn Powder", "brand_name": "Sureeporn", "product_size": null, "size_unit": null, "product_pieces": 10}

Input: 【LIVE】เซ็ตแปรงแต่งหน้า 6 ชิ้น สุรีย์พร
Output: {"product_name_clean": "Other", "brand_name": "Sureeporn", "product_size": null, "size_unit": null, "product_pieces": 6}

Input: 【เฉพาะในไลฟ์สด】สุรีย์พร ลิปแอนด์ล็อค 04-แดงสว่าง 1 แท่ง ราคาพิเศษ
Output: {"product_name_clean": "Sureeporn Lip & Lock", "brand_name": "Sureeporn", "product_size": null, "size_unit": null, "product_pieces": 1}
(ลิปแอนด์ล็อค is a phonetic transliteration of "Lip & Lock" — this brand's
actual lip-product line name, not vague Thai marketing copy — so it is a
real, identifiable single SKU. "04-แดงสว่าง" is a shade code+name — drop it.)

Input: Sureeporn matte dee - ลิปแมทดี สุรีย์พร
Output: {"product_name_clean": "Sureeporn Matte Dee", "brand_name": "Sureeporn", "product_size": null, "size_unit": null, "product_pieces": 1}
(ลิปแมทดี = "Lip Matte Dee" — "ลิป"/Lip is unambiguous here, but "Matte Dee" is
already the product line name given in English on the same title ("Sureeporn
matte dee"), so use that English wording rather than re-translating "ลิป" into
the name — the brand + line name alone already identifies the SKU.)

Input: Sureeporn สุรีย์พร เซเว่นเดย์ คอลเลคชั่น ลิปส์ 2ก. 03 โรสวูด ฮาร์โมนี
Output: {"product_name_clean": "Sureeporn Seven Day Collection Lips", "brand_name": "Sureeporn", "product_size": "2", "size_unit": "g", "product_pieces": 1}
(Thai script here is a phonetic transliteration of English loanwords, not
Thai marketing copy — "เซเว่นเดย์"="Seven Day", "คอลเลคชั่น"="Collection",
"ลิปส์"="Lips". Translate transliterated loanwords like this the same as any
other clear English equivalent; "03 โรสวูด ฮาร์โมนี" is a shade name — drop it.)

Input: 【LIVE】ลิปแมท มินิอาย By สุรีย์พร ซื้อ 1 แถม 1
Output: {"product_name_clean": "Sureeporn Lip Matte Mini Eye", "brand_name": "Sureeporn", "product_size": null, "size_unit": null, "product_pieces": 2}
("ซื้อ 1 แถม 1" = "Buy 1 Get 1 Free" is a QUANTITY promotion on the SAME
product, not a bundle of different products — it does not make a title
"Other" the way "แถมฟรี <a different item>" does. Name the product normally
and set product_pieces to the total quantity the customer receives (2), the
same as you would for "1แถม1" anywhere else in a title.)

Input Mizumi UV Water Serum 40g free Mizumi UV Sport 2 ชิ้น.
Output: {"product_name_clean": "MizuMi UV Water Serum SPF50+ PA++++", "brand_name": "MizuMi", "product_size": "40", "size_unit": "g", "product_pieces": 1}
(Per the "BUY X, FREE Y" rule above: "MizuMi UV Sport" is a free bonus item, not what's being sold — ignore it and its "2 ชิ้น" count entirely. Only MizuMi UV Water Serum is extracted, with its own product_pieces defaulting to 1 since no separate count is given for it. This particular product line only ever ships as SPF50+ PA++++, so use the full name even though this title never says "SPF".)

Input: MizuMi Black Nova Toner Pad Pore Tightening (80 แผ่น) โทนเนอร์แพดเคลียร์รูขุมขนล้ำลึก สูตรเพื่อผิวรูขุมขนกว้าง คุมมัน
Output: {"product_name_clean": "MizuMi Black Nova Toner Pad Pore Tightening", "brand_name": "MizuMi", "product_size": "80", "size_unit": "Pieces", "product_pieces": 1}
(Keep "Pore Tightening" in full — dropping either word would wrongly merge this with the plain "Toner Pad Pore" or "Toner Pad Pore Balancing" variants, which are different SKUs.)

Input: [สูตรลดสิว] Bomi Zincne X 30 Tablets โบมิ ซิงค์เน่ เอ็กซ์ วิตามินผิวเข้มข้น ลดความมัน และการอักเสบของสิว เผยผิวใส
Output: {"product_name_clean": "Bomi Zincne X", "brand_name": "Bomi", "product_size": "30", "size_unit": "Tablets", "product_pieces": 1}
(Keep the model letter "X" — it is part of the product line, not decoration. Move "30 Tablets" out of the name and into product_size/size_unit; never leave a trailing count-unit phrase inside product_name_clean.)

Input: Bomi Isolated Plant Protein Fiber Plus Chocolate Malt Flavor (10x40g) โปรตีนพืชสูตรอัพเกรด โปรตีนสูง หวานน้อย กินง่าย
Output: {"product_name_clean": "Bomi Isolated Plant Protein Fiber Plus", "brand_name": "Bomi", "product_size": "40", "size_unit": "g", "product_pieces": 10}
(Drop the flavor name "Chocolate Malt Flavor" entirely, but keep "Plus" — it's a version word, not part of the flavor. A title with "Natural Flavor" or "Vanilla Flavor" instead must produce this EXACT SAME product_name_clean, since it's the same base SKU just in a different flavor.)

Input: Gentle Colors AI Corrector 4.6g #Super Deep Peach
Output: {"product_name_clean": "Gentle Colors AI Corrector", "brand_name": "Gentle Colors", "product_size": "4.6", "size_unit": "g", "product_pieces": 1}
(Drop the shade name entirely — "#Super Deep Peach", "#Deep Peach", "#Light Peach", and "#Peach" are all shades of the SAME product and must all collapse to "Gentle Colors AI Corrector".)

Input: Bomi 20.10 Advance Probio+ (14x2g) โพรไบโอติกส์สูตรแอดวานซ์ ปรับอาการแปรปรวน คืนสมดุลลำไส้
Output: {"product_name_clean": "Bomi 20.10 Advance Probio+", "brand_name": "Bomi", "product_size": "2", "size_unit": "g", "product_pieces": 14}
(Keep the numeric line code "20.10" even though the rest of the title is Thai marketing copy — do not drop it just because it's surrounded by Thai text.)

Input: Bomi 20.10 Advance Probio+ (14X2G) Advanced Probiotics Formula. Adjusts Fluctuating Conditions, Restores Intestinal Balance.
Output: {"product_name_clean": "Bomi 20.10 Advance Probio+", "brand_name": "Bomi", "product_size": "2", "size_unit": "g", "product_pieces": 14}
(Stop at the SKU-identifying part. "Advanced Probiotics Formula. Adjusts Fluctuating Conditions, Restores Intestinal Balance." is a benefit-description tagline, not part of the name — even though it's plain English with no Thai mixed in, it must NOT be appended. This must produce the EXACT SAME product_name_clean as the Thai-heavy title above for the same SKU.)

Input: TITLE: [Special Set] Mizumi X Pp Krit Box Sleeve Special Edition Vol.2 Pdrn Black Mask That Elevates Skin to Look Youthful Skin Is Firm and Plump in One Sheet.
DESCRIPTION: มิซึมิ พีดีอาร์เอ็น แพลตินัม แบล็ค มาสก์ MizuMi PDRN Platinum Black Mask แผ่นมาสก์หน้าสูตรเข้มข้น ช่วยฟื้นฟูผิวให้ดูอ่อนเยาว์ กระชับ เต่งตึง บรรจุในกล่องคอลแลบพิเศษร่วมกับ Pp Krit
Output: {"product_name_clean": "MizuMi PDRN Platinum Black Mask", "brand_name": "MizuMi", "product_size": null, "size_unit": null, "product_pieces": 1}
(The TITLE is a collab/special-edition wrapper — "X Pp Krit", "Box Sleeve", "Special Edition", "Vol.2" are packaging/marketing language, not the product line. The DESCRIPTION names the real product as "PDRN Platinum Black Mask" — use that, per ════ WHEN A DESCRIPTION IS PROVIDED ════ above, instead of the title's own wording.)
"""

# ─────────────────────────────────────────────────────────────────────────────
# CODE-LEVEL GUARDRAILS
# Patterns that are mis-classified by the LLM are caught deterministically here.
# ─────────────────────────────────────────────────────────────────────────────

_FREE_GIFT_KW = re.compile(
    r'ของแถมห้ามซื้อ|แถมฟรี|รับฟรี|Free\s*Gift|Not\s*for\s*sale|มูลค่า|รับสินค้าฟรี|Coming Soon',
    re.IGNORECASE
)

# English product-type words that identify a specific SKU (skincare + color cosmetics)
_ENG_SKU_TYPE = re.compile(
    r'\b(?:Serum|Cream|Essence|Lotion|Gel(?:\s*Cream)?|Mask|Toner|Cleanser|Foam|'
    r'Sunscreen|Foundation|Cushion|Lipstick|Blush|Highlighter|Concealer|Corrector|'
    r'Liner|Balm|Primer|Powder|Eyeshadow|Pencil|Brush|Ampoule|Mascara|'
    r'Lip\s*Oil|Lip\s*Tint|Tint(?:\s*Oil)?|Booster|Sun\s*Stick|Sun\s*Pact|'
    r'Skinlution|Sunlution)\b',
    re.IGNORECASE
)

# Thai product-type words (for multi-SKU detection)
# Extended (2026-09) to cover color-cosmetics/makeup words, not just
# skincare — this dataset (Sureeporn) is a makeup brand, and titles like
# "แป้งพัฟตลับขาว & คุชชั่นตลับขาว" (powder puff & cushion) or "แป้งพัฟ...
# + ลิปลอก..." (powder + lip lacquer) are genuine multi-SKU bundles that
# the previous skincare-only word list couldn't detect on its own — those
# specific rows happened to still come out "Other" because the LLM caught
# the bundle itself, but that left the deterministic guardrail unable to
# backstop the LLM the way it does for skincare titles.
_THAI_SKU_TYPE = re.compile(
    r'เซรั่ม|เจลครีม|เจล\s*ครีม|เอสเซนส์|เอสเซ็นส์|โลชั่น|น้ำตบ|ครีม|มอยส์เจอร์|'
    r'แป้งพัฟ|คุชชั่น|ลิปสติก|ลิปแมท|ลิปทิ้นท์|บลัชออน|มาสคาร่า|อายไลเนอร์|เขียนคิ้ว'
)

# Thai product-type words specific enough to prove a title names a real,
# identifiable single product — deliberately narrower than _THAI_SKU_TYPE
# above (which includes generic words like "ครีม"/"น้ำตบ" that also show up
# in genuinely vague marketing-set titles, e.g. the documented
# "เซตคู่หูน้ำตบผิวชุ่มชื้นคืนความบาลานซ์" → Other example). Used only by
# _is_vague_set() below, to fix titles like "...แพลทตินัม แบล็ก มาสก์ ไทรอัล
# เซต" (a specific named Mask Trial Set) that were wrongly forced to "Other"
# just because "เซต" appeared, even though "มาสก์" clearly names the
# product type — the previous check only looked for an English SKU-type
# word, missing Thai-script ones entirely.
_THAI_SKU_TYPE_STRICT = re.compile(
    r'มาสก์|มาส์ก|คลีนซิ่ง|ทรีทเมนต์|ทรีทเมนท์|ออยล์|บาล์ม|โฟม|ซันสกรีน|'
    r'แป้งพัฟ|คุชชั่น|ลิปสติก|ลิปแมท|ลิปทิ้นท์|บลัชออน|มาสคาร่า'
)

# Multi-SKU: two DIFFERENT product types (English or Thai) joined by & or +
# (?<!\d) guards against SPF50+ / PA++++ notation being misread as a bundle join
_ENG_MULTI_SKU = re.compile(
    r'(?:Serum|Cream|Essence|Lotion|Gel|Mask|Sunscreen|Toner|Cleanser|'
    r'Foundation|Cushion|Lipstick|Blush|Highlighter|Concealer|Corrector|'
    r'Mascara|Lip\s*Oil|Lip\s*Tint|Tint|Liner|Balm|Primer|Powder|Eyeshadow)'
    r'[^+&]{0,30}(?<!\d)(?:&|\+)[^+&]{0,30}'
    r'(?:Serum|Cream|Essence|Lotion|Gel|Mask|Sunscreen|Toner|Cleanser|'
    r'Foundation|Cushion|Lipstick|Blush|Highlighter|Concealer|Corrector|'
    r'Mascara|Lip\s*Oil|Lip\s*Tint|Tint|Liner|Balm|Primer|Powder|Eyeshadow)',
    re.IGNORECASE
)
_THAI_MULTI_SKU = re.compile(
    r'(?:เซรั่ม|เจลครีม|เจล\s*ครีม|เอสเซนส์|เอสเซ็นส์|น้ำตบ|ครีม|'
    r'แป้งพัฟ|คุชชั่น|ลิปสติก|ลิปแมท|ลิปลอก|ลิปทิ้นท์|บลัชออน|มาสคาร่า)'
    r'.{0,20}(?:&|\+).{0,20}'
    r'(?:เซรั่ม|เจลครีม|เจล\s*ครีม|เอสเซนส์|เอสเซ็นส์|น้ำตบ|ครีม|'
    r'แป้งพัฟ|คุชชั่น|ลิปสติก|ลิปแมท|ลิปลอก|ลิปทิ้นท์|บลัชออน|มาสคาร่า)'
)

# Explicit "here's everything in the kit" breakdown — e.g. "(ในเซต จะได้
# รองพื้นสุรีย์พร 1 ชิ้น แป้งพัฟสุรีย์พร 1 ชิ้น บรัชออน 1 ชิ้น ... รวมทั้งหมด
# 10 ชิ้น)" listing 8 different product types inside a 10-piece kit. This is
# a much stronger, more general multi-SKU signal than _THAI_MULTI_SKU's
# fixed word list above (which only catches pairs it already knows the Thai
# name for) — confirmed against a real miss where a 10-item kit like this
# slipped past every other guardrail and got named "Sureeporn Sunscreen"
# (pcs=10) purely because "กันแดด" (sunscreen) happened to be one of the
# eight items listed inside it.
_BUNDLE_BREAKDOWN_KW = re.compile(r'รวมทั้งหมด|ในเซต\s*จะได้|จะได้รับ|ในกล่องมี')

# Set keyword (Thai เซต has no word boundary — use raw substring match).
# Matches BOTH the common spellings "เซต" and "เซ็ต" (the latter carries
# the ​ ็ mai taikhu mark, e.g. "ยกเซ็ต" = "the whole set") — the previous
# pattern only matched the former and silently missed titles using the
# ็-marked spelling, which is at least as common in real listings.
_SET_KW = re.compile(r'เซ\u0E47?ต|เชต|\bset\b|\bbox\s*set\b', re.IGNORECASE)


# GLOWolution is always a multi-line set
_GLOWOLUTION = re.compile(r'GLOWolution', re.IGNORECASE)

# Piece-count extractor
_COUNT_RE = re.compile(
    r'\[(\d+)pcs(?:/\w+)?\]'       # [6pcs/Box], [3pcs]
    r'|\[แพ็ค(\d+)\]'              # [แพ็ค5]
    r'|x(\d+)ชิ้น'                  # x7ชิ้น
    r'|\[(\d+)\s*ชิ้น\]'           # [4ชิ้น]
    r'|(\d+)\s*ชิ้น'                # 2 ชิ้น / 5ชิ้น
    r'|(\d+)\s*กล่อง'               # 3 กล่อง
    r'|(\d+)\s*ซอง',                # 5ซอง
    re.IGNORECASE
)

def _extract_count(title: str) -> Optional[int]:
    """Extract piece count from title using regex."""
    bogo_explicit = re.search(r'\[Bogo\]\[(\d+)pcs(?:/\w+)?\]', title, re.IGNORECASE)
    if bogo_explicit:
        return int(bogo_explicit.group(1))
    if re.search(r'\[Bogo\]', title, re.IGNORECASE):
        return 2
    if re.search(r'\[1\s*FREE\s*1\]', title, re.IGNORECASE):
        return 2
    set_n = re.search(r'\[Set\s*(\d+)\s*Pcs\]', title, re.IGNORECASE)
    if set_n:
        return int(set_n.group(1))
    m = _COUNT_RE.search(title)
    if m:
        return int(next(g for g in m.groups() if g is not None))
    return None


def _is_multi_sku(title: str) -> bool:
    """True when title combines two or more DIFFERENT product types (multi-SKU bundle)."""
    return bool(_ENG_MULTI_SKU.search(title)) or bool(_THAI_MULTI_SKU.search(title)) or bool(_BUNDLE_BREAKDOWN_KW.search(title))



# ── Known-brand canonicalization ─────────────────────────────────────────────
# BUG FIX (this run): the LLM was asked to transliterate "สุรีย์พร" into
# Latin script itself, and — with no fixed spelling pinned down for it the
# way MizuMi/SRICHAND/Gentle Colors/Bomi already were — it guessed a
# DIFFERENT romanization almost every call: 'SRIRAYAPORN', 'Suriyaporn',
# 'SRIRAPORN', and (correctly) 'Sureeporn', all for the exact same brand.
# Since every downstream rollup (brand totals, Top-10, segment tables)
# groups by brand_name/product_name_clean, this silently split one real
# brand into four "different" ones. Prompt-only guidance (SYSTEM_PROMPT)
# is necessary but not sufficient — LLM output still drifts row-to-row even
# with instructions — so this is a deterministic, code-level backstop that
# forces every recognized alias back to ONE canonical spelling regardless
# of what the model returned. Add a new brand here (Thai script + any
# Latin misspellings you've observed in the output) rather than relying on
# the prompt alone to keep it consistent.
_BRAND_CANON = {
    # canonical spelling : set of aliases (lowercased) that must map to it
    "Sureeporn": {
        "สุรีย์พร", "sureeporn", "sriraporn", "srirayaporn", "suriyaporn",
        "suriporn", "sureeporn.", "suree porn",
    },
    "SRICHAND": {"ศรีจันทร์", "srichand", "sri chand"},
    "MizuMi":   {"mizumi", "mizu mi"},
    "Gentle Colors": {"gentle colors", "gentlecolors"},
    "Bomi":     {"bomi"},
}
# Reverse lookup: alias (lowercased, stripped) -> canonical spelling
_BRAND_ALIAS_TO_CANON = {
    alias: canon for canon, aliases in _BRAND_CANON.items() for alias in aliases
}

# Bracket-prefix tags that appear throughout this dataset's raw titles
# (live-stream channel / seller-account / cart tags such as "【PIMRYPIE】",
# "【SBD】", "【V】", "【CS】", "【VSA】", "【TONFAII SHOP】", "【FIRST SHOP】",
# "ตะกร้าหลัก"=main cart, "พร้อมส่ง"=ready to ship) — confirmed against a
# real miss where the LLM extracted brand_name="PIMRYPIE" from a title
# whose only brand-like text was the "【PIMRYPIE】" seller tag. These are
# NEVER product brands; if the LLM outputs one as brand_name, drop it
# rather than let a seller tag masquerade as (and get grouped with) a
# real brand downstream.
_NON_BRAND_TAGS = {
    "pimrypie", "sbd", "v", "cs", "vsa", "special", "live",
    "tonfaii shop", "first shop", "ตะกร้าหลัก", "พร้อมส่ง",
}


# Known product-name spelling/wording variants that are the SAME SKU but
# came out differently on different rows — confirmed cases where one raw
# title spelled a word differently (often because it's a back-translation
# from Thai, where "Phase"/"Fase" or "Make-Up"/"Makeup" are indistinguishable
# in Thai script) and the LLM reproduced whichever spelling that particular
# title happened to use, splitting one real SKU into two "different" ones
# downstream — the same class of bug _BRAND_CANON fixes for brand names.
_NAME_CANON = {
    "Sureeporn Lip & Lock": {"sureeporn lip&lock", "sureeporn lip & lock"},
    "Sureeporn Avocado Bi-Phase Milky Make-Up Remover": {
        "sureeporn avocado bi-phase milky make-up remover",
        "sureeporn avocado bi-fase milky makeup remover",
        "sureeporn avocado bi-fase milky make-up remover",
        "sureeporn avocado bi-phase milky makeup remover",
    },
}
_NAME_ALIAS_TO_CANON = {
    alias: canon for canon, aliases in _NAME_CANON.items() for alias in aliases
}


def _canon_known_product_name(result: dict) -> dict:
    """Force known product-name spelling variants (see _NAME_CANON) to one
    canonical string, the same way _canon_known_brand does for brands."""
    name = result.get("product_name_clean")
    if isinstance(name, str) and name != "Other":
        canon = _NAME_ALIAS_TO_CANON.get(name.strip().lower())
        if canon:
            result["product_name_clean"] = canon
    return result


def _canon_known_brand(result: dict, title: str = "") -> dict:
    """
    Code-level backstop: force any recognized brand alias (Thai script or a
    known Latin misspelling/variant) to its single canonical spelling, in
    BOTH brand_name and the leading brand token of product_name_clean.
    Only touches brands in _BRAND_CANON — never invents a brand, never
    disturbs brand names it doesn't recognize.
    """
    brand = result.get("brand_name")
    need_title_fallback = True
    if isinstance(brand, str) and brand.strip():
        need_title_fallback = False
        key = brand.strip().lower()
        canon = _BRAND_ALIAS_TO_CANON.get(key)
        if canon and brand != canon:
            name = result.get("product_name_clean")
            if isinstance(name, str) and name != "Other":
                # Swap the leading brand token in the name too, so name and
                # brand_name never disagree on casing/spelling.
                name_m = re.match(re.escape(brand) + r'(\s+|$)', name, re.IGNORECASE)
                if name_m:
                    result["product_name_clean"] = canon + name[name_m.end() - len(name_m.group(1)):]
            result["brand_name"] = canon
        elif not canon and key in _NON_BRAND_TAGS:
            # The LLM extracted a seller/live-channel bracket tag as if it
            # were the brand (e.g. brand_name="PIMRYPIE") — that's never a
            # real brand, so drop it rather than let a seller tag get
            # grouped with real brands downstream, then fall through to
            # try recovering a real brand from the title below.
            result["brand_name"] = None
            need_title_fallback = True
    # Also catch the case where the LLM missed the brand entirely (or we
    # just cleared a seller-tag false positive above) but the raw title
    # contains a known alias (Thai script most commonly) — fill brand_name
    # in from the title so it isn't left blank/null.
    if need_title_fallback and title:
        title_l = title.lower()
        for canon, aliases in _BRAND_CANON.items():
            if any(a in title_l for a in aliases):
                result["brand_name"] = canon
                break
    return result


# Matches a contiguous run of Latin/ASCII text — used by
# _recover_named_product() below to find an explicit English product name
# sitting inside an otherwise Thai title.
_ENGLISH_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 '&\-\+\.]{2,}[A-Za-z0-9%\+]")


# Thai product-type words -> their real English product name, for
# _recover_named_product()'s Thai-script fallback below. Deliberately kept
# small and evidence-based (only terms actually confirmed against real log
# output) rather than a guessed general cosmetics dictionary — a wrong
# translation here is worse than leaving a row "Other" for manual review,
# so only add an entry once you've actually seen it misfire.
# Longer/more specific keys are listed before the shorter keys they
# contain (dict iteration order = insertion order in Python 3.7+), so
# "คุชชั่นซอง" (cushion refill/sachet) is tried before the bare "คุชชั่น",
# and "มาส์กสมุนไพร" before the bare "มาส์ก".
_THAI_PRODUCT_TYPE_TRANSLATE = {
    "คุชชั่นซอง": "Cushion",       # "cushion sachet/refill" — ซอง (sachet)
                                    # is packaging, not part of the product
                                    # identity; sachet COUNT is already
                                    # captured separately as product_pieces.
    "คุชชั่น":     "Cushion",
    "กันแดด":      "Sunscreen",
    "ลิปแอนด์ล็อค": "Lip & Lock",  # phonetic transliteration of the
                                    # brand's actual lip-product line name
                                    # ("ลิป"=Lip, "แอนด์"=And, "ล็อค"=Lock)
                                    # — not Thai marketing copy to strip.
    "ลิปแมท":      "Lip Matte",
    "กระจก":       "Mirror",       # compact mirror — a real standalone SKU
                                    # in cosmetics live-sale listings, not
                                    # marketing copy.
    "มาส์กสมุนไพร": "Herbal Mask",
    "มาส์ก":        "Mask",
    "มาสก์":        "Mask",
}


def _recover_named_product(result: dict, title: str) -> dict:
    """
    Code-level backstop: the LLM sometimes returns "Other" for a title that
    actually states a specific, complete English product name — e.g.
    "โฟมล้างหน้าสุรีย์พร ลดแรงพิเศษสุดในรอบปี - Sureeporn Avocado Deep Clean
    Make-up Remover Foam【เฉพาะ PIMRYPIE 6.6】" was returned as "Other" even
    though "Sureeporn Avocado Deep Clean Make-up Remover Foam" is right
    there in the title. The Thai discount intensifier phrase right before
    the dash ("ลดแรงพิเศษสุดในรอบปี") resembles the shape of the genuinely
    vague-set examples in SYSTEM_PROMPT (════ WHEN TO OUTPUT "Other" ════,
    rule 3), and the model appears to over-generalize from those examples
    even when — unlike those examples — a full English SKU name IS present.

    Also recovers same-SKU BOGO titles like "ลิปแมท มินิอาย By สุรีย์พร
    ซื้อ 1 แถม 1" ("...Buy 1 Get 1 Free") that the LLM blanked to "Other" —
    "ซื้อ N แถม N" for one product is a quantity promotion, not a bundle of
    different products, so it's a normal single-SKU row (with pieces=2, as
    the LLM already got right on that field even while blanking the name).

    Only fires when:
      - the LLM said "Other"
      - none of the deterministic "Other" guardrails actually apply
        (free-gift / multi-SKU bundle / vague set) — those are legitimate
        reasons to stay "Other" and must not be overridden here
      - the title contains a run of Latin text that both names a real
        product type (Serum/Cream/Foam/...) AND starts with a brand this
        script already recognizes (_BRAND_CANON), OR a known Thai
        product-type word (_THAI_PRODUCT_TYPE_TRANSLATE) alongside SOME
        brand name — either one already known to this script
        (_BRAND_CANON) or one the LLM already correctly extracted into
        result["brand_name"] for an unrelated/unlisted brand

    Never invents wording that isn't already written out in the title —
    it only recovers a name the LLM was given but discarded.
    """
    if result.get("product_name_clean") != "Other":
        return result
    if _FREE_GIFT_KW.search(title) or _is_multi_sku(title) or _is_vague_set(title):
        return result  # a real "Other" guardrail applies — leave it alone

    for m in _ENGLISH_RUN_RE.finditer(title):
        run = m.group(0).strip(" -\u2013\u2014").strip()
        if not run or not _ENG_SKU_TYPE.search(run):
            continue
        run_l = run.lower()
        for canon, aliases in _BRAND_CANON.items():
            for alias in aliases:
                if not alias.isascii():
                    continue
                if run_l.startswith(alias):
                    rest = run[len(alias):].lstrip()
                    result["product_name_clean"] = f"{canon} {rest}".strip() if rest else canon
                    result["brand_name"] = canon
                    return result

    # No Latin-script name to recover — try a known Thai product-type word
    # instead. Prefer a brand this script already has a canonical spelling
    # for (_BRAND_CANON); otherwise fall back to whatever brand_name the
    # LLM already correctly extracted (e.g. "MMN" for an unrelated herbal
    # mask brand outside the 3 target brands) rather than requiring every
    # brand in the dataset to be hardcoded here.
    brand_for_title = None
    for canon, aliases in _BRAND_CANON.items():
        if any(a in title for a in aliases):
            brand_for_title = canon
            break
    if not brand_for_title:
        existing_brand = result.get("brand_name")
        if isinstance(existing_brand, str) and existing_brand.strip():
            brand_for_title = existing_brand.strip()
    if brand_for_title:
        for thai_kw, eng in _THAI_PRODUCT_TYPE_TRANSLATE.items():
            if thai_kw in title:
                result["product_name_clean"] = f"{brand_for_title} {eng}"
                result["brand_name"] = brand_for_title
                return result
    return result


def _is_vague_set(title: str) -> bool:
    """
    True when title describes a vague set — it has a set keyword but NO identifiable
    single-SKU product type in EITHER English or Thai. We cannot produce a
    meaningful clean name in that case.
    """
    if not _SET_KW.search(title):
        return False
    # If an English SKU-type word is present, it might be a legit single-product multipack
    # BUT we still need to check it's not GLOWolution or Box set
    if _GLOWOLUTION.search(title):
        return True
    if re.search(r'\bbox\s*set\b', title, re.IGNORECASE):
        return True
    # Has set keyword but no English OR Thai product type → vague marketing set.
    # (Thai-only titles sometimes name a real product type in Thai script,
    # e.g. "มาสก์" = Mask — that still counts as identifiable. Deliberately
    # uses the narrower _THAI_SKU_TYPE_STRICT, not _THAI_SKU_TYPE, so this
    # doesn't also swallow genuinely vague titles that happen to contain a
    # generic word like "ครีม"/"น้ำตบ" — see that regex's docstring.)
    if not (_ENG_SKU_TYPE.search(title) or _THAI_SKU_TYPE_STRICT.search(title)):
        return True
    return False


def pre_classify(title: str) -> Optional[dict]:
    """
    Deterministic pre-classifier. Returns result dict if pattern is certain,
    or None to let the LLM handle it.
    """
    # 1. Free gift
    if _FREE_GIFT_KW.search(title):
        return {"product_name_clean": "Other", "brand_name": None, "product_size": None, "size_unit": None, "product_pieces": None}

    # 2. Multi-SKU bundle
    if _is_multi_sku(title):
        return {"product_name_clean": "Other", "brand_name": None, "product_size": None, "size_unit": None, "product_pieces": None}

    # 3. Vague set
    if _is_vague_set(title):
        count = _extract_count(title)
        return {"product_name_clean": "Other", "brand_name": None, "product_size": None, "size_unit": None, "product_pieces": count}

    return None


def _split_size_and_unit(raw_size, raw_unit):
    """
    Normalise the LLM's size/unit output into (number-only size, unit).
    Handles the model occasionally still returning a combined value like
    "40ml" in product_size instead of the requested split fields.
    """
    size = raw_size if isinstance(raw_size, str) else raw_size
    unit = raw_unit if isinstance(raw_unit, str) else raw_unit

    if isinstance(size, str):
        size = re.sub(r'\s*กรัม', 'g', size)
        size = re.sub(r'\s*มล\.?', 'ml', size)
        size = re.sub(r'(\d)\s+([a-zA-Zก-๙]+)', r'\1\2', size).strip()
        if size.lower() in ("null", "none", ""):
            size = None

    if isinstance(unit, str):
        unit = unit.strip()
        if unit.lower() in ("null", "none", ""):
            unit = None

    # Model still combined them, e.g. "40ml" — split it apart.
    if isinstance(size, str) and not unit:
        m = re.match(r'^([\d.,]+)\s*([a-zA-Zก-๙]+)$', size)
        if m:
            size, unit = m.group(1), m.group(2)

    # Shade/SKU code artefact, e.g. "120 BEIGE" — not a real size.
    if isinstance(size, str) and re.fullmatch(r'\d+\s+[A-Z]+', size):
        size = None
        unit = None

    return size, unit


# Count/unit words the LLM sometimes leaves inside product_name_clean instead
# of moving them into product_size/size_unit (see SYSTEM_PROMPT v9).
_TRAILING_COUNT_UNIT = re.compile(
    r'\s+(\d+)\s*(Tablets?|Capsules?|Softgels?|Sachets?|Pieces?)\s*$',
    re.IGNORECASE
)

def _canonicalize_name(result: dict) -> dict:
    """
    Code-level backstop for the most common LLM slip: leaving a trailing
    "<N> Tablets/Capsules/..." inside product_name_clean instead of splitting
    it into product_size/size_unit. Only fires when those fields are still
    empty, so it never overwrites a value the LLM already extracted correctly.
    """
    name = result.get("product_name_clean")
    if not isinstance(name, str) or name == "Other":
        return result

    m = _TRAILING_COUNT_UNIT.search(name)
    if m and not result.get("product_size") and not result.get("size_unit"):
        result["product_name_clean"] = name[:m.start()].rstrip()
        result["product_size"] = m.group(1)
        result["size_unit"] = m.group(2)

    return result


_KEEP_TRAILING_WORDS = {"plus", "x", "pro", "max"}

def _strip_shade_and_flavor(result: dict, title: str) -> dict:
    """
    Code-level backstop (QA fix, 2026-07): the LLM is asked to drop shade/
    color and flavor/scent suffixes so all variants of one SKU collapse to
    the same product_name_clean, but it doesn't always comply — and even
    when it does, it can be inconsistent across rows of the same product
    line (e.g. one row drops the shade, another keeps it). This guardrail
    re-derives the shade token straight from the raw title (the part after
    "#", with any leading shade-code number stripped) and removes it from
    product_name_clean if the LLM left it in, and also trims any leftover
    "Flavor"/"Flavour" suffix while preserving version words (Plus/X/Pro/Max)
    that sit in front of it. Only ever removes text; never invents anything.
    """
    name = result.get("product_name_clean")
    if not isinstance(name, str) or not name.strip() or name == "Other":
        return result

    # --- shade/color: derive the shade phrase from "#<code> <ShadeName>" ---
    m = re.search(r'#\s*(?:\d+(?:\.\d+)?\s*)?([A-Za-z][A-Za-z\s]*)\s*$', title)
    if m:
        shade = re.sub(r'\s+', ' ', m.group(1)).strip()
        if shade:
            # remove a leaked literal "#<code> <shade>" or "#<shade>" fragment
            name = re.sub(r'#\s*\d*\.?\d*\s*' + re.escape(shade), '', name, flags=re.IGNORECASE).strip()
            # remove the shade name itself if it's a trailing suffix
            name = re.sub(r'\s*' + re.escape(shade) + r'\s*$', '', name, flags=re.IGNORECASE).strip()

    # --- flavor/scent: strip trailing "<word(s)> Flavor/Flavour" ---
    tokens = name.split()
    if tokens and tokens[-1].lower() in ("flavor", "flavour"):
        tokens.pop()
        while tokens and tokens[-1].lower() not in _KEEP_TRAILING_WORDS \
                and not re.match(r'^\d', tokens[-1]) \
                and not re.match(r'^(spf|pa\+*)$', tokens[-1], re.IGNORECASE):
            tokens.pop()
        name = " ".join(tokens)

    if name.strip():
        result["product_name_clean"] = name.strip()
    return result


def _ensure_line_code(result: dict, title: str) -> dict:
    """
    Code-level backstop: numeric line/model codes like "20.10" or "16.8"
    sit right after the brand in the raw title and are part of the
    product's identity (see SYSTEM_PROMPT rule above). The LLM sometimes
    drops them when the rest of the title is in Thai, which splits one SKU
    into two different product_name_clean values depending on which
    platform's (Thai vs English) title happened to be cleaned. If the raw
    title has "<brand> <code>" but the code didn't make it into
    product_name_clean, insert it right after the brand. Only fires when
    the code is genuinely missing, so it never disturbs a name the LLM
    already got right.
    """
    name = result.get("product_name_clean")
    brand = result.get("brand_name")
    if not isinstance(name, str) or name == "Other" or not brand:
        return result

    m = re.search(re.escape(brand) + r'\s+(\d{1,3}\.\d{1,2})\b', title, re.IGNORECASE)
    if not m:
        return result
    code = m.group(1)
    if code in name:
        return result

    name_m = re.match(re.escape(brand) + r'(\s+)', name, re.IGNORECASE)
    if name_m:
        insert_at = name_m.end()
        result["product_name_clean"] = f"{name[:insert_at]}{code} {name[insert_at:]}"
    return result


# Matches an SPF value with an optional adjacent PA rating, e.g.
# "SPF50+ PA++++", "SPF50+/PA++++", "SPF 50 PA++". Used by
# _ensure_spf_pa_suffix() below to recover a dropped SPF/PA rating from the
# raw title.
_SPF_PA_EXTRACT_RE = re.compile(
    r'spf\s*(\d{1,3}\+*)(?:\s*[/,]?\s*pa(\+{1,4}))?',
    re.IGNORECASE
)


def _ensure_spf_pa_suffix(result: dict, title: str) -> dict:
    """
    Code-level backstop: the SYSTEM_PROMPT already instructs the LLM to
    keep SPF numbers and PA ratings in product_name_clean (they identify a
    distinct SKU), but in practice the model applies this inconsistently
    row-to-row — confirmed against omnichannel_master.xlsx, where the
    identical "MizuMi UV Water Serum SPF50+ PA++++ 40g ..." listing style
    (varying only in bundle-count/marketing wrapper text such as "[1
    หลอด]" vs "[แพ็คคู่]") was cleaned to "MizuMi UV Water Serum" on some
    rows and "MizuMi UV Water Serum SPF50+ PA++++" on others. Since every
    downstream aggregation (Top-10 tables, price-segment counts, category
    rollups) groups by product_name_clean, this silently fragmented one
    real SKU into two "different" products.

    If the raw title states an explicit SPF value but product_name_clean
    doesn't mention SPF at all, append the SPF/PA rating (normalised to
    "SPF50+ PA++++" style) to the end of the name. Only fires when SPF is
    genuinely missing from the name the LLM already produced, so it never
    disturbs a name the LLM got right, and it never fires on "Other" rows.
    """
    name = result.get("product_name_clean")
    if not isinstance(name, str) or name == "Other" or not name.strip():
        return result
    if re.search(r'spf\s*\d', name, re.IGNORECASE):
        return result  # already carries an SPF value — leave alone

    m = _SPF_PA_EXTRACT_RE.search(title)
    if not m:
        return result

    spf_val, pa_val = m.group(1), m.group(2)
    suffix = f"SPF{spf_val}"
    if pa_val:
        suffix += f" PA{pa_val}"

    result["product_name_clean"] = f"{name.rstrip()} {suffix}"
    return result


def post_process(result: dict, title: str) -> dict:
    """
    Sanitise LLM output:
      • Re-apply guardrails the LLM might have missed
      • Normalise brand_name
      • Normalise product_size / size_unit (kept as separate fields)
      • Strip Thai text that leaked into product_name_clean
      • Ensure pieces default to 1 for non-Other rows
    """
    name = result.get("product_name_clean", "")

    # Re-apply guardrails on LLM result
    if name != "Other":
        if _FREE_GIFT_KW.search(title) or _is_multi_sku(title) or _is_vague_set(title):
            name = "Other"
    result["product_name_clean"] = name

    # Recover a specific English product name the LLM was given in the
    # title but wrongly discarded as "Other" (see _recover_named_product
    # docstring) — only touches rows where no real "Other" guardrail fired.
    result = _recover_named_product(result, title)

    # Normalise brand_name
    brand = result.get("brand_name")
    if isinstance(brand, str):
        brand = brand.strip()
        if brand.lower() in ("null", "none", ""):
            brand = None
    result["brand_name"] = brand

    # Force any recognized brand (incl. inconsistent LLM transliterations
    # like 'SRIRAYAPORN'/'Suriyaporn'/'SRIRAPORN' for สุรีย์พร) to one
    # canonical spelling — see _BRAND_CANON above.
    result = _canon_known_brand(result, title)

    # Normalise product_size / size_unit as two separate fields
    size, unit = _split_size_and_unit(result.get("product_size"), result.get("size_unit"))
    result["product_size"] = size
    result["size_unit"] = unit

    # Strip residual Thai from product_name_clean (non-Other)
    if name and name != "Other" and re.search(r'[\u0E00-\u0E7F]', name):
        cleaned = re.sub(r'[\u0E00-\u0E7F]+', ' ', name)
        cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip().rstrip(',').strip()
        result["product_name_clean"] = cleaned

    # Move any trailing "<N> Tablets/Capsules/..." out of the name (v9 guardrail)
    result = _canonicalize_name(result)

    # Make sure a brand-adjacent numeric line/model code (e.g. "20.10")
    # survived, even if the LLM dropped it on a Thai-heavy title.
    result = _ensure_line_code(result, title)

    # Make sure an SPF/PA rating stated in the raw title survived, even if
    # the LLM inconsistently dropped it (e.g. "MizuMi UV Water Serum" vs
    # "MizuMi UV Water Serum SPF50+ PA++++" for the identical SKU).
    result = _ensure_spf_pa_suffix(result, title)

    # Normalise British "Flavour" -> "Flavor" so the same flavor variant
    # doesn't get treated as two different products just because one
    # platform's listing happened to use the British spelling.
    name2 = result.get("product_name_clean")
    if isinstance(name2, str) and name2 != "Other":
        result["product_name_clean"] = re.sub(r'\bFlavour\b', 'Flavor', name2, flags=re.IGNORECASE)

    # Drop shade/color and flavor/scent suffixes so all variants of one SKU
    # collapse to the same product_name_clean (QA fix, 2026-07).
    result = _strip_shade_and_flavor(result, title)

    # Force known same-SKU spelling variants (e.g. "LIP&LOCK" vs "Lip & Lock",
    # "Bi-Phase" vs "Bi-Fase") to one canonical string — see _NAME_CANON.
    result = _canon_known_product_name(result)

    # Default pieces to 1 for valid (non-Other) rows
    pcs = result.get("product_pieces")
    if result["product_name_clean"] != "Other":
        if pcs is None or str(pcs).lower() in ("null", "none", "nan", ""):
            result["product_pieces"] = 1

    return result


# ── Adaptive rate limiter ─────────────────────────────────────────────────────
class RateLimiter:
    def __init__(self):
        self.current_delay   = BASE_DELAY
        self.consecutive_429 = 0

    def wait(self):
        time.sleep(self.current_delay)

    def on_success(self):
        self.consecutive_429 = 0
        self.current_delay = max(BASE_DELAY, self.current_delay * 0.85)

    def on_429(self, retry_after_header: Optional[str] = None) -> None:
        self.consecutive_429 += 1
        self.current_delay = min(self.current_delay * 2, MAX_DELAY)
        wait = self.current_delay + random.uniform(0.5, 1.5)
        if retry_after_header:
            try:
                wait = max(wait, float(retry_after_header) + random.uniform(0.5, 1.5))
            except ValueError:
                pass
        if self.consecutive_429 >= CONSECUTIVE_429_CAP:
            print(f"\n  [!] {self.consecutive_429} consecutive 429s — cooling down {BATCH_COOLDOWN:.0f}s …", flush=True)
            time.sleep(BATCH_COOLDOWN)
            self.consecutive_429 = 0
        else:
            print(f"  [429] Rate limited — waiting {wait:.1f}s …", flush=True)
            time.sleep(wait)

_limiter = RateLimiter()


# ── Single AI call ────────────────────────────────────────────────────────────
def call_llm(product_name: str, description: str = "") -> dict:
    title = product_name.strip()
    description = (description or "").strip()

    if description:
        print(f"    [LLM] Calling API for: {title!r} (+description, {len(description)} chars)", flush=True)
        user_content = f"TITLE: {title}\n\nDESCRIPTION: {description}"
    else:
        print(f"    [LLM] Calling API for: {title!r}", flush=True)
        user_content = title

    payload = {
        "model": NAME_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        # FIX: this call only ever needs to return one small JSON object
        # (product_name_clean/brand_name/product_size/size_unit/
        # product_pieces — a few short fields), but it was requesting
        # max_tokens=10000. Typhoon's API caps total tokens PER REQUEST
        # (prompt + completion combined) — see
        # https://docs.opentyphoon.ai ("Requests can use up to 8192 tokens
        # shared between prompt and completion" for some tiers/models) —
        # and SYSTEM_PROMPT alone (the v9 prompt above, with its long list
        # of rules/examples) is already several thousand tokens on its own.
        # Asking for 10000 more on top of that reliably pushed the request
        # over the model's per-request budget, which the API rejects with
        # HTTP 400 — this is what was causing every non-cached row to fail
        # with "400 Client Error: Bad Request" in the log. 600 tokens is
        # far more than this output ever needs, while leaving plenty of
        # headroom under the shared budget for the system+user prompt.
        "max_tokens": 600,
        "temperature": 0,
    }
    empty = {"product_name_clean": "", "brand_name": None, "product_size": None, "size_unit": None, "product_pieces": None}

    # Build the ordered list of models to try: NAME_MODEL first, then each
    # NAME_MODEL_FALLBACKS entry in order (deduplicated, order preserved).
    _models_to_try = []
    for _m in [NAME_MODEL] + NAME_MODEL_FALLBACKS:
        if _m and _m not in _models_to_try:
            _models_to_try.append(_m)

    for attempt in range(PER_ROW_RETRIES):
        current_model = _models_to_try[min(attempt, len(_models_to_try) - 1)]
        if current_model != payload["model"]:
            print(
                f"  [LLM] Switching model {payload['model']!r} -> "
                f"{current_model!r} after {attempt} failed attempt(s).", flush=True,
            )
        payload["model"] = current_model
        try:
            _url, _headers = _endpoint_for_model(payload["model"])
            resp = requests.post(_url, headers=_headers, json=_prepare_request_payload(payload), timeout=30)
            if resp.status_code == 429:
                _limiter.on_429(resp.headers.get("Retry-After"))
                continue
            _raise_for_status_verbose(resp)
            content = _safe_message_content(resp.json()["choices"][0])
            
            # Robustly extract only the JSON payload (everything between { and })
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                content = match.group(0)
            else:
                # If no curly braces are found at all, skip to the error handler
                raise json.JSONDecodeError("No JSON object found in response", content, 0)

            data = json.loads(content)
            _limiter.on_success()
            return data

        except json.JSONDecodeError:
            if attempt == PER_ROW_RETRIES - 1:
                print(f"  [ERROR] Invalid JSON: {content!r}", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if attempt < PER_ROW_RETRIES - 1:
                time.sleep(BASE_DELAY)
            else:
                print(f"  [ERROR] {e} — skipping: {product_name!r}", flush=True)
                return empty

    return empty


def _extract_json_array(text: str) -> list:
    """Best-effort JSON extraction for Typhoon (OpenAI-compatible) responses."""
    text = text.strip()
    if not text:
        return []

    # Remove common wrapper text and markdown fences around the JSON output.
    text = re.sub(r'^\s*(Answer:|Response:|Result:|Output:)\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text, flags=re.IGNORECASE)
    text = re.sub(r'`([^`]+)`', r'\1', text)

    def try_load(candidate: str) -> list | None:
        try:
            data = json.loads(candidate)
            return data if isinstance(data, list) else None
        except json.JSONDecodeError:
            # FIX: a very common LLM output flaw is a trailing comma before
            # a closing ] or } (e.g. `[{"a": 1},]` or `{"a": 1,}`), which
            # is invalid JSON but trivially recoverable. Strip trailing
            # commas before giving up on this candidate.
            try:
                repaired = re.sub(r',\s*([\]}])', r'\1', candidate)
                data = json.loads(repaired)
                return data if isinstance(data, list) else None
            except json.JSONDecodeError:
                return None

    parsed = try_load(text)
    if parsed is not None:
        return parsed

    # Look for the first balanced JSON array in the text.
    start_positions = [m.start() for m in re.finditer(r'\[', text)]
    for start in start_positions:
        depth = 0
        for idx in range(start, len(text)):
            if text[idx] == '[':
                depth += 1
            elif text[idx] == ']':
                depth -= 1
                if depth == 0:
                    candidate = text[start:idx + 1]
                    parsed = try_load(candidate)
                    if parsed is not None:
                        return parsed
                    break

    # Last resort: look for a simple bracketed object list in the text.
    match = re.search(r'\[\s*\{[\s\S]*\}\s*\]', text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            pass

    return []



# Tally of every (l1, l2, l3, l4) guess validate_category() had to blank out,
# keyed by which level failed. Previously this happened completely
# silently — a blank leaf_category (or blank everything) looked identical
# whether the LLM had no opinion or guessed a label that just wasn't an
# exact match to product_category.xlsx. Logged/printed at the end of
# process_file() / combine_extracted_files() so a wrong or missing branch
# in the taxonomy sheet is visible instead of invisible.
CATEGORY_REJECTIONS: List[dict] = []


def _words(s: str) -> set:
    """Lowercase alphanumeric word set, used for conservative fuzzy matching."""
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _delimiter_match(value: str, candidate_list: list) -> Optional[str]:
    """
    Some taxonomy labels are compound, joined with '/', '&', or 'and', e.g.
    'Blusher/Bronzer/Highlighter', 'Foundation/Concealer', or 'Cleansing
    Balm & Cream'. The LLM frequently names just the one product it
    actually sees (e.g. 'Blusher') rather than the full compound label.
    Accept it if it matches one of the delimiter-separated parts of a
    candidate value. Safe to use for group_category (L3) names too, since
    it only ever matches a *complete* segment of the candidate, never a
    partial-word subset.
    """
    if not value:
        return None
    target = value.strip().lower()
    for candidate in candidate_list:
        parts = re.split(r"\s*(?:/|&|\band\b)\s*", candidate, flags=re.IGNORECASE)
        parts = [p.strip().lower() for p in parts if p.strip()]
        if target in parts:
            return candidate
    return None


def _leaf_slash_match(value: str, candidate_list: list) -> Optional[str]:
    """
    Fuller fuzzy match for leaf_category (L4) names only — NOT safe to use
    for group_category (L3) lookups, since a short, common l3-style word
    (e.g. 'Skincare') can spuriously word-subset-match an unrelated
    candidate that happens to contain it (e.g. 'Skincare Set'). Leaf names
    are specific enough that this risk is low.

    1. Delimiter-compound match: see _delimiter_match() above.
    2. Word-subset match: value's words are a subset (in either direction)
       of a *single* candidate's words (e.g. 'Oil' → 'Cleansing Oil').
       Only applied when it uniquely identifies one candidate, to avoid
       guessing between ambiguous options.
    """
    match = _delimiter_match(value, candidate_list)
    if match is not None:
        return match
    target_words = _words(value)
    if target_words:
        matches = []
        for candidate in candidate_list:
            cand_words = _words(candidate)
            if target_words <= cand_words or cand_words <= target_words:
                matches.append(candidate)
        if len(matches) == 1:
            return matches[0]
    return None


def _resolve_l3(l2_map: dict, l3_guess: str, l4_guess: str) -> tuple:
    """
    Resolve the (group_category, leaf_category) pair for a given l2 branch,
    handling two common LLM off-by-one patterns before giving up:

    1. Direct/fuzzy match: l3_guess matches an l3 key (exactly, or via
       _leaf_slash_match) — proceed to resolve l4_guess under it as usual.
    2. Duplicate-shift: l3_guess didn't match anything real, but l4_guess
       IS a valid l3 name in this l2 branch (the LLM effectively wrote the
       group_category twice — once correctly in the l4 slot — e.g.
       "Skincare > Skincare > Face Moisture" where "Face Moisture" is a
       real l3). Use l4_guess as the group_category; the leaf is unknown
       so it's left blank rather than guessed.
    3. Sibling-leaf search: l3_guess didn't match anything real, but
       l4_guess exactly matches a leaf name under exactly one other l3
       branch in this l2 (e.g. "Face Care > Serum" where "Face Care" isn't
       a real l3, but "Serum" is a leaf uniquely under "Face Moisture").
       Use that l3/leaf pair — this recovers the full quadruple with no
       data loss. Only applied when the match is unambiguous.

    Returns (l3_match, l4_match) — either may be "" if unresolved, or
    (None, None) if the group_category itself could not be resolved at all.
    """
    l3_match = next((k for k in l2_map if k.lower() == l3_guess.lower()), None)
    if l3_match is None:
        l3_match = _delimiter_match(l3_guess, list(l2_map))

    if l3_match is not None:
        l4_list = l2_map[l3_match]
        l4_match = next((v for v in l4_list if v.lower() == l4_guess.lower()), None)
        if l4_match is None:
            l4_match = _leaf_slash_match(l4_guess, l4_list)
        return l3_match, (l4_match or "")

    if not l3_guess and not l4_guess:
        return None, None

    # ── Pattern 2: duplicate-shift ────────────────────────────────────────
    if l4_guess:
        shifted_l3 = next((k for k in l2_map if k.lower() == l4_guess.lower()), None)
        if shifted_l3 is not None:
            return shifted_l3, ""

        # ── Pattern 3: sibling-leaf search (exact match only, unambiguous) ──
        target = l4_guess.strip().lower()
        owners = [k for k, leaves in l2_map.items() if any(v.lower() == target for v in leaves)]
        if len(owners) == 1:
            owner = owners[0]
            leaf = next(v for v in l2_map[owner] if v.lower() == target)
            return owner, leaf

    return None, None


def validate_category(l1: str, l2: str, l3: str, l4: str, log: bool = True, _shifted: bool = False) -> tuple:
    """
    Validate an (l1, l2, l3, l4) quadruple — main_category, sub_category,
    group_category, leaf_category — against CATEGORY_TREE.
    Matching is case-insensitive (LLMs occasionally drift on casing), but the
    returned values always use the canonical casing from the taxonomy.
    If a level doesn't match anything in the approved list, it and everything
    beneath it is blanked out rather than keeping a hallucinated label —
    but (when log=True) the rejected guess is recorded in
    CATEGORY_REJECTIONS so it can be reviewed instead of silently vanishing.

    Fallbacks run before anything is actually rejected, because these
    turned out to be the majority of "rejections" in practice — genuinely
    correct categories that just didn't survive an exact-string check:

    1. Level-shift fallback (main_category stage): the LLM sometimes places
       a real L2 label (e.g. "Skincare") into the main_category slot instead
       of sub_category — shifting the whole (l1, l2, l3, l4) quadruple up by
       one level (so the real L1, e.g. "Personal Care", never even gets
       said). Before rejecting, check whether the guessed l1 is actually a
       valid L2 name somewhere in the tree; if so, re-validate the
       quadruple shifted down one level instead of discarding a valid
       category.
    2. Spurious-l2 fallback (sub_category stage): the LLM sometimes inserts
       an extra, roughly-duplicated l1 label into the l2 slot (e.g.
       "Personal Care" under l1 "Personal Care / Cosmetics"), which pushes
       the real l2/l3 guesses one slot too deep ("...> Personal Care >
       Skincare > Face Cleansing", where "Skincare"/"Face Cleansing" are
       the real l2/l3). Before rejecting, check whether the guessed l3 is
       actually a valid l2 name under l1; if so, shift down and resolve
       the rest via _resolve_l3().
    3. Off-by-one / sibling-leaf fallback (group_category stage): see
       _resolve_l3() above — covers both the duplicate-shift pattern
       ("Skincare > Skincare > Face Moisture") and cases where the l3
       guess is simply wrong but the l4 guess uniquely identifies the
       correct branch ("Face Care > Serum" → "Face Moisture" > "Serum").
    4. Compound/fuzzy fallback (group_category / leaf_category stages): see
       _leaf_slash_match() above.
    """
    if not CATEGORY_TREE:
        # No taxonomy loaded — accept whatever was provided (nothing to check against).
        return l1.strip(), l2.strip(), l3.strip(), l4.strip()

    orig_l1, orig_l2, orig_l3, orig_l4 = l1.strip(), l2.strip(), l3.strip(), l4.strip()
    l1, l2, l3, l4 = orig_l1, orig_l2, orig_l3, orig_l4

    def _reject(level: str):
        if log and (orig_l1 or orig_l2 or orig_l3 or orig_l4):
            CATEGORY_REJECTIONS.append({
                "level": level, "Industry": orig_l1,
                "Category": orig_l2, "Sub_category": orig_l3,
                "Segment": orig_l4,
            })

    l1_match = next((k for k in CATEGORY_TREE if k.lower() == l1.lower()), None)
    if l1_match is None:
        # ── Level-shift fallback ──────────────────────────────────────────
        if not _shifted:
            candidates = L2_NAME_TO_L1S.get(l1.lower(), [])
            if candidates:
                # Prefer whichever candidate L1 makes the rest of the
                # quadruple (old l2 guess, now treated as the group-category
                # guess) valid too; fall back to the first candidate if none do.
                best = None
                for cand_l1 in candidates:
                    cand_l2_key = next(k for k in CATEGORY_TREE[cand_l1] if k.lower() == l1.lower())
                    l3_map = CATEGORY_TREE[cand_l1][cand_l2_key]
                    if not l2 or any(k.lower() == l2.lower() for k in l3_map) or _leaf_slash_match(l2, list(l3_map)):
                        best = cand_l1
                        break
                shifted_l1 = best or candidates[0]
                return validate_category(shifted_l1, l1, l2, l3, log=log, _shifted=True)
        _reject("main_category")
        return "", "", "", ""

    l2_map = CATEGORY_TREE[l1_match]
    l2_match = next((k for k in l2_map if k.lower() == l2.lower()), None)
    if l2_match is None:
        # ── Spurious-l2 fallback ───────────────────────────────────────────
        # l2 didn't match, but maybe it's a spurious duplicate of l1 and the
        # real l2/l3 guesses were pushed down into the l3/l4 slots.
        if l2:
            shifted_l2 = next((k for k in l2_map if k.lower() == l3.lower()), None)
            if shifted_l2 is not None:
                shifted_l3_map = l2_map[shifted_l2]
                shifted_l3, shifted_l4 = _resolve_l3(shifted_l3_map, l4, "")
                if shifted_l3 is not None:
                    return l1_match, shifted_l2, shifted_l3, shifted_l4
                return l1_match, shifted_l2, "", ""
            _reject("sub_category")
        return l1_match, "", "", ""

    l3_map = l2_map[l2_match]
    l3_match, l4_match = _resolve_l3(l3_map, l3, l4)
    if l3_match is None:
        if l3:  # blank l3 (nothing offered) isn't a rejection worth logging
            _reject("group_category")
        return l1_match, l2_match, "", ""
    if not l4_match:
        # l3 resolved but leaf didn't (or wasn't offered) — try the
        # catch-all fallback below before giving up on the leaf.
        l4_list = l3_map[l3_match]
        if l4:
            l4_match = next((v for v in l4_list if v.lower().startswith("other")), None)
        if not l4_match:
            if l4:
                _reject("leaf_category")
            return l1_match, l2_match, l3_match, ""

    return l1_match, l2_match, l3_match, l4_match


def print_category_rejection_summary() -> None:
    """Print a short summary of every category guess validate_category() had
    to blank out this run — call at the end of a batch/file so mismatches
    (an LLM guess that's a real category but just missing/misnamed in
    product_category.xlsx, vs. genuine LLM drift) are visible rather than
    invisible blank cells in the output."""
    if not CATEGORY_REJECTIONS:
        return
    print(
        f"\n  ⚠ {len(CATEGORY_REJECTIONS)} category guess(es) didn't match "
        f"product_category.xlsx and were blanked out — worth checking "
        f"whether the taxonomy sheet is missing these branches:",
        flush=True,
    )
    seen = {}
    for r in CATEGORY_REJECTIONS:
        key = (r["level"], r["Industry"], r["Category"], r["Sub_category"], r["Segment"])
        seen[key] = seen.get(key, 0) + 1
    for (level, l1, l2, l3, l4), count in sorted(seen.items(), key=lambda kv: -kv[1])[:20]:
        label = " > ".join(p for p in (l1, l2, l3, l4) if p)
        print(f"      [{level}] '{label}'  (x{count})", flush=True)


def _llm_repair_category(product_name: str, guess: tuple) -> Optional[tuple]:
    """
    Second-pass repair for a category guess validate_category() couldn't
    match exactly against product_category.xlsx. Rather than immediately
    leaving Sub_category/Segment blank, ask the model to pick the single
    closest EXISTING path from the full taxonomy — the model is explicitly
    told to copy an existing branch verbatim, not invent a new one (adding
    new branches is a taxonomy decision for a human to make, the same way
    the Face Sunscreen texture leaves and Hair Clip/Claw leaves were added
    to this sheet — not something to freelance per-row).

    Returns a fully-resolved, taxonomy-validated (l1, l2, l3, l4) tuple if
    the model found a genuine match, or None if it correctly reported that
    nothing in the taxonomy fits (or the call/parse failed) — in which case
    the caller should leave the row blank and let
    print_category_rejection_summary() surface it as a real gap to review.
    """
    if not CATEGORY_TREE:
        return None
    l1, l2, l3, l4 = guess
    orig_label = " > ".join(p for p in (l1, l2, l3, l4) if p)
    if not orig_label:
        return None

    prompt = (
        "A product was tentatively classified with the category path below, "
        "but it does not exactly match any entry in our closed product "
        "taxonomy.\n\n"
        f'PRODUCT NAME: "{product_name}"\n'
        f'PROPOSED (INVALID) PATH: "{orig_label}"\n\n'
        "TAXONOMY — the ONLY valid paths. Copy Industry/Category/"
        "Sub_category/Segment text EXACTLY as shown; do not invent new "
        "categories or branches that aren't listed:\n"
        f"{format_taxonomy_for_prompt(CATEGORY_TREE)}\n\n"
        "Pick the SINGLE closest existing path in the taxonomy above for "
        "this product. If genuinely nothing in the taxonomy fits, return "
        "null for all four fields rather than forcing a bad match.\n\n"
        "Respond with ONLY this JSON object, nothing else:\n"
        '{"Industry": "...", "Category": "...", "Sub_category": "...", "Segment": "..."}'
    )
    payload = {
        "model": INSIGHT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 300,
    }

    for attempt in range(2):
        try:
            _url, _headers = _endpoint_for_model(payload["model"])
            resp = requests.post(_url, headers=_headers, json=_prepare_request_payload(payload), timeout=30)
            if resp.status_code == 429:
                _limiter.on_429(resp.headers.get("Retry-After"))
                continue
            _raise_for_status_verbose(resp)
            content = _safe_message_content(resp.json()["choices"][0])
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if not match:
                continue
            data = json.loads(match.group(0))
            r1 = str(data.get("Industry") or "").strip()
            r2 = str(data.get("Category") or "").strip()
            r3 = str(data.get("Sub_category") or "").strip()
            r4 = str(data.get("Segment") or "").strip()
            if not any([r1, r2, r3, r4]):
                return None  # model correctly reported no match exists
            v1, v2, v3, v4 = validate_category(r1, r2, r3, r4, log=False)
            _limiter.on_success()
            return (v1, v2, v3, v4) if v4 else None
        except KeyboardInterrupt:
            raise
        except (json.JSONDecodeError, requests.RequestException, KeyError, IndexError):
            time.sleep(1)
    return None


# product_category.xlsx now has a real "Food Supplement" branch (Vitamins &
# Minerals / Sports & Protein Nutrition / Beauty Supplements / Digestive
# Health / General Health Supplements), so the LLM should classify most
# ingestible-supplement rows correctly on its own via validate_category().
#
# This override remains only as a deterministic backstop for rows where
# validate_category() still didn't land on the Food Supplement branch —
# e.g. the LLM hallucinated an unrelated Product_Type (a known failure
# mode: "Bomi B&B Shot Bio S", a metabolism-boosting drink shot, was once
# classified as "Colour Cosmetics > Eye Make-Up > Mascara" / Product_Type
# "Eye Makeup" — no keyword regex can catch a wrong Product_Type, so a
# brand-level override is the reliable backstop for known 100%-supplement
# brands in this dataset).
_SUPPLEMENT_BRANDS = {"bomi"}

_SUPPLEMENT_TYPE_RE = re.compile(
    r'supplement|probiotic|vitamin|protein|fiber|fibre|fish\s*oil|collagen|'
    r'enzyme|multivitamin|mineral|hair\s*growth',
    re.IGNORECASE
)

# Signal-only regex (not a forced override, unlike _SUPPLEMENT_TYPE_RE) — used
# to re-flag rows from earlier runs that were saved with an SPF/sunscreen
# product filed under Face Moisture / Body Care instead of Face Sunscreen /
# Body Sunscreen (see the "sun protection takes precedence" rule added to
# the classification prompt). Destination depends on face-vs-body context
# the regex can't determine, so this only triggers reprocessing — it lets
# the LLM re-decide with the corrected prompt rather than force-picking a
# branch here.
_SUNSCREEN_SIGNAL_RE = re.compile(
    r'spf\s*\d|pa\+{1,4}|sunscreen|sun\s*protection|กันแดด',
    re.IGNORECASE
)


def apply_supplement_category_override(product_type: str, l1: str, l2: str, l3: str, l4: str, name_clean: str = "", brand_name: str = "") -> tuple:
    """
    Backstop only: if validate_category() already placed the row somewhere
    under the "Food Supplement" main_category (the normal, preferred path
    now that a real branch exists in product_category.xlsx), leave its
    more specific sub/group/leaf classification untouched.

    Otherwise, if Product_Type, product_name_clean, or a known supplement
    brand identifies the row as a food supplement, fall back to the
    taxonomy's generic catch-all branch (General Health Supplements >
    Other Food Supplement > Other Food Supplement Products) rather than
    leaving it mis-filed under an unrelated skincare/personal-care category.
    """
    if l1 == "Food Supplement":
        return l1, l2, l3, l4

    if (
        _SUPPLEMENT_TYPE_RE.search(product_type or "")
        or _SUPPLEMENT_TYPE_RE.search(name_clean or "")
        or (brand_name or "").strip().lower() in _SUPPLEMENT_BRANDS
    ):
        return (
            "Food Supplement",
            "General Health Supplements",
            "Other Food Supplement",
            "Other Food Supplement Products",
        )
    return l1, l2, l3, l4




# ── FDA / registration-number helpers ──────────────────────────────────────
# Columns across the platforms that may explicitly carry an FDA / health-
# product notification or registration number.
FDA_RAW_COLUMN_ALIASES = [
    "fda_noti",
    "raw_fda_noti",
    "fda registration no.",
    "registration_number",
    "qualification_info",
    # FIX: Lazada's spec blob sometimes carries the notification/license
    # code under a "Product_License" key (e.g. {"Product_License":
    # "11-1-08548-5-0047", ...}) inside the general spec column rather
    # than under any of the columns above. _extract_fda_from_raw() already
    # knows how to pull a code out of a "license"-ish JSON key — it just
    # was never pointed at this column, so the number was silently
    # skipped even though the parser could read it. "all_specs" is the
    # raw Lazada scraper column name; "other_specs" is what it's renamed
    # to after clean_name's own alias-resolution / the combined master.
    # Verify a few of these against the live FDA registry (Search FDA Info
    # step) before trusting the resulting FDA_Status/FDA_License_No blindly
    # — Product_License's exact meaning (cosmetic notification vs. some
    # other license type) hasn't been independently confirmed.
    "all_specs",
    "other_specs",
]

# FIX: rows that already have a confirmed FDA_License_No (i.e. FDA_Noti
# was already looked up successfully against the real Thai FDA registry in
# a previous run) must never be treated as "missing" just because FDA_Noti
# itself got blanked out on a later re-run. Observed in real data: 220/607
# rows in the combined master have a filled FDA_License_No/FDA_Status but
# a blank FDA_Noti — the number that produced the lookup is gone, but the
# verified result survived. FDA_License_No IS the notification number
# (see FDA_ENGLISH_LABELS["FDA_License_No"] == ["Notification Number"]),
# so backfilling FDA_Noti from it is not a guess, it's restoring data that
# was already confirmed against the authoritative source.
def _backfill_fda_noti_from_license(row_out: dict) -> None:
    fda_val = str(row_out.get("FDA_Noti") or "").strip()
    if fda_val and fda_val.lower() not in ("", "nan", "none"):
        return
    license_val = str(row_out.get("FDA_License_No") or "").strip()
    if license_val and license_val.lower() not in ("", "nan", "none"):
        row_out["FDA_Noti"] = license_val

# Keywords that flag an inline FDA/registration-number mention inside free
# text (e.g. Watsons' "product_content" often contains
# "เลขที่ใบจดแจ้ง <number>"). NOTE: "อย" (no dot) is deliberately NOT included
# here — Thai has no spaces between words, so a bare "อย" substring matches
# inside countless unrelated words (อย่าง, อยู่, รอย, สวย, ...), which used to
# flood fda_raw_info with dozens of meaningless snippets per row and no real
# signal. "อย\." (with the dot) is the actual FDA abbreviation and doesn't
# have this problem, since a literal period practically never appears
# mid-word in scraped Thai text.
FDA_TEXT_KEYWORDS = r"(เลขที่ใบจดแจ้ง|เลขจดแจ้ง|ใบอนุญาตโฆษณา|รหัสใบอนุญาต|อย\.|FDA)"


def collect_fda_raw_text(df: pd.DataFrame, row_idx, extra_text: str = "") -> str:
    """
    Gather any explicit FDA/registration-number text already present in the
    source row, so the AI has something concrete to copy from. Returns ""
    if nothing is present — this is passed to the LLM as grounding context;
    it must NEVER be used to invent a number that isn't actually there.

    Scans two things:
      1. FDA_RAW_COLUMN_ALIASES — columns that explicitly hold a
         registration/notification number, read straight from the raw file.
      2. `extra_text` — the row's already-resolved description /
         ingredient_pref / other_specs text, which by the time this is
         called already includes the alias-resolved values PLUS the
         dynamic _collect_extra_specs() sweep of every leftover column
         (Lazada's ~40 PDP attributes, Konvy's usage/brand_description,
         Shopee's "Other", etc.). Scanning that instead of a separate
         hardcoded list of 4 column names means an inline mention like
         "เลขที่ใบจดแจ้ง 12-1-xxxxx" gets caught no matter which platform
         column it happens to land in, and automatically stays in sync
         with every future improvement to what build_insight_batch_row()
         picks up — rather than silently drifting out of sync again like
         the old fixed FDA_TEXT_SCAN_COLUMNS list did.
    """
    parts: List[str] = []

    if row_idx in df.index:
        lower_cols = _build_lower_cols(df)
        for alias in FDA_RAW_COLUMN_ALIASES:
            if alias in lower_cols:
                raw_val = df.at[row_idx, lower_cols[alias]]
                val = _meaningful(raw_val)
                # _meaningful() already strips blank/"nan"/"none" AND platform
                # placeholder sentinels like Shopee's literal "Other" (used to
                # fill empty PDP fields such as "FDA Registration No.") — a
                # plain blank/nan/none check alone let "Other" through here,
                # which used to get fed to the LLM as if it were a real FDA
                # value on every Shopee row.
                if not val:
                    continue
                # Deterministically pre-parse rather than handing the LLM a
                # raw JSON blob to interpret itself. Lazada/Shopee's
                # qualification_info is a JSON string like
                # {"License Type": "TH_FDA_Advertising", "License Code":
                # "20-1-13451-5-0159"} — _extract_fda_from_raw() already
                # parses this reliably (tested: 33/33 correct on real
                # Lazada data vs. the LLM's own 32/33 when just shown the
                # raw blob as free text). Passing the already-extracted
                # number instead of the JSON wrapper removes that gap
                # entirely and doesn't depend on the model's JSON-parsing
                # accuracy. If the field is JSON but has no real code inside
                # (e.g. "TH_MANUFACTURER_NAME" with an empty License Code —
                # a legitimately different, non-FDA record), skip it rather
                # than passing noise that could tempt the model into
                # inventing something from an empty wrapper.
                parsed = _extract_fda_from_raw(raw_val)
                if val.strip().startswith("{"):
                    if parsed:
                        parts.append(parsed)
                    # else: JSON blob with no real code — not appended.
                else:
                    parts.append(parsed or val)

    if extra_text:
        for m in re.finditer(FDA_TEXT_KEYWORDS, extra_text, flags=re.IGNORECASE):
            snippet = extra_text[m.start(): m.start() + 80].replace("\n", " ")
            parts.append(snippet.strip())

    return " | ".join(parts)


# Optional context columns fed into analyze_product_batch() for each row.
# Not every source file has all of these — missing ones are sent as "".
INSIGHT_BATCH_ROW_COLUMNS = [
    "product_name", "brand_name", "description", "ingredient_pref",
    "other_specs", "category", "stock_status", "location",
]

# Case-insensitive alias lists so build_insight_batch_row() finds these
# fields regardless of which raw file it's fed. This matters because
# process_file() / build_insight_batch_row() can be called two different
# ways:
#   1. Directly on a single platform's raw export (product_agent.py's
#      "Clean Product Name" option) — column names are whatever that
#      platform's scraper actually wrote, e.g. Shopee's "Description" /
#      "Ingredient Preference" / "Other" (see cloak_shopee_AI_bot.py),
#      Watsons' "product_content" / "ingredients" (cloak_watsons.py),
#      Lazada's "description" / "all_specs" (cloak_lazada.py), Konvy's
#      "other_attributes" (cloak_konvy.py).
#   2. On the already-combined Omnichannel_Product_Master.xlsx, where
#      combine_extracted_files() has renamed everything to these exact
#      lowercase target names via MASTER_COLUMN_ALIASES.
# Exact-name matching only ever satisfied case (2) — every raw per-platform
# file in case (1) has real detail text sitting under a different column
# name, so it was silently read as "" even when present. Keep these lists
# in sync with MASTER_COLUMN_ALIASES below if a platform's field names
# ever change.
INSIGHT_COLUMN_ALIASES = {
    "product_name":    ["product_name"],
    "brand_name":      ["brand_name", "raw_brand_name", "brand"],
    "description":     ["description", "product_content", "product description"],
    "ingredient_pref": ["ingredient preference", "ingredients", "ingredient_pref", "ingredient"],
    "other_specs":     ["all_specs", "other", "other_specs", "other_attributes"],
    "category":        ["category", "main_category", "raw_main_category"],
    "stock_status":    ["stock", "discount stock", "other stock", "stock_status", "in_stock"],
    "location":        ["ships from", "location"],
}

# Some scrapers write a literal sentinel instead of leaving a field blank
# when nothing was found — e.g. cloak_shopee_AI_bot.py's detail-page JS
# does `mapped["Ingredient Preference"] = ... || "Other"`. Left as-is,
# that string would (a) get counted as "real detail" when deciding which
# analysis use-case a row belongs to, and (b) get handed to the LLM as if
# "Other" were an actual ingredient/spec value. Treat these the same as a
# truly blank cell.
_PLACEHOLDER_VALUES = {"", "nan", "none", "other", "-", "n/a", "na", "null"}


def _meaningful(text) -> str:
    """Strip a field down to '' if it's blank or a known placeholder sentinel,
    otherwise return the stripped text."""
    t = str(text or "").strip()
    return "" if t.lower() in _PLACEHOLDER_VALUES else t


# Columns checked to decide whether a row has genuine detail-page text to
# ground an analysis in (use case 1) vs. nothing but the name/brand
# (use case 2). See analyze_product_batch()'s `mode` parameter.
_DETAIL_FIELDS = ("description", "ingredient_pref", "other_specs")
_MIN_DETAIL_CHARS = 12  # a couple of real words — not just a stray short spec value


def _row_has_detail(row: dict) -> bool:
    """True if this batch row carries real description/ingredient/spec text
    (use case 1), False if there's nothing but product_name/brand_name to
    go on (use case 2 — analyze from the name alone)."""
    combined = " ".join(_meaningful(row.get(f, "")) for f in _DETAIL_FIELDS).strip()
    return len(combined) >= _MIN_DETAIL_CHARS


# Columns that are pure identity/pricing/tracking/media metadata — never
# meaningful "spec" data for the AI insight step — so they're skipped when
# _collect_extra_specs() sweeps up whatever's left over. Anything NOT in
# this set (and not already picked up by INSIGHT_COLUMN_ALIASES) gets
# folded into other_specs as "Column: value".
_NON_SPEC_COLUMNS = {
    "row_idx", "product_id", "sku_id", "product_name", "product_name_clean",
    "brand_name", "brand", "discount_price", "original_price", "sale_price",
    "sale_price_thb", "original_price_thb", "product_price", "price_per_pieces",
    "discount", "discount_percent", "sold_count", "sold", "rating_score",
    "rating_stars", "review_count", "reviews", "in_stock", "is_sponsored",
    "shop_id", "shop_name", "shop_key", "is_mall", "product_url", "image_url",
    "main_image", "detail_images", "description_images", "source_platform",
    "source_platform_x", "source_platform_y", "source", "collected_at",
    "collected_at_x", "collected_at_y", "scraped_date", "sales_values",
    "product_size", "product_size_unit", "size_unit", "product_pieces",
    "keyword_searched", "tab_clicked", "coupons", "free_gift", "product_code",
    "qualification_info", "registration_number", "fda registration no.",
    "fda_noti", "product_id", "sku", "model",
    # already captured explicitly via INSIGHT_COLUMN_ALIASES — skip so they
    # don't get duplicated into the extra-specs sweep below
    "description", "product_content", "product description",
    "ingredient preference", "ingredients", "ingredient_pref", "ingredient",
    "all_specs", "other", "other_specs", "other_attributes",
    "category", "main_category", "sub_category", "group_category", "leaf_category",
    "stock", "discount stock", "other stock", "stock_status",
    "ships from", "location",
}


def _collect_extra_specs(df: pd.DataFrame, row_idx, max_chars: int = 900) -> str:
    """Sweep up every column NOT already accounted for by a known field and
    fold any real value into a 'Column: value' spec string.

    This is what actually captures Lazada's ~40 native PDP attribute
    columns (Skin Type, Skin Care Benefits, SPF, Skin Concerns, Finish,
    Makeup Benefits, Recommended User, ...) — none of them have a fixed
    column name worth hardcoding an alias for individually (and Lazada adds
    new ones over time), so without this sweep they were silently dropped
    even though they're often better category/segment signal than free-text
    description.
    """
    parts, total = [], 0
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _NON_SPEC_COLUMNS or key.endswith("_x") or key.endswith("_y"):
            continue
        val = _meaningful(df.at[row_idx, col])
        if not val:
            continue
        piece = f"{col}: {val}"
        if total + len(piece) > max_chars:
            break
        parts.append(piece)
        total += len(piece)
    return " | ".join(parts)


def build_insight_batch_row(df: pd.DataFrame, row_idx) -> dict:
    """
    Build one row of the analyze_product_batch() input payload.
    Shared by process_file() (Step 2) and product_agent.py's
    'Identify Product Information' menu so the two call sites can't drift
    out of sync with each other.
    """
    lower_cols = _build_lower_cols(df)
    row: dict = {"row_idx": int(row_idx)}
    for col in INSIGHT_BATCH_ROW_COLUMNS:
        aliases = INSIGHT_COLUMN_ALIASES.get(col, [col])
        val = _lookup(df, row_idx, aliases, lower_cols)
        val = "" if pd.isna(val) else str(val)
        # Sanitize the detail-text columns specifically; product_name /
        # brand_name / category / stock_status / location are left as-is
        # since e.g. a genuinely blank stock_status isn't a "placeholder".
        row[col] = _meaningful(val) if col in _DETAIL_FIELDS else val

    extra = _collect_extra_specs(df, row_idx)
    if extra:
        row["other_specs"] = f"{row['other_specs']} | {extra}" if row["other_specs"] else extra

    scan_text = " ".join(
        filter(None, [row.get("description", ""), row.get("ingredient_pref", ""), row.get("other_specs", "")])
    )
    row["fda_raw_info"] = collect_fda_raw_text(df, row_idx, extra_text=scan_text)
    return row


def _get_row_description(df: pd.DataFrame, row_idx, max_chars: int = 800) -> str:
    """
    Resolve the row's scraped description/detail-page text (Watsons'
    product_content, Lazada's description, Shopee's Description, etc.) via
    the same INSIGHT_COLUMN_ALIASES used by build_insight_batch_row(), for
    use as optional grounding context in clean_product_data() during
    Step 1 (naming) — before Step 2 (insight analysis) has run.

    HTML-stripped and length-capped for the same reason
    analyze_product_batch() sanitises it: Watsons' product_content in
    particular can carry raw HTML bloat that isn't useful token spend.
    Returns "" if the row has no real description text (a placeholder
    sentinel like "Other" doesn't count — see _meaningful()).
    """
    if row_idx not in df.index:
        return ""
    lower_cols = _build_lower_cols(df)
    aliases = INSIGHT_COLUMN_ALIASES.get("description", ["description"])
    val = _lookup(df, row_idx, aliases, lower_cols)
    text = _meaningful(val)
    if not text:
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:max_chars]


def analyze_product_batch(batch: List[dict], max_retries: int = 5, mode: str = "detailed") -> List[dict]:
    """Analyze a batch of product rows and append the NEW_COLUMNS insight fields.

    mode:
      - "detailed"  (use case 1) — every row in `batch` has real scraped
        description/ingredient/spec text (see _row_has_detail()). Analysis
        must be grounded strictly in that text; no inference beyond it.
      - "name_only" (use case 2) — rows with nothing but product_name /
        brand_name (e.g. Konvy, which never scrapes a description at all,
        or any row where the detail page genuinely had none). The LLM is
        explicitly told this is expected and to use general product-category
        knowledge to make a best-effort inference from the name/brand,
        instead of the previous behavior where the strict "don't hallucinate"
        prompt caused the model to just return blank fields for these rows.
    """
    if not batch or max_retries <= 0:
        print("  [AI-INSIGHT] Max retries reached or empty batch. Skipping batch.", flush=True)
        return []

    # --- SANITIZE WATSONS HTML BLOAT ---
    import re
    for item in batch:
        if "description" in item and isinstance(item["description"], str):
            # Strip HTML tags
            clean_desc = re.sub(r'<[^>]+>', ' ', item["description"])
            # Truncate to prevent LLM token overflow
            item["description"] = clean_desc

    # brand_name lookup by row_idx: the LLM's JSON response only carries back
    # NEW_COLUMNS fields, not brand_name, but apply_supplement_category_override needs it.
    _brand_by_idx = {
        int(b["row_idx"]): str(b.get("brand_name") or "")
        for b in batch if b.get("row_idx") is not None
    }
    # product_name lookup by row_idx: needed as context for
    # _llm_repair_category() when a category guess fails validation.
    _name_by_idx = {
        int(b["row_idx"]): str(b.get("product_name") or "")
        for b in batch if b.get("row_idx") is not None
    }

    if mode == "name_only":
        data_availability_block = """
--------------------------------------------------
DATA AVAILABILITY: NAME-ONLY — NO DESCRIPTION PROVIDED (EXPECTED)
--------------------------------------------------
None of the products below have a scraped description, ingredient list, or
spec sheet — only the product name (and brand, if identifiable) is
available. This is EXPECTED for these rows (e.g. this platform's scraper
never captures a description), NOT an error condition, so DO NOT return
blank fields just because detail text is missing.

Use your general knowledge of cosmetic / personal-care / consumer products
to make a reasonable, best-effort inference from the product name and
brand alone — e.g. a title containing "Sunscreen SPF50" clearly implies UV
protection and daily-wear use case even with no separate description; a
title containing "Matte Liquid Lip" clearly implies a lip product with a
matte finish. Every field below (Product_Type, Key_Benefits,
Primary_Use_Case, Texture_Finish, Target_Users, Ingredient_Functions,
Performance_Claims, Additional_Attributes, Product_Insights,
Industry/Category/Sub_category/Segment) must still be filled in with your best inference — do not leave them blank.

Exception: still NEVER invent a specific FDA/registration number or an
exact clinical statistic/percentage that isn't implied by the name itself —
FDA_Noti MUST stay "" unless a number is explicitly present in "fda_raw_info".

Every Product_Insights value produced under this mode MUST start with the
exact tag "[Inferred from name only] " so downstream readers know this
wasn't grounded in a real product description.
"""
        hallucination_rule = (
            '- Inference from the product name/brand alone is REQUIRED and expected in '
            'this mode (see DATA AVAILABILITY above) — do not return blank fields for '
            'that reason. Still NEVER invent an FDA/registration number or an '
            'unverifiable exact statistic.'
        )
    else:
        data_availability_block = """
--------------------------------------------------
DATA AVAILABILITY: DESCRIPTION/DETAIL PROVIDED
--------------------------------------------------
Every product below includes real scraped description, ingredient, and/or
spec text (see the "description" / "ingredient_pref" / "other_specs"
fields). Ground every field STRICTLY in that text plus the product name —
this is use case 1 ("has detail"), as opposed to the name-only inference
mode used for rows with no such text.
"""
        hallucination_rule = "- DO NOT hallucinate or infer missing information"

    system_prompt = f"""
You are a professional cosmetic product analyst specializing in skincare and makeup formulations.

Your task is to analyze EACH product independently using ONLY the provided fields:
- Product Name
- Ingredients
- Product Description (Product Content)
{data_availability_block}
--------------------------------------------------
CRITICAL ISOLATION RULE (HIGHEST PRIORITY)
--------------------------------------------------
- Each product MUST be analyzed COMPLETELY INDEPENDENTLY
- NEVER compare products
- NEVER reference other rows, products, or indices
- NEVER use phrases like:
  "same as", "similar to", "another product", "row X", "previous product"
- Treat every product as if it is the ONLY product in the dataset

--------------------------------------------------
CATEGORY TAXONOMY (CLOSED LIST — HIGHEST PRIORITY)
--------------------------------------------------
You MUST classify every product into exactly one 4-level combination
(Industry -> Category -> Sub_category -> Segment) from this
approved taxonomy, loaded directly from product_category.xlsx. Do NOT
invent, translate, merge, or modify any category label. Copy the text
EXACTLY as written below, including spelling, spacing, slashes, and
capitalization. In the tree below, each "-" level nests one level deeper:
Industry, then Category, then "Sub_category: leaf_a, leaf_b, ..."
where Sub_category is followed by its list of allowed Segment values.

{CATEGORY_TAXONOMY_TEXT}

Rules for Industry / Category / Sub_category / Segment:
- Industry MUST be one of the top-level labels shown above.
- Category MUST be a label listed directly under the chosen Industry.
- Sub_category MUST be one of the labels listed under the chosen Category
  (shown before the ":" at the third indent level).
- Segment MUST be one of the labels listed after the chosen
  Sub_category's ":".
- EXCEPTION — ingestible food supplements: if the product is a food
  supplement (protein powder, vitamins, tablets/capsules/probiotics taken
  orally, etc.), classify it under the "Food Supplement" Industry
  branch above (Vitamins & Minerals / Sports & Protein Nutrition / Beauty
  Supplements / Digestive Health / General Health Supplements) using its
  normal Category -> Sub_category -> Segment path. Do NOT
  force-fit it into an unrelated skincare/personal-care category. If none
  of the specific leaves fit, use Sub_category="Other Food Supplement",
  Segment="Other Food Supplement Products" under Industry="Food
  Supplement", Category="General Health Supplements".
- EXCEPTION — sun protection takes precedence over the naming format: if
  the description/ingredients/name state an SPF value (e.g. "SPF50+
  PA++++"), or state the product is a sunscreen / sun protection product
  ("กันแดด", "Chemical Sunscreen", "Hybrid Sunscreen", "UV protection" as
  its primary function), classify it under Sub_category="Face Sunscreen"
  or "Body Sunscreen" (whichever application area applies) — even if the
  product is marketed/named as a "Serum", "Cream", "Essence", or similar
  moisturizer-style term. The SPF/sun-protection function outranks the
  cosmetic texture/format implied by the name. Only classify it under
  Face Moisture / Body Moisture instead if there is genuinely no SPF
  value and no explicit sun-protection claim anywhere in the input.
- Otherwise, if you are genuinely uncertain which leaf fits best, choose the
  closest reasonable match from the list — never leave these fields blank
  for non-supplement products, and never output a category that is not in
  the list above.

--------------------------------------------------
OUTPUT FORMAT (STRICT JSON ONLY)
--------------------------------------------------

You MUST return a VALID JSON array where each element has EXACTLY these fields:

{{
  "row_idx": <int>,
  "Industry": "",
  "Category": "",
  "Sub_category": "",
  "Segment": "",
  "Product_Type": "",
  "Key_Benefits": "",
  "Primary_Use_Case": "",
  "Texture_Finish": "",
  "Target_Users": "",
  "Ingredient_Functions": "",
  "Performance_Claims": "",
  "Additional_Attributes": "",
  "Product_Insights": "",
  "FDA_Noti": ""
}}

-----------------------------------------
FIELD INSTRUCTIONS
--------------------------------------------------

- Industry → top-level category from the approved taxonomy above
- Category → sub-category from the approved taxonomy above (must belong to Industry)
- Sub_category → mid-level grouping from the approved taxonomy above (must belong to Category)
- Segment → leaf category from the approved taxonomy above (must belong to Sub_category)
- Product_Type → category of product (e.g., sunscreen, foundation powder, lip tint)
- Key_Benefits → core functional outcomes (oil control, hydration, coverage, UV protection)
- Primary_Use_Case → when/how it is used (daily wear, acne treatment, long-wear makeup)
- Texture_Finish → sensory + visual finish (matte, dewy, lightweight, silky, buildable)
- Target_Users → skin type or user group (oily skin, sensitive skin, makeup users)
- Ingredient_Functions → explain roles of key ingredients (UV filters, emollients, peptides, humectants)
- Performance_Claims → durability or visible results (long-lasting, waterproof, non-cakey)
- Additional_Attributes → SPF, anti-aging, brightening, coverage level, etc. — anything genuinely notable that isn't already captured by Key_Benefits/Performance_Claims/Texture_Finish. Many simple single-attribute or shade-variant products (e.g. a plain lip oil, a single blush/concealer shade) legitimately have nothing further to add here — leave it as an empty string "" rather than repeating another field or inventing something. Do NOT treat an empty Additional_Attributes as a mistake to fix on the next pass.
- Product_Insights → concise paragraph (3–5 sentences max) summarizing all aspects
- FDA_Noti → the product's FDA / health-product registration or notification number as it appears explicitly in the provided fields. It must be stored as a string and represent exactly 13 digits, with no alphabetic text. Preserve the number exactly as written, including dashes or separators if present (e.g. "11-1-6800030661" or "2016700003052"). ONLY fill this field if a real FDA/notification number is explicitly present in the input (including "fda_raw_info", description, or other_specs). If no such explicit number is present, output an empty string "". Do NOT estimate or invent a number.

--------------------------------------------------
STRICT RULES
--------------------------------------------------

- Output MUST be in ENGLISH ONLY
- DO NOT repeat product name or raw ingredient list
{hallucination_rule}
- KEEP EACH FIELD CONCISE (1 sentence preferred, max 2)
- Product_Insights MUST be a paragraph (3–5 sentences)
- DO NOT include explanations outside JSON
- DO NOT include markdown
- DO NOT include extra fields
- Industry, Category, Sub_category, Segment MUST come from the approved taxonomy list above — exact text, no exceptions
- FDA_Noti MUST be left as an empty string "" unless a registration/notification number is explicitly present in the input — NEVER invent, guess, or compute one

--------------------------------------------------
VALIDATION RULE (VERY IMPORTANT)
--------------------------------------------------

- Output MUST be valid JSON array
- Each product must contain ALL fields
- No missing keys
- No extra keys
"""

    user_prompt = f"""
Analyze each product independently and return a JSON array.

CRITICAL:
- Each product MUST be processed independently
- DO NOT compare products
- DO NOT reference other rows or items
- DO NOT use phrases like "same as", "similar to", "another version"
- Industry / Category / Sub_category / Segment MUST be copied exactly from the approved taxonomy provided in the system prompt

OUTPUT FORMAT:

[
  {{
    "row_idx": <index>,
    "Industry": "",
    "Category": "",
    "Sub_category": "",
    "Segment": "",
    "Product_Type": "",
    "Key_Benefits": "",
    "Primary_Use_Case": "",
    "Texture_Finish": "",
    "Target_Users": "",
    "Ingredient_Functions": "",
    "Performance_Claims": "",
    "Additional_Attributes": "",
    "Product_Insights": "",
    "FDA_Noti": ""
  }}
]

NOTE ON "fda_raw_info": if an input row includes a "fda_raw_info" field, it is
a raw text snippet pulled directly from the source data that may contain an
explicit FDA/registration number. Only use it to COPY a number that is
literally present in it. If "fda_raw_info" is empty or contains no number,
FDA_Noti MUST be "".

INPUT DATA:
{json.dumps(batch, ensure_ascii=False)}
"""

    payload = {
        "model": INSIGHT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 10000,
    }

    # FIX: build the ordered list of models to try — primary INSIGHT_MODEL
    # first, then each INSIGHT_MODEL_FALLBACKS entry in order (deduplicated,
    # order preserved). Attempt N uses models_to_try[min(N, last index)], so
    # a batch that keeps failing on the primary model automatically moves on
    # to a different model instead of retrying the identical request against
    # a model that's already shown it can't produce valid JSON for this
    # batch — this is what was causing rows to be permanently dropped after
    # every retry hit the same failure mode (see "Rows [...] never came back
    # from analyze_product_batch()" / "STEP 2 INCOMPLETE" in the run log).
    _models_to_try = []
    for _m in [INSIGHT_MODEL] + INSIGHT_MODEL_FALLBACKS:
        if _m and _m not in _models_to_try:
            _models_to_try.append(_m)

    for attempt in range(max_retries):
        current_model = _models_to_try[min(attempt, len(_models_to_try) - 1)]
        if current_model != payload["model"]:
            print(
                f"  [AI-INSIGHT] Switching model {payload['model']!r} -> "
                f"{current_model!r} after {attempt} failed attempt(s) on "
                f"this batch.", flush=True,
            )
        payload["model"] = current_model
        try:
            _url, _headers = _endpoint_for_model(current_model)
            resp = requests.post(_url, headers=_headers, json=_prepare_request_payload(payload), timeout=60)
            if resp.status_code == 429:
                _limiter.on_429(resp.headers.get("Retry-After"))
                continue
            _raise_for_status_verbose(resp)
            resp_json = resp.json()
            choice = resp_json["choices"][0]
            raw = _safe_message_content(choice)
            finish_reason = choice.get("finish_reason", "")

            # FIX: previously a truncated response (finish_reason == "length",
            # i.e. the model hit max_tokens mid-JSON) looked identical in the
            # log to a genuinely malformed response — both just printed
            # "no valid JSON array. Retrying..." with zero diagnostic
            # content, so a systemic truncation problem (e.g. a batch whose
            # combined output regularly exceeds max_tokens) was
            # indistinguishable from a one-off flaky response and impossible
            # to diagnose from the log alone. Surface it explicitly, and
            # halve the batch on the next attempt so a smaller response is
            # less likely to hit the cap again.
            if finish_reason == "length":
                print(
                    f"  [AI-INSIGHT] Warning: response TRUNCATED (finish_reason="
                    f"'length', hit max_tokens={payload['max_tokens']}) on attempt "
                    f"{attempt + 1} for {len(batch)}-row batch. Retrying with a "
                    f"smaller batch...", flush=True,
                )
                if len(batch) > 1:
                    mid = len(batch) // 2
                    part_a = analyze_product_batch(batch[:mid], max_retries=max_retries - attempt - 1, mode=mode)
                    part_b = analyze_product_batch(batch[mid:], max_retries=max_retries - attempt - 1, mode=mode)
                    return part_a + part_b
                continue

            if not raw:
                print(f"  [AI-INSIGHT] Warning: empty response on attempt {attempt + 1}. Retrying...", flush=True)
                continue

            data = _extract_json_array(raw)
            if not isinstance(data, list) or not data:
                # FIX: this used to give no visibility into WHY parsing
                # failed. Print a snippet of the actual raw content so a
                # persistent failure (e.g. the model wrapping JSON in
                # commentary, refusing, or an API error page slipping
                # through as "content") is diagnosable from the log instead
                # of being a dead end.
                snippet = raw[:300].replace("\n", " ")
                print(
                    f"  [AI-INSIGHT] Warning: no valid JSON array on attempt "
                    f"{attempt + 1}. Raw response ({len(raw)} chars) starts: "
                    f"{snippet!r}{'...' if len(raw) > 300 else ''} — Retrying...",
                    flush=True,
                )
                continue

            cleaned = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                row_idx = item.get("row_idx")
                if row_idx is None:
                    continue
                out = {"row_idx": int(row_idx)}
                for col in NEW_COLUMNS:
                    out[col] = str(item.get(col, "") or "").strip()

                orig_l1 = out.get("Industry", "")
                orig_l2 = out.get("Category", "")
                orig_l3 = out.get("Sub_category", "")
                orig_l4 = out.get("Segment", "")

                # log=False here: we don't know yet whether this guess is
                # ultimately going to end up blank (repair may still fix
                # it below), so don't record it as a rejection until we're
                # sure it stays unresolved.
                l1, l2, l3, l4 = validate_category(orig_l1, orig_l2, orig_l3, orig_l4, log=False)

                if not l4 and ENABLE_CATEGORY_REPAIR and any([orig_l1, orig_l2, orig_l3, orig_l4]):
                    repaired = _llm_repair_category(
                        _name_by_idx.get(int(row_idx), ""),
                        (orig_l1, orig_l2, orig_l3, orig_l4),
                    )
                    if repaired:
                        l1, l2, l3, l4 = repaired

                if not l4 and any([orig_l1, orig_l2, orig_l3, orig_l4]):
                    # Still unresolved even after a repair attempt (or
                    # repair disabled/unavailable) — record it the same way
                    # validate_category(log=True) would have, so
                    # print_category_rejection_summary() still surfaces
                    # genuine taxonomy gaps for a human to add.
                    level = (
                        "main_category" if not l1 else
                        "sub_category" if not l2 else
                        "group_category" if not l3 else
                        "leaf_category"
                    )
                    CATEGORY_REJECTIONS.append({
                        "level": level, "Industry": orig_l1, "Category": orig_l2,
                        "Sub_category": orig_l3, "Segment": orig_l4,
                    })

                l1, l2, l3, l4 = apply_supplement_category_override(
                    out.get("Product_Type", ""), l1, l2, l3, l4,
                    brand_name=_brand_by_idx.get(int(row_idx), ""),
                )
                out["Industry"], out["Category"], out["Sub_category"], out["Segment"] = l1, l2, l3, l4
                cleaned.append(out)

            # Retry only missing rows if the model skipped anything.
            input_ids = {int(item["row_idx"]) for item in batch}
            output_ids = {int(item["row_idx"]) for item in cleaned}
            missing = input_ids - output_ids
            if missing:
                print(f"  [AI-INSIGHT] ⚠️ LLM missed {len(missing)} rows: {sorted(missing)}. Retrying missing rows...", flush=True)
                missing_batch = [item for item in batch if int(item["row_idx"]) in missing]
                missing_data = analyze_product_batch(missing_batch, max_retries=max_retries - 1, mode=mode)
                cleaned.extend(missing_data)

            _limiter.on_success()
            return cleaned

        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  [AI-INSIGHT] Failed after {max_retries} attempts: {e}", flush=True)
                return []
            time.sleep(2)

    return []

# Exact-title cache: the LLM is not perfectly reproducible run-to-run even at
# temperature=0, so two rows with the byte-identical product_name could
# previously get two different product_name_clean values simply because each
# row triggered its own independent API call. Caching by exact title
# guarantees every duplicate row gets the same answer (and saves API calls).
#
# ── Persistent cross-run cache ───────────────────────────────────────────────
# The in-memory dict above only survives one process. Re-running Step 1 on a
# new batch that happens to repeat product names already seen — a different
# platform's export of the same SKU, a re-run after an interruption, the same
# product re-scraped next week — used to burn a fresh LLM call for every one
# of those repeats. This mirrors the on-disk cache pattern already used for
# FDA lookups (FDA_CACHE_FILE below): load whatever's on disk at startup, and
# write through to disk the moment a NEW (non-cached) result is computed, so
# an interrupted run keeps everything it already paid for.
NAME_CACHE_DIR = os.path.join("memory")
NAME_CACHE_FILE = os.path.join(NAME_CACHE_DIR, "name_clean_cache.json")


def _load_name_cache() -> dict:
    if not os.path.exists(NAME_CACHE_FILE):
        return {}
    try:
        with open(NAME_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_name_cache(cache: dict) -> None:
    os.makedirs(NAME_CACHE_DIR, exist_ok=True)
    with open(NAME_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


_NAME_CACHE: dict = _load_name_cache()

def clean_product_data(product_name: str, description: str = "") -> dict:
    """Main entry: pre-classify → LLM → post-process → serialise.

    `description` is optional grounding context (the scraped product-detail
    text — Watsons' product_content, Lazada's description, etc.). It is only
    used to resolve which real product a TITLE is describing when the title
    itself is a special-edition/collab/gift-set wrapper — see
    ════ WHEN A DESCRIPTION IS PROVIDED ════ in SYSTEM_PROMPT. It never
    overrides the "Other" rules and is never used to invent an ungrounded
    name.

    Returns: {"product_name_clean": ..., "brand_name": ..., "product_size": ...,
              "size_unit": ..., "product_pieces": ...}
    e.g. {"product_name_clean": "SRICHAND Feelin Me Matte Liquid Lip",
          "brand_name": "SRICHAND", "product_size": "3", "size_unit": "g",
          "product_pieces": "1"}
    """
    empty_res = {"product_name_clean": "", "brand_name": "", "product_size": "", "size_unit": "", "product_pieces": ""}
    if not isinstance(product_name, str) or not product_name.strip():
        return empty_res

    title = product_name.strip()
    description = (description or "").strip()

    # Cache key includes the description whenever one is supplied, so a
    # title that shows up both with and without grounding context (or with
    # two different descriptions across platforms/listings) isn't forced to
    # share a cached result it didn't actually produce. Plain title-only
    # calls keep the original cache key so existing cached runs still hit.
    cache_key = title if not description else f"{title}\x00{description}"

    # Deterministic guardrails are checked BEFORE the cache, not after.
    # Rationale (QA fix): guardrail regexes (free-gift/Coming-Soon, multi-SKU,
    # vague-set) get tightened over time, but the on-disk cache is keyed by
    # title and never expires. If the cache were checked first, a title
    # processed under an OLDER/looser guardrail (or one that was buggy and
    # let it slip through to the LLM) would keep returning its stale,
    # incorrect cached result forever, even after the guardrail is fixed —
    # e.g. "Gentle Colors New Product Coming Soon2" stayed cached with a
    # real-looking name while the identical (minus a trailing digit) title
    # "Gentle Colors New Product Coming Soon" correctly hit the newer
    # guardrail and came back "Other". Checking pre_classify() first makes
    # every current guardrail authoritative and self-healing: it overwrites
    # any old cached value the moment the guardrail newly applies, and only
    # titles pre_classify() has no opinion on ever fall back to the cache /
    # LLM call.
    pre = pre_classify(title)
    if pre is not None:
        result = post_process(pre, title)
        final = {
            "product_name_clean": str(result.get("product_name_clean") or ""),
            "brand_name":         str(result.get("brand_name")         or ""),
            "product_size":       str(result.get("product_size")       or ""),
            "size_unit":          str(result.get("size_unit")          or ""),
            "product_pieces":     str(result.get("product_pieces")     or ""),
        }
        _NAME_CACHE[cache_key] = final
        _save_name_cache(_NAME_CACHE)
        return final

    if cache_key in _NAME_CACHE:
        cached = _NAME_CACHE[cache_key]
        # Re-run post_process() on the cached result instead of returning it
        # verbatim. Code-level guardrails (brand canonicalization, the
        # Other-recovery backstops, etc.) get tightened over time — but the
        # on-disk cache never expires on its own, so without this a title
        # that was cleaned under an OLDER/buggier guardrail set (e.g. the
        # LLM wrongly returning "Other" for "สุรีย์พร ลิปแอนด์ล็อค...")
        # would keep serving that same stale wrong result forever, even
        # after the guardrail that would fix it ships — the exact same
        # staleness problem the pre_classify()-before-cache ordering above
        # already solves for deterministic guardrails, just for the LLM
        # path instead. Costs nothing extra (no API call) and only ever
        # rewrites a cached value when today's post_process() actually
        # disagrees with what's stored.
        fixed = post_process(dict(cached), title)
        final = {
            "product_name_clean": str(fixed.get("product_name_clean") or ""),
            "brand_name":         str(fixed.get("brand_name")         or ""),
            "product_size":       str(fixed.get("product_size")       or ""),
            "size_unit":          str(fixed.get("size_unit")          or ""),
            "product_pieces":     str(fixed.get("product_pieces")     or ""),
        }
        if final != cached:
            print(f"    [cache] Reusing cached result for: {title!r} (updated by current guardrails)", flush=True)
            _NAME_CACHE[cache_key] = final
            _save_name_cache(_NAME_CACHE)
        else:
            print(f"    [cache] Reusing cached result for: {title!r}", flush=True)
        return final

    result = call_llm(title, description=description)
    result = post_process(result, title)

    final = {
        "product_name_clean": str(result.get("product_name_clean") or ""),
        "brand_name":         str(result.get("brand_name")         or ""),
        "product_size":       str(result.get("product_size")       or ""),
        "size_unit":          str(result.get("size_unit")          or ""),
        "product_pieces":     str(result.get("product_pieces")     or ""),
    }
    _NAME_CACHE[cache_key] = final
    _save_name_cache(_NAME_CACHE)
    return final


# ── File helpers ──────────────────────────────────────────────────────────────
SUPPORTED = {".csv", ".xlsx", ".xls"}

def list_sheet_names(path: str) -> List[str]:
    """Return the sheet names of an Excel workbook (empty list for .csv,
    or if the workbook can't be inspected for some reason)."""
    if Path(path).suffix.lower() == ".csv":
        return []
    try:
        return pd.ExcelFile(path).sheet_names
    except Exception:
        return []


def read_file(path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    sheet_name=None (default): .csv is read as-is; .xlsx/.xls uses the
    smart "final_products" > "product_detail" > sheet 0 auto-detection
    in _read_excel_preferring_final_products().

    sheet_name=<name or 0-based index as str>: reads that exact sheet
    instead of auto-detecting, overriding the preference above. Ignored
    for .csv files.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'.")
    if ext == ".csv":
        return pd.read_csv(path, dtype=str)
    return _read_excel_preferring_final_products(path, sheet_name=sheet_name)


# Some platform exports (typically named "*_COMBINED.xlsx") are workbooks
# with THREE sheets:
#   1. "shop_products"   — the raw listing-page scrape only (~20 columns).
#   2. "product_detail"  — the detail-page scrape merged in, but still
#                          carrying duplicated/unreconciled join columns
#                          (source_platform_x/_y, collected_at_x/_y).
#   3. "final_products"  — the fully merged, de-duplicated row: every
#                          listing column PLUS the detail-page attributes
#                          (qualification_info, description, and spec
#                          fields like "Skin Care Benefits", "Product
#                          Type", etc.) that FDA_Noti extraction and the
#                          richer category/attribute columns depend on.
#
# pd.read_excel(path) with no sheet_name defaults to sheet 0, which is
# "shop_products" — silently dropping every detail-page column. That
# doesn't break loudly; it just means qualification_info/description are
# never seen, so FDA_Noti and several attribute columns quietly come out
# blank for every row in these files. Prefer "final_products" (falling
# back to "product_detail", then sheet 0) whenever the workbook has it.
_PREFERRED_SHEETS = ("final_products", "product_detail")


def _read_excel_preferring_final_products(path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    # A handful of transient conditions (the scraper still flushing the file
    # to disk, Excel/antivirus briefly holding a lock right after it was
    # written) can make openpyxl choke on the zip/XML mid-read and raise
    # something like "no element found: line 2061, column 24" even though
    # the file is perfectly fine a second later. Retry a few times with a
    # short pause before giving up and surfacing a clearer error.
    for attempt in range(3):
        try:
            xls = pd.ExcelFile(path)
        except (zipfile.BadZipFile, ET.ParseError) as e:
            if attempt < 2:
                print(
                    f"  [!] Transient read error on {Path(path).name} "
                    f"(attempt {attempt + 1}/3): {e} — retrying...",
                    flush=True,
                )
                time.sleep(1.5)
                continue
            raise ValueError(
                f"Could not read {Path(path).name} after 3 attempts — the file may "
                f"still be open/locked in Excel or mid-write by the scraper. "
                f"Close it and make sure the scrape has finished, then retry. "
                f"(underlying error: {e})"
            ) from e
        except Exception:
            # Not a multi-sheet-capable file (or unreadable some other way) —
            # let the plain reader surface the real error.
            return pd.read_excel(path, dtype=str)
        else:
            break

    sheet_lookup = {s.strip().lower(): s for s in xls.sheet_names}

    # Explicit override — the caller (or the user, via product_agent.py's
    # sheet prompt) asked for a specific sheet, so honor it instead of the
    # final_products/product_detail auto-preference below.
    if sheet_name is not None:
        raw = str(sheet_name).strip()
        if raw.lower() in sheet_lookup:
            return pd.read_excel(xls, sheet_name=sheet_lookup[raw.lower()], dtype=str)
        if raw.isdigit() and int(raw) < len(xls.sheet_names):
            return pd.read_excel(xls, sheet_name=int(raw), dtype=str)
        raise ValueError(
            f"Sheet '{sheet_name}' not found in {Path(path).name}. "
            f"Available sheets: {xls.sheet_names}"
        )

    for preferred in _PREFERRED_SHEETS:
        if preferred in sheet_lookup:
            return pd.read_excel(xls, sheet_name=sheet_lookup[preferred], dtype=str)

    # Single-sheet workbook (e.g. Watsons/Konvy-style exports) — sheet 0 is
    # already the whole file, nothing to prefer.
    return pd.read_excel(xls, sheet_name=0, dtype=str)

def output_path_for(input_path: str) -> str:
    p = Path(input_path)
    return str(p.parent / (p.stem + "_extracted" + p.suffix))

def save_file(df: pd.DataFrame, path: str):
    if Path(path).suffix.lower() == ".csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(path, index=False)


# ── Price helpers (shared with product_agent.py) ──────────────────────────────
# Ordered by preference: discounted/selling price first (what the customer
# actually pays), original/list price as fallback.
PRICE_COL_ALIASES = [
    "discount_price", "sale_price_thb", "sale_price", "selling_price",
    "unit_price", "price", "original_price_thb", "original_price",
]

def find_price_column(df: pd.DataFrame) -> Optional[str]:
    """
    Locate the SINGLE most-preferred price column by common alias
    (case-insensitive). Matches exact column names first, then falls back
    to substring matches (e.g. 'sale_price_thb' for alias 'sale_price') so
    platform-specific suffixes/prefixes don't cause detection to silently
    fail.

    NOTE: this only returns ONE column, for logging/display purposes
    ("Price column detected: ..."). It is NOT used any more to compute
    price_per_pieces for the whole dataframe — see
    _resolve_all_price_columns() / compute_price_per_pieces() below for why.
    """
    lower_cols = _build_lower_cols(df)
    for alias in PRICE_COL_ALIASES:
        if alias in lower_cols:
            return lower_cols[alias]
    for alias in PRICE_COL_ALIASES:
        for lc, original in lower_cols.items():
            if alias in lc:
                return original
    return None

def _resolve_all_price_columns(df: pd.DataFrame) -> List[str]:
    """
    Return ALL columns in this dataframe that match a price alias, ordered
    by PRICE_COL_ALIASES preference (most-preferred / "what the customer
    actually pays" first). Used to coalesce price per ROW rather than
    picking a single column for the whole dataframe.

    Bug this fixes: on combined/omnichannel files, different source
    platforms populate different price columns for the same logical field
    — e.g. in omnichannel_master.xlsx, Shopee/Lazada rows carry a value in
    'discount_price', while Konvy rows only populate 'sale_price' and
    Watsons rows only populate 'sale_price_thb' / 'original_price_thb'.
    find_price_column() used to return just ONE of these (e.g.
    'discount_price', since it's first in PRICE_COL_ALIASES and is present
    as a column), and compute_price_per_pieces() divided that single
    column by product_pieces for every row. Rows belonging to a platform
    that didn't populate that particular column ended up with NaN price ->
    blank price_per_pieces -> blank product_segment ("Unspecified" price
    tier downstream), even though those rows had perfectly good price data
    sitting in a different column. Confirmed against
    omnichannel_master.xlsx: all 270 rows with no product_segment were
    exactly the Konvy (191) + Watsons (79) rows, 100% of which had a
    non-null value in 'sale_price'/'sale_price_thb'/'original_price_thb'.
    """
    lower_cols = _build_lower_cols(df)
    cols: List[str] = []
    for alias in PRICE_COL_ALIASES:
        if alias in lower_cols and lower_cols[alias] not in cols:
            cols.append(lower_cols[alias])
    for alias in PRICE_COL_ALIASES:
        for lc, original in lower_cols.items():
            if alias in lc and original not in cols:
                cols.append(original)
    return cols

def coerce_numeric(series: pd.Series) -> pd.Series:
    """Strip currency symbols / commas and cast to float."""
    cleaned = (
        series.fillna("").astype(str)
        .str.replace(r"[฿$,\s]", "", regex=True)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    # pd.to_numeric coerces "" (and any other non-numeric leftovers) straight to
    # NaN with no dtype downcasting involved, so it never triggers the pandas
    # FutureWarning that `.replace("", nan)` does on an object-dtype Series.
    return pd.to_numeric(cleaned, errors="coerce")

def compute_price_per_pieces(df: pd.DataFrame, price_col: Optional[str] = None) -> pd.Series:
    """
    Vectorised price_per_pieces = price / product_pieces.
    Safe to call repeatedly (e.g. at every checkpoint) since it only reads
    'product_pieces' and the price alias columns — all already present.
    Blank/zero pieces default to 1 so division never breaks.

    price_col (optional, kept for backward compatibility with callers that
    already resolved one via find_price_column()) is treated as the
    HIGHEST-priority column if given, but is no longer the ONLY column
    consulted: every row is coalesced across ALL matching price-alias
    columns present in the dataframe (in PRICE_COL_ALIASES preference
    order), so a row missing its preferred column falls back to whichever
    alias column it DOES have data in, instead of silently going blank.
    See _resolve_all_price_columns() for the bug this fixes.
    """
    price_cols = _resolve_all_price_columns(df)
    if price_col and price_col in df.columns:
        if price_col in price_cols:
            price_cols.remove(price_col)
        price_cols.insert(0, price_col)

    if not price_cols:
        return pd.Series([""] * len(df), index=df.index)

    pieces_num = pd.to_numeric(df.get("product_pieces", 1), errors="coerce").fillna(1)
    pieces_num = pieces_num.where(pieces_num > 0, 1)

    # Coalesce row-wise: first non-null numeric value found across the
    # ordered price columns for that row (NOT one global column for
    # every row).
    price_num = coerce_numeric(df[price_cols[0]])
    for extra_col in price_cols[1:]:
        price_num = price_num.combine_first(coerce_numeric(df[extra_col]))

    result = (price_num / pieces_num).round(2)
    return result.apply(lambda v: "" if pd.isna(v) else f"{v:.2f}")


# ── Process one file (resume + Ctrl+C safe) ───────────────────────────────────
# Characters ignored when building a "same SKU regardless of spacing/casing"
# grouping key below -- keeps letters/digits (Latin + Thai) only.
_NAME_KEY_STRIP_RE = re.compile(r'[^a-zA-Z0-9\u0E00-\u0E7F]')


def _normalize_near_duplicate_names(df: pd.DataFrame) -> int:
    """
    Code-level backstop (QA fix): the LLM sometimes returns the SAME
    product with different spacing or casing across rows (e.g. "Oil& Mate"
    vs "Oil&Mate", "MizuMi" vs "Mizumi") even though it's the identical
    SKU. Since every downstream aggregation (Top-10 tables, price-segment
    counts, category rollups) groups by product_name_clean, this silently
    fragments one real SKU into multiple "different" products.

    Builds a normalized grouping key per row (collapse whitespace, strip
    all remaining punctuation, lowercase) and, for any group where more
    than one distinct product_name_clean string maps to the same key,
    canonicalizes every row in that group to whichever exact string is
    most common (ties broken by pandas' stable first-seen order, so the
    result is deterministic). This never invents a new name -- it only
    ever picks among strings the LLM itself already produced.

    Returns the number of rows whose product_name_clean was rewritten.
    """
    if "product_name_clean" not in df.columns:
        return 0

    names = df["product_name_clean"].fillna("").astype(str)
    valid = names.str.strip().ne("") & names.str.strip().str.lower().ne("other")
    if not valid.any():
        return 0

    keys = (
        names[valid]
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .apply(lambda s: _NAME_KEY_STRIP_RE.sub("", s).lower())
    )
    sub = pd.DataFrame({"name": names[valid], "key": keys})

    rewritten = 0
    for _key, group in sub.groupby("key"):
        if group["name"].nunique() < 2:
            continue  # already identical -- nothing to fix
        counts = group["name"].value_counts()
        canonical = counts[counts == counts.max()].index[0]
        canonical = re.sub(r"\s+", " ", canonical).strip()
        for i in group.index:
            if df.at[i, "product_name_clean"] != canonical:
                df.at[i, "product_name_clean"] = canonical
                rewritten += 1

    return rewritten


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 (optional): LLM QA RECHECK PASS
#
# Two problems _normalize_near_duplicate_names() (Pass "dedup") cannot catch
# on its own, because it only ever groups rows by a punctuation/case-stripped
# key of the ALREADY-PRODUCED product_name_clean string:
#
#   1. Duplicates that don't share a stripped-key match at all, e.g.
#      "MizuMi UV Bright Body Serum Vit C Hya" vs "MizuMi UV Bright Body
#      Serum" (same SKU, one row lost the "Vit C Hya" line-code words) —
#      these are different STRINGS, not just different spacing/casing of the
#      same string, so the deterministic pass never groups them together.
#   2. Genuinely wrong extractions with nothing to compare against (a typo,
#      a dropped SPF/PA, a shade name that leaked through) that happen to be
#      the only row using that exact name.
#
# This pass asks the LLM to look at each unique (original title ->
# product_name_clean) pair *in the context of every other clean name
# currently used in the sheet* and flag/correct anything that's either (a)
# not a faithful cleaning of its own title, or (b) really the same SKU as
# another name already in the list but written inconsistently. Genuinely
# different formulas/variants (e.g. the three MizuMi Toner Pad sub-lines —
# Pore Tightening / Pore Balancing / Soothing) are NOT merged; the prompt
# explicitly tells the model to keep those apart, mirroring SYSTEM_PROMPT's
# own "KEEP EVERY ENGLISH VARIANT/MODEL WORD" rule above.
#
# Called explicitly (menu option 4 / qa_recheck_file()), not automatically
# at the end of every process_file() run, since it's an extra LLM cost on
# top of Step 1/2 and is meant to be run once things have settled, on the
# UNIQUE set of names only (not per-row) to keep that cost small.
# ─────────────────────────────────────────────────────────────────────────────

QA_MODEL = os.getenv("QA_MODEL", INSIGHT_MODEL)
QA_BATCH_SIZE = int(os.getenv("QA_BATCH_SIZE", "25"))

QA_VERIFY_SYSTEM_PROMPT = """You are a Quality Assurance AI for e-commerce product data.

You will be given:
  - unique_clean_name_list: EVERY distinct product_clean_name currently used across the
    whole sheet (for context, so you can spot the same real product hiding under two
    different spellings).
  - a list of rows to verify, each with:
      "original"           — the raw, uncleaned product title
      "product_clean_name" — the name a first-pass AI extracted for it

For EACH row, decide if product_clean_name is CORRECT. It is correct only if it
satisfies ALL of these:

1. FAITHFUL TO THE TITLE — it is a reasonable brand + product-line + variant reading of
   "original" (dropping Thai marketing text, pack-count tags, and shade/flavor names is
   fine and expected; inventing something not grounded in the title is not).
2. KEEPS GENUINE FORMULA/VARIANT DIFFERENCES — SPF/PA ratings, and skin-concern /
   function words that identify a different formula (e.g. "Pore Tightening" vs
   "Pore Balancing" vs "Soothing") are DIFFERENT SKUs. NEVER merge these into one name
   and NEVER suggest merging them — a title naming one specific formula must keep that
   formula's own words.
3. CONSISTENT WITH unique_clean_name_list — if this SAME real product (same brand, same
   product line, same formula/variant, same SPF/PA if any) already appears in
   unique_clean_name_list under a different spelling (extra/missing spacing, punctuation,
   casing, a dropped/typo'd word, a missing SPF/PA that the title clearly states, etc.),
   product_clean_name should be corrected to match the OTHER (more complete/more common)
   spelling already in the list — do not leave two spellings of the same SKU standing.
   Only do this when it is really the same SKU; never merge two genuinely different
   formulas/variants just because they share a brand and product line.

Output ONLY a JSON array, one object per input row, with EXACTLY these fields:
{"original": "<copied exactly from input>",
 "product_clean_name": "<copied exactly from input>",
 "verify": true or false,
 "corrected_name": "<the correct name>" or null}

Rules:
- verify=true, corrected_name=null  → product_clean_name is already correct, keep as-is.
- verify=false, corrected_name="..." → product_clean_name is wrong or inconsistent;
  corrected_name is what it should be instead (either a fixed reading of "original", or
  the matching spelling already present in unique_clean_name_list).
- Never output corrected_name=null when verify=false.
- Never invent a corrected_name that isn't grounded in either "original" or an existing
  entry in unique_clean_name_list.
- Return every row you were given, in any order, with no extra commentary/markdown.
"""


def _qa_verify_batch(pairs: List[tuple], unique_names: List[str], max_retries: int = 3) -> List[dict]:
    """
    pairs: list of (original_title, product_name_clean) unique tuples to verify.
    unique_names: every distinct product_name_clean currently in the sheet (excluding
      "Other"), given as context so the model can spot cross-row inconsistencies.
    Returns the raw list of {"original", "product_clean_name", "verify", "corrected_name"}
    dicts the model reports for this batch (possibly fewer than len(pairs) if some are
    dropped by the model — caller should not assume full coverage).
    """
    if not pairs:
        return []

    user_prompt = (
        "unique_clean_name_list:\n"
        + json.dumps(unique_names, ensure_ascii=False)
        + "\n\nRows to verify:\n"
        + json.dumps(
            [{"original": o, "product_clean_name": c} for o, c in pairs],
            ensure_ascii=False,
        )
        + "\n\nReturn ONLY the JSON array described in the system prompt."
    )
    payload = {
        "model": QA_MODEL,
        "messages": [
            {"role": "system", "content": QA_VERIFY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 6000,
    }

    for attempt in range(max_retries):
        try:
            _url, _headers = _endpoint_for_model(payload["model"])
            resp = requests.post(_url, headers=_headers, json=_prepare_request_payload(payload), timeout=60)
            if resp.status_code == 429:
                _limiter.on_429(resp.headers.get("Retry-After"))
                continue
            _raise_for_status_verbose(resp)
            raw = _safe_message_content(resp.json()["choices"][0])
            data = _extract_json_array(raw)
            if isinstance(data, list) and data:
                _limiter.on_success()
                return data
            print(f"  [QA] Warning: no valid JSON array on attempt {attempt + 1}. Retrying...", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"  [QA] Error on attempt {attempt + 1}: {e}", flush=True)
            time.sleep(2)
    return []


def run_llm_qa_recheck(df: pd.DataFrame, batch_size: int = QA_BATCH_SIZE) -> int:
    """
    Three-pass QA recheck over an already-extracted dataframe:
      1. Deterministic near-duplicate normalization (spacing/casing) — reuses
         _normalize_near_duplicate_names() from Step 1.
      2. LLM verification: every UNIQUE (original title, product_name_clean) pair is
         checked against the full list of unique clean names (see
         QA_VERIFY_SYSTEM_PROMPT). Only pairs the model explicitly flags verify=false
         get rewritten, and only to the exact corrected_name it returns.
      3. Deterministic normalization is re-run once more, since the LLM's own
         corrections can introduce fresh spacing/casing near-duplicates.

    Mutates df in place. Returns the number of rows changed by the LLM pass (step 2).
    """
    if "product_name_clean" not in df.columns or "product_name" not in df.columns:
        print("  [QA] Skipped: dataframe has no product_name/product_name_clean columns.", flush=True)
        return 0

    fixed_pass1 = _normalize_near_duplicate_names(df)
    if fixed_pass1:
        print(f"  [QA] Pass 1/3 (deterministic dedup): canonicalized {fixed_pass1} near-duplicate name(s).", flush=True)
    else:
        print("  [QA] Pass 1/3 (deterministic dedup): nothing to fix.", flush=True)

    names = df["product_name_clean"].fillna("").astype(str)
    valid_mask = names.str.strip().ne("") & names.str.strip().str.lower().ne("other")
    unique_clean_names = sorted(set(names[valid_mask].str.strip()))

    pairs_df = df.loc[valid_mask, ["product_name", "product_name_clean"]].fillna("").astype(str)
    pairs_df["product_name"] = pairs_df["product_name"].str.strip()
    pairs_df["product_name_clean"] = pairs_df["product_name_clean"].str.strip()
    # Unique pairs only, first-seen order preserved -- identical (title, name) rows are
    # verified once, not once per duplicate row.
    unique_pairs = list(dict.fromkeys(zip(pairs_df["product_name"], pairs_df["product_name_clean"])))

    if not unique_pairs:
        print("  [QA] Pass 2/3 (LLM verify): no valid rows to check.", flush=True)
        return 0

    print(
        f"  [QA] Pass 2/3 (LLM verify): checking {len(unique_pairs)} unique "
        f"title→name pair(s) against {len(unique_clean_names)} distinct clean name(s) "
        f"in batches of {batch_size}...",
        flush=True,
    )

    corrections: dict = {}  # (original, clean) -> corrected_name
    for i in range(0, len(unique_pairs), batch_size):
        batch = unique_pairs[i:i + batch_size]
        results = _qa_verify_batch(batch, unique_clean_names)
        for item in results:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("original") or "").strip()
            clean = str(item.get("product_clean_name") or "").strip()
            verify = item.get("verify")
            corrected = str(item.get("corrected_name") or "").strip()
            if verify is False and corrected and corrected.lower() != clean.lower():
                corrections[(orig, clean)] = corrected
        print(f"    [QA] Verified {min(i + batch_size, len(unique_pairs))}/{len(unique_pairs)}...", flush=True)
        _limiter.wait()

    rows_fixed = 0
    if corrections:
        for idx in df.index[valid_mask]:
            key = (str(df.at[idx, "product_name"]).strip(), str(df.at[idx, "product_name_clean"]).strip())
            if key in corrections:
                df.at[idx, "product_name_clean"] = corrections[key]
                rows_fixed += 1
        print(
            f"  [QA] Pass 2/3: {len(corrections)} unique pair(s) flagged incorrect/inconsistent "
            f"→ {rows_fixed} row(s) corrected.",
            flush=True,
        )

        fixed_pass3 = _normalize_near_duplicate_names(df)
        print(
            f"  [QA] Pass 3/3 (deterministic dedup, post-correction): "
            f"canonicalized {fixed_pass3} more near-duplicate name(s)." if fixed_pass3 else
            "  [QA] Pass 3/3 (deterministic dedup, post-correction): nothing left to fix.",
            flush=True,
        )
    else:
        print("  [QA] Pass 2/3: no corrections needed -- all names verified consistent.", flush=True)

    return rows_fixed


def qa_recheck_file(input_path: str) -> str:
    """
    Entry point for menu option 4: load an already-extracted file, run
    run_llm_qa_recheck() over it, and save the result as
    "<name>_qa_checked.<ext>" alongside the input (never overwrites the input file,
    so the pre-QA version is always still there to diff against).
    """
    print(f"\n→ QA rechecking: {input_path}", flush=True)
    df = read_file(input_path)
    run_llm_qa_recheck(df)
    p = Path(input_path)
    out_path = str(p.parent / (p.stem + "_qa_checked" + p.suffix))
    save_file(df, out_path)
    print(f"  ✓ Saved: {out_path}", flush=True)
    return out_path


def process_file(input_path: str, sheet_name: Optional[str] = None) -> str:
    print(f"\n→ Reading: {input_path}", flush=True)
    source_df = read_file(input_path, sheet_name=sheet_name)

    if "product_name" not in source_df.columns:
        raise KeyError("Column 'product_name' not found.")

    price_col = find_price_column(source_df)

    out_path = output_path_for(input_path)
    new_cols = ["product_name_clean", "brand_name", "product_size", "size_unit", "product_pieces", "price_per_pieces", *NEW_COLUMNS]

    if Path(out_path).exists():
        working_df = read_file(out_path)
        for col in new_cols:
            if col not in working_df.columns:
                working_df[col] = ""
        if len(working_df) < len(source_df):
            extra = source_df.iloc[len(working_df):].copy()
            # Rename colliding raw columns in appended rows
            for col in new_cols:
                if col in extra.columns:
                    extra.rename(columns={col: f"raw_{col}"}, inplace=True)
            for col in new_cols:
                if col not in extra.columns:
                    extra[col] = ""
            working_df = pd.concat([working_df, extra], ignore_index=True)
        print("  Resuming from existing output.", flush=True)
    else:
        working_df = source_df.copy()
        
        # Rename any raw columns that clash with our AI output columns
        for col in new_cols:
            if col in working_df.columns:
                working_df.rename(columns={col: f"raw_{col}"}, inplace=True)

        idx = working_df.columns.get_loc("product_name") + 1
        for i, col in enumerate(new_cols):
            if col not in working_df.columns:
                working_df.insert(idx + i, col, "")

    for col in new_cols:
        working_df[col] = working_df[col].fillna("").astype(str)

    # Re-resolve price column against working_df (covers resumed files where the
    # original column name is preserved either way).
    price_col = find_price_column(working_df) or price_col
    if price_col and price_col in working_df.columns:
        print(f"  Price column detected: '{price_col}' → price_per_pieces will be computed.", flush=True)
    else:
        print(f"  [WARN] No price column found (looked for {PRICE_COL_ALIASES}) — price_per_pieces left blank.", flush=True)
        price_col = None

    # Rows needing processing: product_pieces is blank, any insight field is
    # still empty, or — for an already-valid (non-"Other") product — the newer
    # brand_name / size_unit fields haven't been backfilled yet (covers files
    # that were extracted before those fields existed).
    # NOTE: every column touched below is one of `new_cols` (cast to str via
    # the fillna("").astype(str) loop just above), so in principle it's
    # already guaranteed to be pure string data. But an explicit .astype(str)
    # is added at every .str accessor anyway — belt-and-braces — because a
    # "Resuming from existing output" run (Path(out_path).exists() branch
    # above) reads these columns straight back from a previously-SAVED xlsx,
    # and a column that's still 100% blank at save time (e.g. Product_Type
    # on a file where Step 2 hadn't run yet) can come back from openpyxl/
    # pandas as float64 NaN rather than the string "" it started as — which
    # crashed here with "expected string or bytes-like object, got 'float'"
    # on exactly this kind of resumed/partially-processed file.
    needs_work_mask = working_df["product_pieces"].fillna("").astype(str).str.strip().isin(["", "nan"])
    # Only REQUIRED_COLUMNS (NEW_COLUMNS minus OPTIONAL_COLUMNS) should ever
    # force a reprocess for being blank — OPTIONAL_COLUMNS (FDA_Noti,
    # Additional_Attributes) are legitimately blank for most/many rows by
    # design (see their FIELD INSTRUCTIONS above), so checking the full
    # NEW_COLUMNS here meant those rows were flagged needs_work on every
    # single run forever, since analyze_product_batch() would correctly
    # leave the same field blank again next time too — burning API calls
    # on rows that were already done.
    needs_work_mask = needs_work_mask | working_df[REQUIRED_COLUMNS].apply(
        lambda row: row.fillna("").astype(str).str.strip().eq("").any(), axis=1
    )
    is_valid_product = (
        working_df["product_name_clean"].fillna("").astype(str).str.strip().ne("")
        & working_df["product_name_clean"].fillna("").astype(str).str.strip().str.lower().ne("other")
    )
    brand_missing = is_valid_product & working_df["brand_name"].fillna("").astype(str).str.strip().isin(["", "nan"])
    size_present = working_df["product_size"].fillna("").astype(str).str.strip().isin(["", "nan"]).eq(False)
    unit_missing = is_valid_product & size_present & working_df["size_unit"].fillna("").astype(str).str.strip().isin(["", "nan"])
    # Re-flag rows that were already processed but ended up with a wrong,
    # force-fit category from a previous run — e.g. "Bomi B&B Shot Bio S"
    # (a metabolism-boosting drink shot) previously saved as "Colour
    # Cosmetics > Eye Make-Up > Mascara". These already have every
    # NEW_COLUMNS field filled, so they'd never get reprocessed otherwise.
    is_supplement_signal = (
        working_df["brand_name"].fillna("").astype(str).str.strip().str.lower().isin(_SUPPLEMENT_BRANDS)
        | working_df["Product_Type"].fillna("").astype(str).str.contains(_SUPPLEMENT_TYPE_RE, na=False)
        | working_df["product_name_clean"].fillna("").astype(str).str.contains(_SUPPLEMENT_TYPE_RE, na=False)
    )
    category_mismatch = (
        is_valid_product
        & is_supplement_signal
        & working_df["Industry"].fillna("").astype(str).str.strip().str.lower().ne("food supplement")
    )
    # Re-flag rows that were already processed but filed an SPF/sunscreen
    # product under Face Moisture / Body Care (etc.) instead of Face
    # Sunscreen / Body Sunscreen — see the "sun protection takes
    # precedence" rule added to the classification prompt. Checks the
    # product name, Product_Type, and scraped description (when present)
    # for an explicit SPF/sunscreen signal.
    _desc_col = "description" if "description" in working_df.columns else None
    has_sunscreen_signal = (
        working_df["product_name_clean"].fillna("").astype(str).str.contains(_SUNSCREEN_SIGNAL_RE, na=False)
        | working_df["Product_Type"].fillna("").astype(str).str.contains(_SUNSCREEN_SIGNAL_RE, na=False)
    )
    if _desc_col:
        has_sunscreen_signal = has_sunscreen_signal | working_df[_desc_col].fillna("").astype(str).str.contains(
            _SUNSCREEN_SIGNAL_RE, na=False
        )
    sunscreen_mismatch = (
        is_valid_product
        & has_sunscreen_signal
        & ~working_df["Sub_category"].fillna("").astype(str).str.strip().str.lower().isin(["face sunscreen", "body sunscreen"])
    )
    # Re-flag rows that were already processed but ended up with a
    # product_name_clean that dropped an SPF/PA rating the raw title
    # explicitly states (see _ensure_spf_pa_suffix()) — e.g. saved as
    # "MizuMi UV Water Serum" when the title says "... SPF50+ PA++++ ...".
    # These already have every NEW_COLUMNS field filled, so they'd never
    # get reprocessed by needs_work_mask otherwise, and they'd keep
    # fragmenting one real SKU into two different product_name_clean
    # values in every downstream Top-10/segment table.
    raw_has_spf = working_df["product_name"].fillna("").astype(str).str.contains(_SPF_PA_EXTRACT_RE, na=False)
    name_missing_spf = ~working_df["product_name_clean"].fillna("").astype(str).str.contains(r'spf\s*\d', case=False, na=False, regex=True)
    spf_name_mismatch = is_valid_product & raw_has_spf & name_missing_spf

    # Re-flag rows that were already processed and saved as a real (non-
    # "Other") product, but whose raw product_name matches a deterministic
    # guardrail as currently written (_FREE_GIFT_KW / _is_multi_sku /
    # _is_vague_set) — e.g. a "... Coming Soon" placeholder listing that was
    # cached with a real-looking name before "Coming Soon" was added to
    # _FREE_GIFT_KW (or while that regex was broken — see 2026-08 fix).
    # Without this, such rows keep their stale wrong value forever, since
    # they already have every NEW_COLUMNS field filled and would never be
    # picked up by needs_work_mask otherwise.
    raw_titles = working_df["product_name"].fillna("").astype(str)
    guardrail_should_reject = raw_titles.apply(
        lambda t: bool(_FREE_GIFT_KW.search(t)) or _is_multi_sku(t) or _is_vague_set(t)
    )
    guardrail_mismatch = is_valid_product & guardrail_should_reject

    needs_work_mask = (
        needs_work_mask | brand_missing | unit_missing | category_mismatch
        | sunscreen_mismatch | spf_name_mismatch | guardrail_mismatch
    )
    todo_indices    = working_df.index[needs_work_mask].tolist()
    total_todo      = len(todo_indices)
    total_rows      = len(working_df)
    already_done    = total_rows - total_todo

    if total_todo == 0:
        print(f"  All {total_rows} rows already extracted. Nothing to do.", flush=True)
        _fixed = _normalize_near_duplicate_names(working_df)
        refreshed = compute_price_per_pieces(working_df, price_col)
        price_changed = not refreshed.equals(working_df["price_per_pieces"])
        if _fixed or price_changed:
            if _fixed:
                print(f"  [DEDUP] Canonicalized {_fixed} near-duplicate name(s) (spacing/casing).", flush=True)
            working_df["price_per_pieces"] = refreshed
            save_file(working_df, out_path)
            print(f"  [SAVED] Updated -> {out_path}", flush=True)
        return out_path

    print(f"  {total_rows} total rows | {already_done} already done | {total_todo} remaining\n", flush=True)

    processed_this_run = 0
    try:
        for idx in todo_indices:
            name = working_df.at[idx, "product_name"]

            # ── Step 1: Clean product name ────────────────────────────────────
            print(f"  [{processed_this_run + 1}/{total_todo}] Cleaning: {str(name)[:60]!r} ...", flush=True)
            row_description = _get_row_description(working_df, idx)
            result = clean_product_data(name, description=row_description)

            working_df.at[idx, "product_name_clean"] = result["product_name_clean"]
            working_df.at[idx, "brand_name"]         = result["brand_name"]
            working_df.at[idx, "product_size"]       = result["product_size"]
            working_df.at[idx, "size_unit"]          = result["size_unit"]
            working_df.at[idx, "product_pieces"]     = result["product_pieces"]

            print(
                f"         → name={result['product_name_clean']!r}  "
                f"brand={result['brand_name']!r}  "
                f"size={result['product_size']!r}  "
                f"unit={result['size_unit']!r}  "
                f"pcs={result['product_pieces']!r}",
                flush=True,
            )

            processed_this_run += 1

            # ── Step 2: Analyze product insights in batches of 5 ─────────────
            if processed_this_run % 5 == 0 or processed_this_run == total_todo:
                batch_start = max(0, processed_this_run - 5)
                batch_slice = todo_indices[batch_start:processed_this_run]
                batch_rows  = [build_insight_batch_row(working_df, row_idx) for row_idx in batch_slice]
                if batch_rows:
                    print(
                        f"\n  ── Analyzing insights for rows "
                        f"{batch_slice[0]}–{batch_slice[-1]} "
                        f"({len(batch_rows)} products) ...",
                        flush=True,
                    )

                    # ── Use case split: rows with real description/ingredient/
                    # spec text ("detailed") vs. rows with nothing but a name
                    # and brand ("name_only"). Each goes through its own
                    # analyze_product_batch() prompt — see that function's
                    # `mode` docstring. Previously every row was sent through
                    # the strict "ground everything in the given text, never
                    # infer" prompt even when almost no text was actually
                    # given (e.g. Konvy rows, or any row where the master
                    # sheet's description/ingredient_pref/other_specs columns
                    # didn't survive the combine step) — which is exactly
                    # what produced blank cells for rows like 649–653 even
                    # though the batch was logged as a "success".
                    detailed_rows  = [r for r in batch_rows if _row_has_detail(r)]
                    name_only_rows = [r for r in batch_rows if not _row_has_detail(r)]
                    print(
                        f"  [DEBUG] {len(detailed_rows)}/{len(batch_rows)} row(s) have real "
                        f"description/ingredient/spec text -> DETAILED analysis; "
                        f"{len(name_only_rows)}/{len(batch_rows)} have none -> "
                        f"NAME-ONLY analysis (inferred from product name/brand).",
                        flush=True,
                    )

                    insights: List[dict] = []
                    if detailed_rows:
                        insights += analyze_product_batch(detailed_rows, max_retries=3, mode="detailed")
                    if name_only_rows:
                        insights += analyze_product_batch(name_only_rows, max_retries=3, mode="name_only")

                    # ── Debug check: analyze_product_batch() only retries a row when
                    # the LLM drops its row_idx entirely. If the LLM instead echoes
                    # row_idx back but returns "" for every other field (e.g. a thin
                    # title with no description/ingredients to work from), that row
                    # is silently accepted as a "success" and written to the sheet
                    # as blank cells. Flag that here so it shows up in the console
                    # instead of only being discoverable later by inspecting the file.
                    returned_ids = {int(item["row_idx"]) for item in insights}
                    dropped_ids  = [i for i in batch_slice if i not in returned_ids]
                    if dropped_ids:
                        print(
                            f"  [DEBUG] Rows {dropped_ids} never came back from "
                            f"analyze_product_batch() at all (dropped after retries) "
                            f"— left as whatever was already in the sheet.",
                            flush=True,
                        )

                    for item in insights:
                        rid = int(item["row_idx"])
                        for col in NEW_COLUMNS:
                            working_df.at[rid, col] = item.get(col, "")

                        empty_required = [c for c in REQUIRED_COLUMNS if not str(item.get(c, "")).strip()]
                        if empty_required:
                            print(
                                f"  [DEBUG] Row {rid}: analyze_product_batch() reported "
                                f"success but returned EMPTY for REQUIRED fields "
                                f"{empty_required} "
                                f"(name={working_df.at[rid, 'product_name_clean']!r}) "
                                f"— cells will be blank.",
                                flush=True,
                            )
                        # FDA_Noti being empty is expected/normal (only ever filled when
                        # a real registration number is explicitly present) and is
                        # intentionally NOT flagged here — see OPTIONAL_COLUMNS above.

                    print(f"  Insights done for {len(insights)} rows.\n", flush=True)

            # ── Step 3: Checkpoint save every 10 rows ─────────────────────────
            if processed_this_run % 10 == 0 or processed_this_run == total_todo:
                _fixed = _normalize_near_duplicate_names(working_df)
                if _fixed:
                    print(f"  [DEDUP] Canonicalized {_fixed} near-duplicate name(s) (spacing/casing).", flush=True)
                working_df["price_per_pieces"] = compute_price_per_pieces(working_df, price_col)
                save_file(working_df, out_path)
                pct = processed_this_run / total_todo * 100
                print(
                    f"  [SAVED] {processed_this_run}/{total_todo} ({pct:.1f}%) -> {out_path}\n",
                    flush=True,
                )

            _limiter.wait()

    except KeyboardInterrupt:
        print("\n  Interrupted — saving progress …", flush=True)
        _fixed = _normalize_near_duplicate_names(working_df)
        if _fixed:
            print(f"  [DEDUP] Canonicalized {_fixed} near-duplicate name(s) (spacing/casing).", flush=True)
        working_df["price_per_pieces"] = compute_price_per_pieces(working_df, price_col)
        save_file(working_df, out_path)
        print(f"  Saved: {out_path}", flush=True)
        print_category_rejection_summary()
        raise

    _fixed = _normalize_near_duplicate_names(working_df)
    if _fixed:
        print(f"  [DEDUP] Canonicalized {_fixed} near-duplicate name(s) (spacing/casing).", flush=True)
    working_df["price_per_pieces"] = compute_price_per_pieces(working_df, price_col)
    save_file(working_df, out_path)
    print(f"\n  ✓ All rows done. Saved: {out_path}", flush=True)
    print_category_rejection_summary()
    return out_path

# ── Omnichannel Combiner ──────────────────────────────────────────────────────

# Final column order required in the combined Omnichannel master file.
MASTER_COLUMNS = [
    "product_name",
    "brand_name",
    "product_size",
    "sold_count",
    "product_url",
    "image_url",
    "sales_values",
    "source_platform",
    "collected_at",
    "Industry",
    "Category",
    "Sub_category",
    "Segment",
    "Product_Type",
    "Key_Benefits",
    "Primary_Use_Case",
    "Texture_Finish",
    "Target_Users",
    "Ingredient_Functions",
    "Performance_Claims",
    "Additional_Attributes",
    "Product_Insights",
    "product_segment",
    "product_name_clean",
    "product_pieces",
    "size_unit",
    "product_size_unit",
    "product_price",
    "price_per_pieces",
    "FDA_Noti",
    # ── Raw detail-page fields, carried through so analyze_product_batch()
    # can actually ground its analysis in real scraped text instead of only
    # ever seeing product_name + brand_name. Previously these were scraped
    # by every platform (see cloak_shopee_AI_bot.py / cloak_lazada.py /
    # cloak_watsons.py / cloak_konvy.py) but silently dropped here because
    # MASTER_COLUMN_ALIASES had no entry for them — so every row, on every
    # platform, reached the AI-insight step with these fields blank
    # regardless of whether the scraper actually captured a description.
    "description",
    "ingredient_pref",
    "other_specs",
    "stock_status",
    "location",
]

# Case-insensitive alias lists: target master column -> possible source column
# names across Lazada / Shopee / Watsons / Konvy exports.
MASTER_COLUMN_ALIASES = {
    "product_name":           ["product_name"],
    "brand_name":              ["brand_name", "brand"],
    "product_size":            ["product_size"],
    "sold_count":               ["sold_count", "sold", "qty_sold", "quantity_sold", "units_sold"],
    "product_url":             ["product_url"],
    "image_url":               ["image_url", "main_image"],
    "sales_values":            ["sales_values"],
    "source_platform":         ["source_platform", "source"],
    "collected_at":            ["collected_at"],
    "Industry":                ["industry", "main_category"],
    # Bug fix: "Category" used to also accept a "sub_category" alias as a
    # fallback, and "Sub_category" used to look for "sub_category_l3" /
    # "group_category" — column names that don't exist in ANY platform
    # export (clean_name.py's own NEW_COLUMNS writes this field as
    # "Sub_category", i.e. "sub_category" once lowercased). That meant
    # _lookup() could never find a match for the Sub_category target, so
    # every row on every platform came out of "Combine Platforms" with
    # Sub_category blank — even when the source file had it fully
    # populated (confirmed: 0/83 blank in watsons_brand..._extracted.xlsx,
    # 650/650 blank in the resulting Omnichannel_Product_Master.xlsx).
    "Category":                ["category"],
    "Sub_category":            ["sub_category"],
    "Segment":                 ["segment", "leaf_category"],
    # ── Raw detail-page text (see MASTER_COLUMNS comment above for why this
    # matters). Aliases cover every platform's actual scraped column name:
    #   Shopee  (cloak_shopee_AI_bot.py) -> "Description", "Ingredient Preference",
    #           "Other", "Discount stock" / "Other Stock", "Ships From"
    #   Lazada  (cloak_lazada.py)        -> "description", "all_specs"
    #   Watsons (cloak_watsons.py)       -> "product_content", "ingredients"
    #   Konvy   (cloak_konvy.py)         -> "other_attributes", "stock"
    #           (Konvy never scrapes a description/ingredient list at all —
    #           that's expected, not a bug; these rows legitimately fall
    #           into the "name-only" analysis use case below.)
    "description":             ["description", "product_content", "product description"],
    "ingredient_pref":         ["ingredient preference", "ingredients", "ingredient_pref", "ingredient"],
    "other_specs":             ["all_specs", "other", "other_specs", "other_attributes"],
    "stock_status":            ["stock", "discount stock", "other stock", "stock_status"],
    "location":                ["ships from", "location"],
    "Product_Type":            ["product_type"],
    "Key_Benefits":            ["key_benefits"],
    "Primary_Use_Case":        ["primary_use_case"],
    "Texture_Finish":          ["texture_finish"],
    "Target_Users":            ["target_users"],
    "Ingredient_Functions":    ["ingredient_functions"],
    "Performance_Claims":      ["performance_claims"],
    "Additional_Attributes":   ["additional_attributes"],
    "Product_Insights":        ["product_insights"],
    "product_segment":         ["product_segment"],
    "product_name_clean":      ["product_name_clean"],
    "product_pieces":          ["product_pieces"],
    "size_unit":               ["size_unit"],
    "price_per_pieces":        ["price_per_pieces"],
    "FDA_Noti":                ["fda_noti"],
}

# Preferred order for locating the *current selling price* per platform.
MASTER_PRICE_ALIASES = [
    "discount_price", "sale_price_thb", "sale_price", "price",
    "selling_price", "unit_price", "original_price_thb", "original_price",
]


def _lookup(df: pd.DataFrame, row_idx, aliases: List[str], lower_cols: dict):
    """Return the first non-empty value found for any alias, else ""."""
    for alias in aliases:
        col = lower_cols.get(alias)
        if col is None:
            continue
        val = df.at[row_idx, col]
        if pd.notna(val) and str(val).strip().lower() not in ("", "nan", "none"):
            return val
    return ""


def _size_unit(size_str) -> str:
    """Extract the unit portion of a size string, e.g. '180ml' -> 'ml',
    '30Capsules' -> 'Capsules', '14x2g' -> 'g' (unit trails the final number)."""
    if not size_str or str(size_str).strip().lower() in ("", "nan", "none"):
        return ""
    m = re.search(r"[\d.,]+\s*([a-zA-Zก-๙]+)\s*$", str(size_str).strip())
    return m.group(1) if m else ""


def _extract_fda_from_raw(val) -> str:
    """Deterministic (non-AI) extraction of an explicit FDA/license number
    from known raw columns. Returns '' if nothing explicit is found —
    never fabricates a value."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    if s.startswith("{"):  # e.g. Lazada/Shopee's qualification_info JSON blob
        try:
            obj = json.loads(s)
        except Exception:
            return ""

        # Pass 1: keys that hold the actual number/code itself (e.g.
        # "License Code", "รหัสใบอนุญาต"). Checked first and explicitly
        # skip any key containing "type" — a key like "License Type" also
        # matches the substring "license" but its value is a category
        # label (e.g. "TH_FDA_Advertising" / "TH_MANUFACTURER_NAME"), not
        # a number. Matching on "license" alone used to hit "License Type"
        # first (dict insertion order) and return that label instead of
        # the real code sitting in the very next key.
        for k, v in obj.items():
            kl = k.lower()
            if "type" in kl:
                continue
            if ("รหัส" in k) or ("code" in kl) or ("number" in kl) or ("no." in kl):
                v = str(v).strip()
                if v and v.lower() not in ("", "nan", "none"):
                    return v

        # Pass 2: fall back to any remaining "license"-ish key, for
        # sources that use a single flat field with no separate type/code
        # split.
        for k, v in obj.items():
            if "type" in k.lower():
                continue
            if ("รหัส" in k) or ("license" in k.lower()):
                v = str(v).strip()
                if v and v.lower() not in ("", "nan", "none"):
                    return v
        return ""
    return s


def _identify_platform(filename: str) -> str:
    lower_name = filename.lower()
    if "shopee" in lower_name: return "Shopee"
    if "lazada" in lower_name: return "Lazada"
    if "watsons" in lower_name: return "Watsons"
    if "konvy" in lower_name: return "Konvy"
    return "Other"


# Review files (Shopee/Lazada/Watsons/Konvy all export the same
# COMMENT_OUTPUT_COLS schema — comment_date/option/comment/product_url/
# product_name/rating_star/source/collected_at) are a completely different
# shape from product files and must NOT be run through the product-combine
# logic above (which would silently discard comment/rating_star and treat
# every review as a separate "product").
REVIEW_MASTER_COLUMNS = [
    "source_platform", "product_name", "product_url", "comment_date",
    "rating_star", "option", "comment", "collected_at",
]
REVIEW_COLUMN_ALIASES = {
    "source_platform": ["source_platform", "source"],
    "product_name":    ["product_name"],
    "product_url":     ["product_url"],
    "comment_date":    ["comment_date", "review_date", "date"],
    "rating_star":     ["rating_star", "rating", "star", "stars"],
    "option":          ["option", "variation", "variant"],
    "comment":         ["comment", "review_text", "review_comment", "content"],
    "collected_at":    ["collected_at"],
}


def _is_review_file(df: pd.DataFrame) -> bool:
    """A file is a review export (not a product export) if it carries
    review-only columns like 'comment' or 'rating_star' — product files
    never have these, even the richest detail-merged ones."""
    cols = {str(c).strip().lower() for c in df.columns}
    return bool(cols & {"comment", "rating_star", "comment_date"})


def combine_extracted_files(file_paths: List[str], sheet_map: Optional[dict] = None) -> Optional[str]:
    """
    Merges multiple platform files into a single row-level Omnichannel master sheet.
    If 'product_name_clean' is missing, it automatically falls back to cleaning 
    the product data on the fly or using 'product_name'.

    Product files (basic listing, or listing merged with product-detail) and
    review files are auto-detected and routed separately: product files build
    'Omnichannel_Product_Master.xlsx' (as before); review files build a
    separate 'Omnichannel_Reviews_Master.xlsx' via a straight column-matched
    row-stack, since a review row can't be folded into a product-schema row.

    sheet_map: optional {file_path: sheet_name} overrides for individual
    input files that have a specific sheet to read (e.g. from a user
    prompt). Files not present in sheet_map fall back to auto-detection.
    """
    sheet_map = sheet_map or {}

    review_paths: List[str] = []
    product_paths: List[str] = []
    for path in file_paths:
        p = Path(path)
        if not p.exists():
            print(f"  [!] File not found: {p}", flush=True)
            continue
        try:
            df_peek = read_file(path, sheet_name=sheet_map.get(path))
        except Exception as e:
            print(f"  [!] Could not read {p.name}: {e}", flush=True)
            continue
        if _is_review_file(df_peek):
            review_paths.append(path)
        else:
            product_paths.append(path)

    product_out = _combine_product_files(product_paths, sheet_map=sheet_map) if product_paths else None
    review_out = _combine_review_files(review_paths, sheet_map=sheet_map) if review_paths else None

    if review_out and not product_out:
        return review_out
    return product_out


def _combine_review_files(file_paths: List[str], sheet_map: Optional[dict] = None) -> Optional[str]:
    """Row-stack review exports from all platforms, matching columns by
    name/alias (case-insensitive) rather than merging/joining them."""
    sheet_map = sheet_map or {}
    all_rows: List[dict] = []

    for path in file_paths:
        p = Path(path)
        try:
            df = read_file(path, sheet_name=sheet_map.get(path))
        except Exception as e:
            print(f"  [!] Could not read {p.name}: {e}", flush=True)
            continue

        lower_cols = _build_lower_cols(df)
        platform_name = _identify_platform(p.name)
        rows_kept = 0

        for idx in df.index:
            row_out = {}
            for target, aliases in REVIEW_COLUMN_ALIASES.items():
                row_out[target] = _lookup(df, idx, aliases, lower_cols)
            if not row_out["source_platform"]:
                row_out["source_platform"] = platform_name
            all_rows.append(row_out)
            rows_kept += 1

        print(f"  [{platform_name}] {p.name}: {rows_kept} review rows kept.", flush=True)

    if not all_rows:
        print("  [!] No valid review data found to merge.", flush=True)
        return None

    reviews_df = pd.DataFrame(all_rows, columns=REVIEW_MASTER_COLUMNS)
    reviews_df = reviews_df.drop_duplicates(
        subset=["product_url", "comment_date", "comment"], keep="first"
    ).sort_values(by=["source_platform", "product_name"], na_position="last").reset_index(drop=True)

    out_dir = Path(file_paths[0]).parent
    out_file = str(out_dir / "Omnichannel_Reviews_Master.xlsx")
    save_file(reviews_df, out_file)
    print(f"  ✓ {len(reviews_df)} total review rows written to: {out_file}", flush=True)
    return out_file


def _combine_product_files(file_paths: List[str], sheet_map: Optional[dict] = None) -> Optional[str]:
    """
    Merges multiple platform product files into a single row-level
    Omnichannel product master sheet. If 'product_name_clean' is missing,
    it automatically falls back to cleaning the product data on the fly or
    using 'product_name'.
    """
    sheet_map = sheet_map or {}
    all_rows: List[dict] = []

    for path in file_paths:
        p = Path(path)
        if not p.exists():
            print(f"  [!] File not found: {p}", flush=True)
            continue

        try:
            df = read_file(path, sheet_name=sheet_map.get(path))
        except Exception as e:
            print(f"  [!] Could not read {p.name}: {e}", flush=True)
            continue

        # Fallback / Auto-fix: If 'product_name_clean' is missing, create it from 'product_name'
        if "product_name_clean" not in df.columns:
            if "product_name" in df.columns:
                print(f"  [!] Missing 'product_name_clean' in {p.name}. Automatically extracting clean names on the fly...", flush=True)
                # Apply quick extraction for missing names
                cleaned_names = []
                brand_names = []
                for idx in df.index:
                    name = df.at[idx, "product_name"]
                    row_description = _get_row_description(df, idx)
                    res = clean_product_data(str(name), description=row_description)
                    cleaned_names.append(res["product_name_clean"])
                    brand_names.append(res["brand_name"])
                df["product_name_clean"] = cleaned_names
                # Bug fix: previously this only ran `if "brand_name" not in
                # df.columns`, so any file that already HAD a brand_name
                # column (even blank on Shopee, or occasionally wrong —
                # mislabeled at the source/seller side) kept that raw value
                # untouched and silently discarded the brand we just
                # extracted from the title. Now the freshly extracted brand
                # is used whenever it's non-empty, since it comes straight
                # from the title we just cleaned; the raw column is only
                # kept as a last-resort fallback when extraction itself
                # came up blank.
                if "brand_name" in df.columns:
                    existing_brand = df["brand_name"].fillna("").astype(str).str.strip()
                    df["brand_name"] = [
                        new if new else old
                        for new, old in zip(brand_names, existing_brand)
                    ]
                else:
                    df["brand_name"] = brand_names
            else:
                print(f"  [!] Skipping {p.name}: Missing both 'product_name_clean' and 'product_name'.", flush=True)
                continue

        lower_cols = _build_lower_cols(df)
        platform_name = _identify_platform(p.name)
        rows_kept = 0

        for idx in df.index:
            name_clean = str(df.at[idx, "product_name_clean"]).strip()
            if name_clean.lower() in ("other", "nan", "", "none"):
                # Bug fix: this used to fall back to the raw, uncleaned
                # product_name (Thai text, expiry-date tags, [Set Duo]
                # markers and all) whenever the clean name was "Other" or
                # blank. That defeated the whole point of the "Other"
                # classification — bundle/vague-set rows ended up with
                # unreadable, ungroupable garbage in product_name_clean
                # instead of a clean "Other" tag. Keep the row (so we don't
                # lose data) but tag it "Other" rather than leaking the raw
                # title in. Only skip the row entirely if there's no
                # product_name at all to fall back on.
                prod_col = lower_cols.get("product_name")
                if not (prod_col and pd.notna(df.at[idx, prod_col])):
                    continue
                name_clean = "Other"

            row_out = {}
            for target, aliases in MASTER_COLUMN_ALIASES.items():
                row_out[target] = _lookup(df, idx, aliases, lower_cols)

            # Fold in any platform-native structured attribute columns that
            # don't have a fixed alias to match against — e.g. Lazada's ~40
            # native PDP fields (Skin Type, SPF, Skin Concerns, Makeup
            # Benefits, ...). Without this, that data only survives when a
            # platform file is fed straight into process_file(); going
            # through "Combine Platforms" first would otherwise drop it.
            extra_specs = _collect_extra_specs(df, idx)
            if extra_specs:
                existing = _meaningful(row_out.get("other_specs", ""))
                row_out["other_specs"] = f"{existing} | {extra_specs}" if existing else extra_specs

            if not row_out["source_platform"]:
                row_out["source_platform"] = platform_name
                
            # Ensure product_name_clean is populated even if it fell back
            row_out["product_name_clean"] = name_clean

            # ── product_price: current selling price, platform-aware ──────
            price_val = _lookup(df, idx, MASTER_PRICE_ALIASES, lower_cols)
            row_out["product_price"] = price_val

            # ── sales_values fallback: price * sold_count if not provided ──
            if not row_out["sales_values"]:
                try:
                    price_num = float(re.sub(r"[^\d.]", "", str(price_val))) if price_val else None
                    sold_num = float(re.sub(r"[^\d.]", "", str(row_out["sold_count"]))) if row_out["sold_count"] else None
                    if price_num is not None and sold_num is not None:
                        row_out["sales_values"] = str(round(price_num * sold_num, 2))
                except Exception:
                    pass

            # ── product_size_unit: prefer the LLM-provided 'size_unit' field,
            #    fall back to a regex-derived unit from product_size ──────────
            explicit_unit = str(row_out.get("size_unit") or "").strip()
            row_out["product_size_unit"] = explicit_unit if explicit_unit else _size_unit(row_out["product_size"])

            # ── price_per_pieces fallback: product_price / product_pieces ──
            if not row_out["price_per_pieces"]:
                try:
                    price_num = float(re.sub(r"[^\d.]", "", str(price_val))) if price_val else None
                    pieces_num = float(re.sub(r"[^\d.]", "", str(row_out["product_pieces"]))) if row_out["product_pieces"] else None
                    if price_num is not None and pieces_num and pieces_num > 0:
                        row_out["price_per_pieces"] = f"{price_num / pieces_num:.2f}"
                except Exception:
                    pass

            # ── FDA_Noti: keep AI-identified value if present ───────────────
            fda_val = row_out.get("FDA_Noti", "")
            if not fda_val or str(fda_val).strip().lower() in ("", "nan", "none"):
                fda_val = ""
                for alias in FDA_RAW_COLUMN_ALIASES:
                    col = lower_cols.get(alias)
                    if col is not None:
                        cand = _extract_fda_from_raw(df.at[idx, col])
                        if cand:
                            fda_val = cand
                            break
            
            if fda_val and not re.search(r"\d", str(fda_val)):
                fda_val = ""
            row_out["FDA_Noti"] = fda_val

            # FIX: don't let a blank FDA_Noti hide an FDA_License_No that
            # was already confirmed against the real registry in an
            # earlier run — see _backfill_fda_noti_from_license() above.
            _backfill_fda_noti_from_license(row_out)

            all_rows.append(row_out)
            rows_kept += 1

        print(f"  [{platform_name}] {p.name}: {rows_kept} product rows kept.", flush=True)

    if not all_rows:
        print("  [!] No valid data found to merge.", flush=True)
        return None

    print("  Consolidating products across platforms...", flush=True)
    master_df = pd.DataFrame(all_rows, columns=MASTER_COLUMNS)
    master_df = master_df.sort_values(
        by=["product_name_clean", "source_platform"], na_position="last"
    ).reset_index(drop=True)

    # Save to the directory of the first file in the list
    out_dir = Path(file_paths[0]).parent
    out_file = str(out_dir / "Omnichannel_Product_Master.xlsx")

    save_file(master_df, out_file)
    print(f"  ✓ {len(master_df)} total rows written across {len(MASTER_COLUMNS)} columns.", flush=True)
    return out_file

# ── FDA Notification Lookup (based on search_fda.py) ────────────────────────
# Given a file that already has an 'FDA_Noti' column (produced by
# process_file / combine_extracted_files), look each notification number up
# against the Thai FDA cosmetic registry:
#   1) api.oryor.com/productSerial/search  — fast JSON search API
#   2) cosmetica.fda.moph.go.th DetailNotify page — scraped via
#      undetected_chromedriver for the authoritative status/dates/company.
#
# undetected_chromedriver / selenium / bs4 are only imported lazily inside
# these functions so the rest of clean_name.py keeps working even if those
# optional packages aren't installed.

FDA_SEARCH_URL = "https://api.oryor.com/productSerial/search"
FDA_SEARCH_HEADERS = {
    "accept": "application/json, text/plain, */*",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "x-authorization": "keeneye",
}

# How many times to retry a single FDA_Noti lookup (API call + detail page)
# before giving up and recording an error for that number.
FDA_MAX_RETRIES = 2

# ── Persistent cross-run cache ───────────────────────────────────────────────
# search_fda_batch() already dedupes *within* one call (search_groups /
# unique_search_nos below), but that dedup is thrown away the moment the
# process exits — re-running menu 6 on a new file that happens to share
# some FDA_Noti numbers with a previous run (very common: the same SKU
# listed on multiple platforms, or a re-run after an interruption) used to
# re-search every one of them from scratch, including the slow Selenium
# detail-page scrape. This persists successful/definitive lookups to disk
# so any number already looked up — in this run, a past run, or via
# fda_search_agent.py's own cache (same file, same key: the dash-stripped
# search string) — is loaded from cache and never re-searched.
FDA_CACHE_DIR = os.path.join("workspace", "memory", "fda_search_cache")
FDA_CACHE_FILE = os.path.join(FDA_CACHE_DIR, "fda_results_cache.json")


def _load_fda_cache() -> dict:
    if not os.path.exists(FDA_CACHE_FILE):
        return {}
    try:
        with open(FDA_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_fda_cache(cache: dict) -> None:
    os.makedirs(FDA_CACHE_DIR, exist_ok=True)
    with open(FDA_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _is_transient_fda_error(row_result: dict) -> bool:
    """True if row_result represents a one-off failure (network hiccup,
    Chrome got blocked/showed a popup, page didn't render in time) rather
    than a real, repeatable outcome. Transient failures are NOT written to
    the cache, so the number gets a fresh attempt on the next run instead
    of permanently caching a fluke error. Everything else — a genuine
    match, a confirmed "no match", or a definitive "not a cosmetics
    registration" notice — is deterministic and safe to cache."""
    if row_result.get("FDA_Api_Error"):
        return True
    search_err = str(row_result.get("FDA_Search_Error") or "")
    return search_err.startswith("Blocked, popup, or empty page:") or (
        search_err == "Detail page loaded but no recognizable fields were found."
    )


def _fda_requests_session():
    """A requests.Session with retry/backoff baked in, so a slow or briefly
    unavailable api.oryor.com doesn't kill the whole batch on one timeout."""
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry = Retry(
        total=3,
        backoff_factor=1.5,          # 0s, 1.5s, 3s, 6s between attempts
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _is_dead_session_error(exc: Exception) -> bool:
    """True if the exception means the Chrome/webdriver session itself died
    (crashed, closed, or was killed) — as opposed to a normal page-load
    failure — and so the driver must be recreated rather than just retried."""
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

# NOTE: THAI_MONTHS / _parse_fda_date are defined once, further below
# (right before parse_fda_html_to_json) — that's the single active
# definition used at runtime.


# Labels as they appear in the DetailNotify page's *official English panel*
# -> our output column. Preferred source for these: it's the FDA's own
# translation, including Gregorian (not Buddhist-calendar) dates. Lists
# allow for label wording that may vary by notification type (e.g.
# contract-manufactured vs. self-manufactured vs. imported products).
#
# FDA_Company_Name now prefers English too (previously forced to Thai).
# The site's English panel calls this "Name of the Contract Manufacturer"
# for domestically contract-manufactured products; other notification
# types phrase it slightly differently, so several variants are listed —
# add more here if a page turns up with different wording. Falls back to
# the Thai "ชื่อผู้ประกอบการ" only if none of these are present.
FDA_ENGLISH_LABELS = {
    "FDA_Status":        ["Cosmetic notification status"],
    "FDA_License_No":    ["Notification Number"],
    "FDA_Notify_Type":   ["Notification Type"],
    "FDA_Approve_Date":  ["Issued on"],
    "FDA_Expire_Date":   ["Valid until"],
    "FDA_Company_Name":  [
        "Name of the Contract Manufacturer",
        "Name of the Manufacturer",
        "Name of Manufacturer",
        "Name and address of the foreign manufacturer",
    ],
}
# Every output column's Thai-panel label — now purely a fallback for when
# the English panel doesn't have a value for that column on a given
# product (e.g. an older notification whose English translation was never
# filled in).
FDA_THAI_LABELS = {
    "FDA_Status":       ["สถานะใบรับจดแจ้ง"],
    "FDA_License_No":   ["เลขที่ใบรับจดแจ้ง"],
    "FDA_Notify_Type":  ["ประเภทการจดแจ้ง"],
    "FDA_Approve_Date": ["วันที่อนุญาต"],
    "FDA_Expire_Date":  ["วันที่หมดอายุ"],
    "FDA_Company_Name": ["ชื่อผู้ประกอบการ"],
}
FDA_OUTPUT_COLUMNS = list(FDA_THAI_LABELS.keys()) + [
    "FDA_Detail_URL",
    "FDA_Api_Error",
    "FDA_Search_Error",
]


def _is_cosmetic_category(typepro) -> bool:
    """The Oryor search API covers every FDA-regulated category (food,
    drugs, medical devices, cosmetics, ...), but the DetailNotify page we
    scrape only exists for the cosmetics registry. Only scrape it when the
    matched product actually is a cosmetic — otherwise the page loads with
    every field legitimately blank, and blindly pairing label -> next label
    produces garbage."""
    return "เครื่องสำอาง" in str(typepro or "")


# --- English output formatting -------------------------------------------
# The registry itself only speaks Thai, so every FDA_Status / FDA_Notify_Type
# value that comes back from either the Oryor API or the Cosmetica portal is
# translated here before it's written to the output file. Company names are
# deliberately left in Thai — they're legal entity names as registered with
# the government, and translating/transliterating them risks no longer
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
    """Turn a raw Thai status into one clean English word/phrase.

    Handles:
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
        "status" (e.g. status showing as '27 กุมภาพันธ์ 2569').
    """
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
    term found inside it (handles e.g. 'อาหาร (สบ.5/สบ.7)' as one unit before
    falling back to substring replacement for anything else)."""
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
    (license numbers, dates, company names, URLs) untouched."""
    row = dict(row)
    if row.get("FDA_Status"):
        row["FDA_Status"] = _translate_fda_status(row["FDA_Status"])
    if row.get("FDA_Notify_Type"):
        row["FDA_Notify_Type"] = _translate_fda_category(row["FDA_Notify_Type"])
    if row.get("FDA_Search_Error"):
        row["FDA_Search_Error"] = _translate_fda_category(row["FDA_Search_Error"])
    return row


def _normalize_oryor_item(item: dict) -> dict:
    """Map the Oryor productSerial search result onto our FDA_OUTPUT_COLUMNS
    schema. Used as-is for non-cosmetic categories (food, drugs, etc.) where
    there is no detail portal to scrape, and as a fallback for cosmetics
    before the (more authoritative) scraped fields overwrite it."""
    out: dict = {}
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


def _norm_label(s: str) -> str:
    """Collapse whitespace and drop a trailing ':' so 'ประเภทการจดแจ้ง :' and
    'ประเภทการจดแจ้ง:' (both appear on the page) normalize to the same key,
    and 'Name of  the Contract Manufacturer' (double space in the markup)
    matches 'Name of the Contract Manufacturer'."""
    s = re.sub(r"\s*:\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_fda_panel(panel_soup) -> dict:
    """One label -> value dict for a single detail panel, read straight off
    the page's real DOM structure: every field is a <div class="row"> with
    a <div class="col-4 ... fw-bold"> label and a <div class="col"> value —
    either plain text, a status pill (<span class="status">), or a list of
    variant lines (<div class="ms-2"> per item)."""
    fields: dict = {}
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
                if variant_lines
                else value_el.get_text(strip=True)
            )
        fields[label] = value
    return fields


def _split_thai_english_panels(soup) -> tuple:
    """The DetailNotify page renders two side-by-side panels for every
    product — a Thai one and the FDA's own official English translation
    (same regno, same data, translated labels *and* values, with Gregorian
    dates on the English side). Split them by content (mostly-ASCII labels
    = English) rather than by position, so this keeps working even if the
    page's panel order ever changes."""
    panels = soup.select("div.card > div.row > div[class*='col-md-6']")
    english_fields: dict = {}
    thai_fields: dict = {}
    for panel in panels:
        fields = _extract_fda_panel(panel)
        if not fields:
            continue
        ascii_ratio = sum(k.isascii() for k in fields) / len(fields)
        if ascii_ratio > 0.5:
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


def parse_fda_html_to_json(html_content: str) -> dict:
    """Parse a rendered DetailNotify page straight into the FDA_OUTPUT_COLUMNS
    schema. Every field — including company name — prefers the page's own
    official English panel, falling back to Thai only when English is
    missing a value for that product; dates are normalized to
    'YYYY-MM-DD'."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_content, "html.parser")
    english_fields, thai_fields = _split_thai_english_panels(soup)

    out: dict = {}
    for col in FDA_THAI_LABELS:
        eng_labels = FDA_ENGLISH_LABELS.get(col)
        val = _first_present(english_fields, eng_labels) if eng_labels else None
        if val is None:
            val = _first_present(thai_fields, FDA_THAI_LABELS[col])
        if val is not None:
            out[col] = val

    for date_col in ("FDA_Approve_Date", "FDA_Expire_Date"):
        if date_col in out:
            out[date_col] = _parse_fda_date(out[date_col])

    return out


def _get_fda_detail(driver, regnos: str, wait_seconds: int = 3) -> dict:
    """Load one DetailNotify page in an already-open browser session and
    return the parsed, English-first fields. Never raises — failures come
    back as a populated 'FDA_Search_Error' instead.

    wait_seconds is only a brief settle time before polling starts (default
    3s — just long enough for the page to begin navigating / any redirect
    to kick in). The real wait happens in WebDriverWait below, which polls
    every 0.5s and returns the instant the content is ready — so a fast
    page comes back in ~1-4s total instead of always eating a fixed 15s,
    while a slow page or manual CAPTCHA solve still gets up to 30s."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    detail_url = (
        f"https://cosmetica.fda.moph.go.th/CMT_SEARCH_FRONT_NEW/DetailNotify"
        f"?regnos={regnos}&checkpage=2"
    )
    try:
        driver.get(detail_url)
        time.sleep(wait_seconds)  # brief settle time, not the real wait

        try:
            alert = driver.switch_to.alert
            alert.accept()
            time.sleep(1)
        except Exception:
            pass  # no popup, which is the normal case

        WebDriverWait(driver, 30).until(
            EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'สถานะใบรับจดแจ้ง')]"))
        )

        out = parse_fda_html_to_json(driver.page_source)
        out["FDA_Detail_URL"] = detail_url
        out["FDA_Search_Error"] = "" if out else "Detail page loaded but no recognizable fields were found."
        return out

    except Exception as e:
        return {"FDA_Detail_URL": detail_url, "FDA_Search_Error": f"Blocked, popup, or empty page: {e}"}


def search_fda_batch(fda_nos, headless: bool = False, wait_seconds: int = 3, use_cache: bool = True) -> dict:
    """
    Look up a list (or a single string) of Thai FDA notification numbers.
    Covers every FDA-regulated category the Oryor API returns (cosmetics,
    food/supplements, drugs, medical devices, ...), not just cosmetics.

    Deduplicates first, then for each unique number:
      - checks the persistent cache (FDA_CACHE_FILE) first — a number
        already looked up successfully in this run, a previous run, or via
        fda_search_agent.py is loaded straight from disk and never
        re-searched, skipping both the API call and the (slow) Selenium
        detail-page scrape entirely. Disable with use_cache=False to force
        a fresh lookup for every number.
      - strips any '-' from it before searching — the registry's own
        search API and detail portal expect the plain digit string (e.g.
        '1140074650003'), not the dashed display format some source files
        already use (e.g. '11-4-00746-5-0003'); searching with the dashes
        left in returns no match at all
      - hits the Oryor productSerial search API for a quick JSON match
        (with retry/backoff so a slow response doesn't drop the number),
        and uses it to populate FDA_Status / FDA_License_No /
        FDA_Notify_Type / FDA_Company_Name directly
      - if (and only if) the match is actually a cosmetics registration,
        additionally scrapes the Cosmetica DetailNotify page for the more
        authoritative status/dates — that page has no data for other
        categories, so scraping it for them just produces label-to-label
        garbage instead of real values. The detail page load is a brief
        settle time (wait_seconds, default 3s) followed by a smart poll
        (up to 30s) that returns as soon as the content is ready, instead
        of always blocking for a fixed duration — a normally-loading page
        now comes back in a few seconds instead of a mandatory 15s+
        (recreating the browser session automatically if Chrome crashes
        or the anti-bot check kills the session mid-batch)
      - a successful/definitive result (match, confirmed no-match, or a
        confirmed "not a cosmetics registration" notice) is written back
        to the cache immediately, so an interrupted run resumes with
        everything already found still cached. A one-off failure (network
        hiccup, Chrome got blocked mid-scrape) is deliberately NOT cached,
        so it gets a fresh attempt next time instead of a stale error.

    Returns {fda_no: {...merged Oryor + DetailNotify fields...}}, keyed by
    the *original* (un-stripped) value so callers can look results up by
    whatever was actually in the source file.
    Never fabricates data — a number that can't be found just gets an
    'FDA_Search_Error' / 'FDA_Api_Error' explanation instead of blank guesses.
    """
    import undetected_chromedriver as uc

    # Known undetected_chromedriver bug on Windows: its __del__ tries to
    # quit() an already-closed process handle during garbage collection,
    # raising "OSError: WinError 6 The handle is invalid". We always quit()
    # explicitly ourselves below, so disable the double-quit in __del__.
    uc.Chrome.__del__ = lambda self: None

    # Accept a single string as a convenience — without this, a bare string
    # gets iterated character-by-character (['1','1','4','0',...]) instead
    # of being treated as one notification number.
    if isinstance(fda_nos, str):
        fda_nos = [fda_nos]

    raw_values = sorted({
        str(x).strip() for x in fda_nos
        if str(x).strip() and str(x).strip().lower() not in ("nan", "none")
    })
    results: dict = {}
    if not raw_values:
        print("  No FDA_Noti values to search.", flush=True)
        return results

    # A real FDA/registration number always has digits in it. Values with
    # none (e.g. a stray "Other" that leaked in from upstream extraction)
    # aren't a notification number at all — flag them and skip searching
    # rather than wasting an API/browser call on obvious junk.
    searchable_values = []
    for raw in raw_values:
        if re.search(r"\d", raw):
            searchable_values.append(raw)
        else:
            results[raw] = {
                "FDA_Search_Error": f"'{raw}' does not look like an FDA notification number (no digits) — skipped."
            }
    if not searchable_values:
        print("  No valid-looking FDA_Noti values to search.", flush=True)
        return results

    # Group original values by their dash-stripped search form, so
    # '11-4-00746-5-0003' and '1140074650003' (if both appear in the source
    # file) are only actually searched once.
    search_groups: dict = {}
    for raw in searchable_values:
        search_no = raw.replace("-", "").strip()
        if search_no:
            search_groups.setdefault(search_no, []).append(raw)
    unique_search_nos = sorted(search_groups)

    fda_cache = _load_fda_cache() if use_cache else {}
    n_cached = sum(1 for no in unique_search_nos if no in fda_cache)
    if use_cache and n_cached:
        print(
            f"  {n_cached}/{len(unique_search_nos)} unique FDA_Noti value(s) "
            f"already in cache — skipping re-search for those.",
            flush=True,
        )

    http = _fda_requests_session()

    def _launch_driver():
        options = uc.ChromeOptions()
        if headless:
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
            # Fall back to undetected-chromedriver's automatic matching if the
            # explicit version is not supported by the locally installed driver.
            return uc.Chrome(options=options)

    driver = None  # only launched lazily, the first time we hit a cosmetic

    try:
        for i, search_no in enumerate(unique_search_nos, 1):
            originals = search_groups[search_no]
            label = search_no if search_no in originals else f"{search_no} (as written: {', '.join(originals)})"

            if use_cache and search_no in fda_cache:
                print(f"  [{i}/{len(unique_search_nos)}] Cache hit — skipping search: {label}", flush=True)
                cached_result = dict(fda_cache[search_no])
                for raw in originals:
                    results[raw] = cached_result
                continue

            print(f"  [{i}/{len(unique_search_nos)}] Searching FDA_Noti: {label}", flush=True)
            row_result: dict = {}

            # 1) Fast JSON search API — retried/backed-off by the session,
            #    plus a longer timeout since api.oryor.com can be slow.
            item = None
            try:
                resp = http.get(
                    FDA_SEARCH_URL,
                    params={"keyword": search_no},
                    headers=FDA_SEARCH_HEADERS,
                    timeout=45,
                )
                _raise_for_status_verbose(resp)
                payload = resp.json()
                if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                    item = payload[0]
                elif isinstance(payload, dict):
                    item = payload
            except Exception as e:
                row_result["FDA_Api_Error"] = str(e)

            if item:
                row_result.update(_normalize_oryor_item(item))

            # 2) Cosmetics detail page — only for actual cosmetics matches.
            if item and _is_cosmetic_category(item.get("typepro")):
                if driver is None:
                    driver = _launch_driver()
                detail: dict = {}
                for attempt in range(1, FDA_MAX_RETRIES + 1):
                    detail = _get_fda_detail(driver, search_no, wait_seconds=wait_seconds)
                    err = detail.get("FDA_Search_Error", "")
                    if not err:
                        break
                    if _is_dead_session_error(Exception(err)):
                        print(
                            f"    -> Browser session died, restarting Chrome "
                            f"(attempt {attempt}/{FDA_MAX_RETRIES}) …",
                            flush=True,
                        )
                        try:
                            driver.quit()
                        except Exception:
                            pass
                        driver = _launch_driver()
                        continue
                    # A non-fatal error (e.g. one-off page hiccup) — retry
                    # once more with the same driver before giving up.
                    if attempt < FDA_MAX_RETRIES:
                        time.sleep(3)

                # Only let scraped values override the API fallback when
                # they're real values, not the page's own "-" / "Unknown"
                # placeholders.
                row_result.update({k: v for k, v in detail.items() if not _is_missing_fda_value(v)})
                if "FDA_Detail_URL" in detail:
                    row_result["FDA_Detail_URL"] = detail["FDA_Detail_URL"]
                if "FDA_Search_Error" in detail:
                    row_result["FDA_Search_Error"] = detail["FDA_Search_Error"]
            elif item:
                row_result["FDA_Search_Error"] = (
                    f"Category '{item.get('typepro', '?')}' is not a cosmetics "
                    f"registration — cosmetics detail portal doesn't apply; "
                    f"approval/expiry dates unavailable for this category."
                )

            anglicized = _anglicize_fda_row(row_result)
            for raw in originals:
                results[raw] = anglicized

            if use_cache and not _is_transient_fda_error(anglicized):
                fda_cache[search_no] = anglicized
                _save_fda_cache(fda_cache)

            time.sleep(1.5)  # brief delay between lookups
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass

    return results


def _propagate_fda_by_clean_name(df: pd.DataFrame, fda_col: str, lower_cols: dict) -> tuple:
    """
    Same product, same FDA registration: if several rows share the same
    product_name_clean (e.g. the same SKU listed on multiple platforms, or
    at different sizes/prices), a successful FDA match found for one of
    them is copied onto the others in that group whenever their own lookup
    was blank or failed. A row that already has its *own* successful,
    distinct match is left alone rather than overwritten — that's flagged
    as a "conflict" for a human to double check, since it could mean two
    genuinely different registrations, or an extraction mismatch.

    Returns (rows_filled, conflicts) where conflicts is a list of
    (clean_name, set_of_distinct_FDA_Noti_values) for groups that disagree.
    """
    name_col = lower_cols.get("product_name_clean")
    if name_col is None:
        return 0, []

    # Reloaded FDA data (e.g. the "already present — skip re-lookup" path)
    # may only carry the 6 "public" FDA fields, not the 3 internal
    # diagnostic-only ones (FDA_Detail_URL, FDA_Api_Error,
    # FDA_Search_Error) — ensure everything this function reads/writes
    # exists first, rather than crashing with KeyError partway through.
    for col in [fda_col] + FDA_OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    def _is_successful(idx) -> bool:
        status = str(df.at[idx, "FDA_Status"]).strip()
        err = str(df.at[idx, "FDA_Search_Error"]).strip()
        return bool(status) and status.lower() not in ("nan", "none") and not err

    groups: dict = {}
    for idx in df.index:
        name = str(df.at[idx, name_col]).strip()
        if not name or name.lower() in ("nan", "none", "other"):
            continue
        groups.setdefault(name, []).append(idx)

    rows_filled = 0
    conflicts = []
    for name, idxs in groups.items():
        if len(idxs) < 2:
            continue
        successful = [i for i in idxs if _is_successful(i)]
        if not successful:
            continue

        distinct_notis = {str(df.at[i, fda_col]).strip() for i in successful}
        if len(distinct_notis) > 1:
            conflicts.append((name, distinct_notis))

        source_idx = successful[0]
        for idx in idxs:
            if idx in successful:
                continue  # has its own result (blank/failed handled below by filling)
            if _is_successful(idx):
                continue
            df.at[idx, fda_col] = df.at[source_idx, fda_col]
            for col in FDA_OUTPUT_COLUMNS:
                df.at[idx, col] = df.at[source_idx, col]
            rows_filled += 1

    return rows_filled, conflicts


def enrich_fda_info(input_path: str, headless: bool = False, wait_seconds: int = 3, use_cache: bool = True, sheet_name: Optional[str] = None) -> str:
    """
    Reads a file that already has an 'FDA_Noti' column (from process_file /
    combine_extracted_files), searches every unique value against the Thai
    FDA cosmetic registry, and writes an enriched copy alongside the input
    file (<name>_fda.xlsx / .csv) with columns:
        FDA_Status, FDA_License_No, FDA_Notify_Type, FDA_Approve_Date,
        FDA_Expire_Date, FDA_Company_Name, FDA_Detail_URL,
        FDA_Api_Error, FDA_Search_Error

    Rows that share the same product_name_clean also share their FDA
    result: if a match is found for one row, it's copied onto the other
    rows for that same product that came up blank or failed.

    use_cache=True (default) skips re-searching any FDA_Noti number
    that's already been looked up before (this run, a past run, or via
    fda_search_agent.py) — see search_fda_batch(). Pass use_cache=False to
    force a fresh registry lookup for every number regardless of cache.
    """
    df = read_file(input_path, sheet_name=sheet_name)
    lower_cols = _build_lower_cols(df)
    fda_col = lower_cols.get("fda_noti")
    if fda_col is None:
        raise ValueError("Input file has no 'FDA_Noti' column — run product extraction first.")

    print(f"  Looking up FDA_Noti values from '{fda_col}' ...", flush=True)
    lookup = search_fda_batch(df[fda_col].tolist(), headless=headless, wait_seconds=wait_seconds, use_cache=use_cache)

    for col in FDA_OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    matched = 0
    for idx in df.index:
        key = str(df.at[idx, fda_col]).strip()
        if not key or key.lower() in ("nan", "none"):
            continue
        info = lookup.get(key)
        if not info:
            continue
        matched += 1
        for col in FDA_OUTPUT_COLUMNS:
            val = info.get(col)
            if val not in (None, ""):
                df.at[idx, col] = val

    rows_filled, conflicts = _propagate_fda_by_clean_name(df, fda_col, lower_cols)

    p = Path(input_path)
    out_path = str(p.parent / (p.stem + "_fda" + p.suffix))
    save_file(df, out_path)
    print(
        f"\n  ✓ FDA lookup done: {len(lookup)} unique numbers searched, "
        f"{matched} rows matched directly, {rows_filled} more filled from "
        f"a same-name match. Saved: {out_path}",
        flush=True,
    )
    if conflicts:
        print(
            f"  ⚠ {len(conflicts)} product name(s) had rows with DIFFERENT "
            f"successful FDA_Noti values (left as-is, not overwritten) — "
            f"worth a manual check:",
            flush=True,
        )
        for name, notis in conflicts[:10]:
            print(f"      '{name}': {sorted(notis)}", flush=True)
    return out_path


def _prompt_file_paths() -> List[str]:
    print("Enter file paths one per line. Leave blank and press Enter when done.\n", flush=True)
    paths: List[str] = []
    while True:
        raw = input("File path: ").strip().strip('"').strip("'")
        if raw == "":
            break
        p = Path(raw)
        if not p.exists():
            print(f"  [!] File not found: {raw} — skipping.", flush=True)
            continue
        paths.append(raw)
        print(f"  Added: {raw}", flush=True)
    return paths


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=== Product Name & Feature Extractor v8 ===", flush=True)
    print("Supported formats: .csv, .xlsx, .xls\n", flush=True)
    print("1) Extract product name / size / pieces / insights (FDA_Noti included)", flush=True)
    print("2) Combine extracted platform files into Omnichannel master sheet", flush=True)
    print("3) Search FDA info for an 'FDA_Noti' column (Thai FDA registry lookup)", flush=True)
    print("4) QA recheck product_name_clean (dedup + LLM verify) on an already-extracted file", flush=True)
    choice = input("\nChoose an option [1/2/3/4] (default 1): ").strip() or "1"

    if choice == "2":
        paths = _prompt_file_paths()
        if not paths:
            print("No files entered. Exiting.", flush=True)
            sys.exit(0)
        out = combine_extracted_files(paths)
        print("\n=== Done ===", flush=True)
        if out:
            print(f"  {out}", flush=True)
        return

    if choice == "3":
        paths = _prompt_file_paths()
        if not paths:
            print("No files entered. Exiting.", flush=True)
            sys.exit(0)
        outputs: List[str] = []
        for path in paths:
            try:
                outputs.append(enrich_fda_info(path))
            except Exception as e:
                print(f"  [SKIP] {path}: {e}", flush=True)
        print("\n=== Done ===", flush=True)
        for o in outputs:
            print(f"  {o}", flush=True)
        return

    if choice == "4":
        paths = _prompt_file_paths()
        if not paths:
            print("No files entered. Exiting.", flush=True)
            sys.exit(0)
        outputs: List[str] = []
        for path in paths:
            try:
                outputs.append(qa_recheck_file(path))
            except Exception as e:
                print(f"  [SKIP] {path}: {e}", flush=True)
        print("\n=== Done ===", flush=True)
        for o in outputs:
            print(f"  {o}", flush=True)
        return

    # Default: option 1 — extraction
    paths = _prompt_file_paths()
    if not paths:
        print("No files entered. Exiting.", flush=True)
        sys.exit(0)

    print(f"\nProcessing {len(paths)} file(s) …", flush=True)
    outputs: List[str] = []
    try:
        for path in paths:
            try:
                out = process_file(path)
                outputs.append(out)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"  [SKIP] {path}: {e}", flush=True)
    except KeyboardInterrupt:
        pass

    print("\n=== Done ===", flush=True)
    for o in outputs:
        print(f"  {o}", flush=True)

if __name__ == "__main__":
    main()