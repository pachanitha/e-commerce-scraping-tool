"""
Product Agent — Interactive analysis menu for e-commerce product data.

MENU OPTIONS
────────────
1. Clean Product Name
   Runs clean_name.py's extraction pipeline (name, brand, size, size unit,
   pieces + AI insights) on one or more input files.

2. Identify Product Information
   Populates the NEW_COLUMNS insight fields (main_category/sub_category/leaf_category, Product_Type, …)
   using the AI batch-analyser from clean_name.py.

3. Find Product Segment
   Labels every product row with a price segment
   (Budget / Mass / Masstige / Luxe / Prestige) using per-category
   percentile breakpoints derived from the data itself.

4. Combine Platforms
   Merges already-extracted Shopee/Lazada/Watsons files into a single
   Omnichannel master sheet.

5. Find Winning Products
   Sorts by sales_values (high → low), excludes "Other" rows, and prints /
   exports: product_name_clean, sold_amount, sales_values.

6. Search FDA Info
   Re-reads an uploaded file, checks it for an 'FDA_Noti' column, and looks
   up every unique notification number against the Thai FDA cosmetic
   registry (api.oryor.com + cosmetica.fda.moph.go.th).

0. Exit

RECOMMENDED RUN ORDER (menu numbers are listed above in build order,
not run order — the actual pipeline is):
    1, 2   → Clean Product Name + Identify Product Info   (per platform)
    4      → Combine Platforms   (merge all cleaned files into one master)
    6      → Search FDA Info     (run once, on the combined master)
    3      → Find Product Segment (breakpoints computed on the full,
                                    FDA-enriched combined data)
    5      → Find Winning Products (final ranking)
You can type this whole chain at the menu prompt in one go, e.g.:
    1,2,4,6,3,5
Each step auto-offers to reuse the previous step's output file, so you
only need to point it at the raw scraped file(s) once.
"""

import sys
import traceback

from typing import List, Optional
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# ── Re-use everything from clean_name.py ─────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import clean_name as cn   # provides: process_file, analyze_product_batch,
                           #           read_file, save_file, NEW_COLUMNS, MODEL,
                           #           API_URL, HEADERS, _limiter

_TOOLS_DIR = Path(__file__).resolve().parent
_API_DIR = _TOOLS_DIR.parent

# 2. Explicitly load the .env file from the api directory
env_path = _API_DIR / ".env"
load_dotenv(dotenv_path=env_path)

# ── Helpers ────────────────────────────────────────────────────────────────
# SUPPORTED is defined once in clean_name.py (as cn.SUPPORTED) — reused here
# instead of redeclaring the same set, so the two files can't drift apart.
SUPPORTED = cn.SUPPORTED

SEGMENT_LABELS = ["Budget", "Mass", "Masstige", "Luxe", "Prestige"]

# ── Session memory ────────────────────────────────────────────────────────────
# Remembers the file(s) most recently supplied or produced, so that when
# several menu options are chained in one run (e.g. "1,2,3"), later options
# can offer to reuse the previous step's output instead of asking again.
_LAST_PATHS: List[str] = []


def _remember(paths) -> None:
    """Update session memory with the most recently used/produced path(s)."""
    global _LAST_PATHS
    if isinstance(paths, str):
        paths = [paths]
    paths = [p for p in paths if p]
    if paths:
        _LAST_PATHS = paths

# Default percentile cut-points (0–100) that define the 5 tiers.
# These are applied per product category (Product_Type column).
# Adjust here if the business definition changes.
SEGMENT_CUTS = [20, 40, 60, 80]   # 4 cuts → 5 bins


def _print_header(title: str) -> None:
    width = 62
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print(f"{'═' * width}")


def _ask_sheet_name(path: str) -> Optional[str]:
    """
    If `path` is an Excel workbook with more than one sheet, ask the user
    which one to use. Returns None for .csv files, single-sheet workbooks,
    or if the user just presses Enter to keep the tool's own auto-detection
    (clean_name.py prefers a 'final_products' / 'product_detail' sheet,
    falling back to sheet 0).
    """
    sheets = cn.list_sheet_names(path)
    if len(sheets) <= 1:
        return None

    print(f"\n  '{Path(path).name}' has {len(sheets)} sheets:")
    for i, s in enumerate(sheets):
        print(f"    [{i}] {s}")
    raw = input(
        "  Which sheet to use? (name or number — Enter for auto-detect): "
    ).strip()
    if not raw:
        return None
    if raw.isdigit() and int(raw) < len(sheets):
        return sheets[int(raw)]
    return raw


def _ask_file(label: str = "Enter file path") -> tuple:
    if _LAST_PATHS:
        prev = _LAST_PATHS[0]
        raw = input(f"\n{label}\n  (Press Enter to reuse: {prev})\n  >> ").strip().strip('"').strip("'")
        if not raw:
            raw = prev
    else:
        raw = input(f"\n{label}: ").strip().strip('"').strip("'")
    if not raw:
        return None, None
    p = Path(raw)
    if not p.exists():
        print(f"  ✗ File not found: {raw}")
        return None, None
    if p.suffix.lower() not in SUPPORTED:
        print(f"  ✗ Unsupported format '{p.suffix}'. Use .csv / .xlsx / .xls")
        return None, None
    _remember(str(p))
    sheet = _ask_sheet_name(str(p))
    return str(p), sheet


def _ask_files(label: str = "Enter file path(s), one per line") -> List[tuple]:
    """Returns a list of (path, sheet_name_or_None) tuples."""
    if _LAST_PATHS:
        preview = "\n".join(f"    • {p}" for p in _LAST_PATHS)
        reuse = input(
            f"\n  Reuse the file(s) from the previous step?\n{preview}\n  (Y/n): "
        ).strip().lower()
        if reuse in ("", "y", "yes"):
            _remember(_LAST_PATHS)
            # Previous-step outputs are the tool's own single-sheet files,
            # so auto-detection (sheet=None) is always correct here.
            return [(p, None) for p in _LAST_PATHS]

    print(f"\n{label}")
    print("  (Leave blank and press Enter when done)")
    paths = []
    while True:
        raw = input("  >> ").strip().strip('"').strip("'")
        if not raw:
            break
        p = Path(raw)
        if not p.exists():
            print(f"     ✗ Not found: {raw} — skipping")
            continue
        if p.suffix.lower() not in SUPPORTED:
            print(f"     ✗ Unsupported: {raw} — skipping")
            continue
        sheet = _ask_sheet_name(str(p))
        paths.append((str(p), sheet))
        print(f"     ✓ Added: {raw}")
    if paths:
        _remember([p for p, _ in paths])
    return paths


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Strip currency symbols / commas and cast to float (delegates to clean_name.py)."""
    return cn.coerce_numeric(series)


def _output_path(input_path: str, suffix: str) -> str:
    p = Path(input_path)
    return str(p.parent / f"{p.stem}{suffix}{p.suffix}")


def _save(df: pd.DataFrame, path: str) -> None:
    # Delegates the actual csv/xlsx write to clean_name.save_file() instead of
    # re-implementing the same to_csv/to_excel branching here.
    cn.save_file(df, path)
    print(f"  ✓ Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# OPTION 1 — Clean Product Name
# ─────────────────────────────────────────────────────────────────────────────
def menu_clean_product_name() -> None:
    _print_header("1 · Clean Product Name")
    print(
        "  Runs the full extraction pipeline:\n"
        "    • product_name_clean  (English base name or 'Other')\n"
        "    • brand_name          (e.g. 'SRICHAND')\n"
        "    • product_size        (number only, e.g. '40', '3')\n"
        "    • size_unit           (e.g. 'ml', 'g')\n"
        "    • product_pieces      (integer count)\n"
        "    • price_per_pieces    (price ÷ pieces, deterministic)\n"
        "    • AI insight columns  (Industry/Category/Sub_category/Segment, Product_Type, …)\n"
    )
    paths = _ask_files()
    if not paths:
        print("  No files provided. Returning to menu.")
        return

    outputs = []
    for path, sheet in paths:
        try:
            out = cn.process_file(path, sheet_name=sheet)
            print(f"\n  ✓ Done → {out}")
            outputs.append(out)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"  ✗ Error processing {path}: {exc}")
            traceback.print_exc()

    if outputs:
        _remember(outputs)


# ─────────────────────────────────────────────────────────────────────────────
# OPTION 2 — Identify Product Information
# ─────────────────────────────────────────────────────────────────────────────
def menu_identify_product_info() -> None:
    _print_header("2 · Identify Product Information")
    print(
        "  Fills in the AI insight columns for rows where they are missing:\n"
        "    Industry, Category, Sub_category, Segment,\n"
        "    Product_Type, Key_Benefits, Primary_Use_Case, Texture_Finish,\n"
        "    Target_Users, Ingredient_Functions, Performance_Claims,\n"
        "    Additional_Attributes, Product_Insights, FDA_Noti\n"
        "  FDA_Noti is only filled when a registration/notification number is\n"
        "  explicitly present in the source data — otherwise it is left blank.\n"
    )

    path, sheet = _ask_file()
    if path is None:
        print("  No file provided. Returning to menu.")
        return

    df = cn.read_file(path, sheet_name=sheet)

    # Ensure all NEW_COLUMNS exist
    for col in cn.NEW_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df[cn.NEW_COLUMNS] = df[cn.NEW_COLUMNS].fillna("").astype(str)

    # Determine which rows still need analysis
    needs_work = df[cn.NEW_COLUMNS].apply(
        lambda row: row.str.strip().eq("").any(), axis=1
    )
    todo = df.index[needs_work].tolist()

    if not todo:
        print(f"  All {len(df)} rows already have insight data. Nothing to do.")
        return

    print(f"\n  {len(df)} total rows | {len(df) - len(todo)} done | {len(todo)} remaining")

    out_path = _output_path(path, "_insights")
    BATCH = 5

    try:
        for start in range(0, len(todo), BATCH):
            chunk = todo[start : start + BATCH]
            batch_rows = [cn.build_insight_batch_row(df, row_idx) for row_idx in chunk]

            end_idx = min(start + BATCH, len(todo))
            print(f"  Analyzing rows {chunk[0]}–{chunk[-1]} ({len(chunk)} products) …", flush=True)
            insights = cn.analyze_product_batch(batch_rows, max_retries=3)

            for item in insights:
                rid = int(item["row_idx"])
                for col in cn.NEW_COLUMNS:
                    df.at[rid, col] = item.get(col, "")

            # Checkpoint every batch
            _save(df, out_path)
            pct = end_idx / len(todo) * 100
            print(f"  [{end_idx}/{len(todo)}] {pct:.1f}% complete\n", flush=True)

            cn._limiter.wait()

    except KeyboardInterrupt:
        print("\n  Interrupted — saving progress …")
        _save(df, out_path)
        raise

    _save(df, out_path)
    print(f"\n  ✓ All {len(todo)} rows processed → {out_path}")
    _remember(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# OPTION 5 — Find Winning Products
# ─────────────────────────────────────────────────────────────────────────────
def menu_find_winning_products() -> None:
    _print_header("6 · Find Winning Products")
    print(
        "  Sorts products by sales_values (high → low).\n"
        "  Excludes rows where product_name_clean = 'Other'.\n"
        "  Returns: product_name_clean, sold_amount, sales_values.\n"
    )

    path, sheet = _ask_file()
    if path is None:
        print("  No file provided. Returning to menu.")
        return

    df = cn.read_file(path, sheet_name=sheet)

    # ── Locate required columns (case-insensitive fuzzy match) ───────────────
    col_map: dict = {}
    lower_cols = cn._build_lower_cols(df)

    for target, aliases in {
        "product_name_clean": ["product_name_clean", "clean_name", "name_clean"],
        "sold_amount":        ["sold_amount", "sold", "qty_sold", "quantity_sold", "units_sold"],
        "sales_values":        ["sales_values", "sales", "revenue", "gmv", "total_sales"],
    }.items():
        for alias in aliases:
            if alias in lower_cols:
                col_map[target] = lower_cols[alias]
                break

    missing = [k for k in ["product_name_clean", "sales_values"] if k not in col_map]
    if missing:
        print(f"\n  ✗ Required column(s) not found: {missing}")
        print(f"    Available columns: {list(df.columns)}")
        return

    name_col  = col_map["product_name_clean"]
    sales_col = col_map["sales_values"]
    sold_col  = col_map.get("sold_amount")

    # ── Filter out "Other" ────────────────────────────────────────────────────
    mask = df[name_col].astype(str).str.strip().str.lower() != "other"
    clean_df = df[mask].copy()

    if clean_df.empty:
        print("  No non-Other products found.")
        return

    # ── Numeric coercion ──────────────────────────────────────────────────────
    clean_df["_sales_num"] = _coerce_numeric(clean_df[sales_col])
    if sold_col:
        clean_df["_sold_num"] = _coerce_numeric(clean_df[sold_col])

    # ── Aggregate: sum sales per unique clean name ────────────────────────────
    agg_cols = {"_sales_num": "sum"}
    if sold_col:
        agg_cols["_sold_num"] = "sum"

    ranked = (
        clean_df.groupby(name_col, as_index=False)
        .agg(agg_cols)
        .sort_values("_sales_num", ascending=False)
        .reset_index(drop=True)
    )
    ranked.index += 1   # rank starts at 1

    # ── Build display frame ───────────────────────────────────────────────────
    display_cols = {name_col: "product_name_clean"}
    if sold_col:
        display_cols["_sold_num"] = "sold_amount"
    display_cols["_sales_num"] = "sales_values"

    result = ranked.rename(columns={"_sales_num": "sales_values", "_sold_num": "sold_amount"})
    result = result[[name_col] + (["sold_amount"] if sold_col else []) + ["sales_values"]]
    result.columns = ["product_name_clean"] + (["sold_amount"] if sold_col else []) + ["sales_values"]
    result.index += 1

    # ── How many to show? ─────────────────────────────────────────────────────
    top_n_raw = input("\n  Show top N products (leave blank for all): ").strip()
    top_n = int(top_n_raw) if top_n_raw.isdigit() else len(result)
    display = result.head(top_n)

    pd.set_option("display.max_colwidth",    60)
    pd.set_option("display.float_format",    "{:,.0f}".format)
    pd.set_option("display.max_rows",        None)
    print(f"\n  {'─'*62}")
    print(f"  Top {top_n} Winning Products  (ranked by sales value)")
    print(f"  {'─'*62}")
    print(display.to_string())
    print(f"  {'─'*62}\n")

    # ── Optional export ───────────────────────────────────────────────────────
    save_yn = input("  Export to file? (y / n): ").strip().lower()
    if save_yn == "y":
        out_path = _output_path(path, "_winning_products")
        _save(display, out_path)
        _remember(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# OPTION 3 — Find Product Segment
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 3 — Find Product Segment
# ─────────────────────────────────────────────────────────────────────────────
def menu_find_product_segment() -> None:
    _print_header("4 · Find Product Segment")
    print(
        "  Assigns a price segment to each product row:\n"
        "    Budget  │  Mass  │  Masstige  │  Luxe  │  Prestige\n\n"
        "  Products are grouped by product_name_clean, each product's\n"
        "  representative price is its mean price_per_pieces across rows,\n"
        "  GLOBAL percentile breakpoints are computed over those per-PRODUCT\n"
        "  prices, and the resulting segment is mapped back onto every row\n"
        "  for that product — so the same SKU always lands in one segment.\n"
    )

    path, sheet = _ask_file()
    if path is None:
        print("  No file provided. Returning to menu.")
        return

    df = cn.read_file(path, sheet_name=sheet)
    lower_cols = cn._build_lower_cols(df)

    name_col = lower_cols.get("product_name_clean")
    if not name_col:
        print(f"\n  ✗ No 'product_name_clean' column found. Available: {list(df.columns)}")
        return

    # ── Ensure price_per_pieces is populated — segmentation is keyed off it ──
    if "price_per_pieces" not in lower_cols:
        price_col = cn.find_price_column(df)
        if price_col:
            try:
                df["price_per_pieces"] = cn.compute_price_per_pieces(df, price_col)
                lower_cols = cn._build_lower_cols(df)
            except Exception as e:
                print(f"  ⚠️  compute_price_per_pieces failed: {e}")

    ppp_col = lower_cols.get("price_per_pieces")
    if not ppp_col:
        print(f"\n  ✗ No 'price_per_pieces' column found/computable. Available: {list(df.columns)}")
        return

    # ── One representative price per unique cleaned product name ───────────
    df["_ppp_num"] = _coerce_numeric(df[ppp_col])
    product_price = df.groupby(name_col)["_ppp_num"].mean()
    product_price = product_price[product_price > 0].dropna()

    # ── Build GLOBAL percentile breakpoints over per-product prices ─────────
    print("\n  Computing segments globally (grouped by product_name_clean) …", flush=True)

    cuts = []
    if product_price.empty or product_price.nunique() < 2:
        df["product_segment"] = "Mass"
    else:
        cuts = [product_price.quantile(q / 100) for q in SEGMENT_CUTS]
        unique_cuts = sorted(set(cuts))
        n_bins = len(unique_cuts) + 1
        labels = SEGMENT_LABELS[-n_bins:]

        segment_by_product = pd.cut(
            product_price,
            bins=[-float("inf")] + unique_cuts + [float("inf")],
            labels=labels,
            include_lowest=True,
        ).astype(str)

        df["product_segment"] = df[name_col].map(segment_by_product)
        df["product_segment"] = df["product_segment"].fillna("Uncategorized")

    df.drop(columns=["_ppp_num"], inplace=True, errors="ignore")

    # ── Insert column next to price_per_pieces ──────────────────────────────
    insert_pos = df.columns.get_loc(ppp_col) if ppp_col in df.columns else len(df.columns) - 1

    seg_col_name = "product_segment"
    seg_values = df[seg_col_name]
    if seg_col_name in df.columns:
        df.drop(columns=[seg_col_name], inplace=True)
    df.insert(insert_pos + 1, seg_col_name, seg_values)

    # ── Summary table ─────────────────────────────────────────────────────────
    cat_col = None
    for alias in ["sub_category", "category", "main_category", "product_type", "industry", "product_category"]:
        if alias in lower_cols:
            cat_col = lower_cols[alias]
            break
            
    if cat_col:
        df["_group_key"] = df[cat_col].fillna("Uncategorized").astype(str).str.strip()
        df.loc[df["_group_key"].isin(["", "nan", "None"]), "_group_key"] = "Uncategorized"
        
        summary = (
            df.groupby(["_group_key", "product_segment"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values(["_group_key", "product_segment"])
        )
        summary.rename(columns={"_group_key": "Category"}, inplace=True)
        print(f"\n  {'─'*62}")
        print("  Segment Distribution by Category")
        print(f"  {'─'*62}")
        print(summary.to_string(index=False))
        print(f"  {'─'*62}\n")
    else:
        print(f"\n  {'─'*62}")
        print("  Segment Distribution (Global)")
        print(f"  {'─'*62}")
        print(df["product_segment"].value_counts().to_string())
        print(f"  {'─'*62}\n")

    # ── Breakpoint reference table ────────────────────────────────────────────
    print("  Global Price breakpoints used (mean price_per_pieces, grouped by product_name_clean —")
    print(f"  {product_price.nunique():,} unique product(s) priced):")
    if cuts:
        bp_rows = [{
            "Scope":     "Global Portfolio",
            "Budget<":   f"{cuts[0]:,.2f}" if cuts else "—",
            "Mass<":     f"{cuts[1]:,.2f}" if len(cuts) > 1 else "—",
            "Masstige<": f"{cuts[2]:,.2f}" if len(cuts) > 2 else "—",
            "Luxe<":     f"{cuts[3]:,.2f}" if len(cuts) > 3 else "—",
            "Prestige":  "rest",
        }]
        bp_df = pd.DataFrame(bp_rows)
        print(bp_df.to_string(index=False))
    else:
        print("  (Not enough price variation to calculate percentiles; defaulted to Mass)")
    print()

    # Drop helper columns
    df.drop(columns=[c for c in ["_group_key"]
                     if c in df.columns], inplace=True, errors="ignore")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = _output_path(path, "_segmented")
    _save(df, out_path)
    _remember(out_path)

# ─────────────────────────────────────────────────────────────────────────────
# OPTION 4 — Combine Platforms
# ─────────────────────────────────────────────────────────────────────────────
def menu_combine_platforms() -> None:
    _print_header("3 · Combine Platforms (Omnichannel Master)")
    print(
        "  Merges files from different platforms (Shopee, Lazada, Watsons, Konvy)\n"
        "  into a single master sheet, matching columns across platforms.\n"
        "  Product files (basic or detail-merged) build an Omnichannel Product\n"
        "  Master using the AI-cleaned 'product_name_clean'. Review files are\n"
        "  auto-detected separately and row-stacked into an Omnichannel Reviews\n"
        "  Master instead (their schema — comment/rating_star/etc. — doesn't fit\n"
        "  the product master). You can mix both file types in one go.\n"
    )
    
    paths = _ask_files("Enter the paths to your extracted files, one per line:")
    if not paths:
        print("  No files provided. Returning to menu.")
        return

    file_paths = [p for p, _ in paths]
    sheet_map = {p: s for p, s in paths if s}

    try:
        out_path = cn.combine_extracted_files(file_paths, sheet_map=sheet_map)
        if out_path:
            print(f"\n  ✓ Success! Saved to: {out_path}")
            _remember(out_path)
    except Exception as exc:
        print(f"  ✗ Unexpected error combining files: {exc}")
        traceback.print_exc()

# ─────────────────────────────────────────────────────────────────────────────
# OPTION 6 — Search FDA Info
# ─────────────────────────────────────────────────────────────────────────────
def menu_search_fda_info() -> None:
    _print_header("5 · Search FDA Info")
    print(
        "  Re-reads an already-uploaded file and looks up every unique value\n"
        "  in its 'FDA_Noti' column against the Thai FDA cosmetic registry\n"
        "  (api.oryor.com + cosmetica.fda.moph.go.th).\n\n"
        "  Adds: FDA_Status, FDA_License_No, FDA_Notify_Type, FDA_Approve_Date,\n"
        "        FDA_Expire_Date, FDA_Company_Name, FDA_Detail_URL,\n"
        "        FDA_Api_Error, FDA_Search_Error\n\n"
        "  Numbers already looked up before (this run, a past run, or via\n"
        "  the health-check agent) are loaded from cache and skipped —\n"
        "  no repeat search for the same FDA number.\n\n"
        "  Requires the file to already have an 'FDA_Noti' column\n"
        "  (run option 1 or 4 first if it doesn't).\n"
    )

    path, sheet = _ask_file()
    if path is None:
        print("  No file provided. Returning to menu.")
        return

    # Recheck the uploaded file actually has an FDA_Noti column, and that at
    # least one row has a value, before spending time opening a browser.
    df = cn.read_file(path, sheet_name=sheet)
    lower_cols = cn._build_lower_cols(df)
    if "fda_noti" not in lower_cols:
        print(
            "\n  ✗ This file has no 'FDA_Noti' column.\n"
            "     Run option 1 (Clean Product Name) or option 4 (Combine Platforms)\n"
            "     first so an FDA_Noti column can be extracted from the raw data."
        )
        return

    fda_col = lower_cols["fda_noti"]
    n_values = df[fda_col].astype(str).str.strip().replace("nan", "").ne("").sum()
    if n_values == 0:
        print("\n  ✗ 'FDA_Noti' column exists but every value is blank — nothing to search.")
        return
    print(f"\n  Found {n_values} row(s) with an FDA_Noti value out of {len(df)} total.")

    cache_yn = input("  Use cached results for numbers already looked up before? (Y / n): ").strip().lower()
    use_cache = cache_yn != "n"

    headless_yn = input("  Run the browser headless? (y / N): ").strip().lower()
    headless = headless_yn == "y"
    if not headless:
        print(
            "  A Chrome window will open — if a security check / CAPTCHA appears,\n"
            "  solve it manually in that window while the script waits."
        )

    try:
        out_path = cn.enrich_fda_info(path, headless=headless, use_cache=use_cache, sheet_name=sheet)
        print(f"\n  ✓ Success! FDA-enriched file saved to: {out_path}")
        _remember(out_path)
    except ValueError as exc:
        print(f"  ✗ {exc}")
    except Exception as exc:
        print(f"  ✗ Unexpected error searching FDA info: {exc}")
        traceback.print_exc()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN MENU LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    MENU = {
        "1": ("Clean Product Name",           menu_clean_product_name),
        "2": ("Identify Product Information", menu_identify_product_info),
        "3": ("Combine Platforms",            menu_combine_platforms),
        "4": ("Find Product Segment",         menu_find_product_segment),
        "5": ("Search FDA Info",              menu_search_fda_info),
        "6": ("Find Winning Products",        menu_find_winning_products),
        "0": ("Exit",                         None),
    }
    
    while True:
        _print_header("🛒  Product Agent")
        for key, (label, _) in MENU.items():
            icon = "🚪" if key == "0" else f" {key}"
            print(f"  [{icon}]  {label}")

        # Prompt user for multiple inputs
        raw_input = input("\n  Select option(s) separated by commas or spaces: ").strip()
        
        # Split the input by commas or spaces and remove empty strings
        choices = [c.strip() for c in raw_input.replace(',', ' ').split() if c.strip()]

        if not choices:
            continue

        exit_program = False

        # Process each chosen option in order
        for choice in choices:
            if choice not in MENU:
                print(f"\n  ⚠  Invalid choice '{choice}'. Skipping.")
                continue

            label, fn = MENU[choice]
            if fn is None:  # Exit chosen
                print("\n  Goodbye!\n")
                exit_program = True
                break

            try:
                # Run the selected function
                fn()
            except KeyboardInterrupt:
                print(f"\n\n  ⚠  Interrupted during '{label}'. Stopping the queue …")
                break  # Break out of the for-loop, stop processing further choices
            except Exception as exc:
                print(f"\n  ✗ Unexpected error in '{label}': {exc}")
                traceback.print_exc()

        if exit_program:
            break

        input("\n  Press Enter to return to the menu …")

if __name__ == "__main__":
    main()