"""
Generates a small, complete, realistic dummy dataset matching ALL 7 exact inputs
from Case Study 1:
  1. Weekly POS sell-out by SKU and store (pos_sellout_sku_store_week.csv)
  2. Shipments (shipments_weekly.csv)
  3. Price and promo history: mechanic, depth, display, feature (price_promo_history.csv)
  4. Competitor prices from syndicated data (competitor_prices_syndicated.csv)
  5. Holiday calendar (holiday_calendar.csv)
  6. Retailer agreements as REAL PDFs (retailer_agreements/*.pdf + contracts_extracted.json)
  7. Post-event reviews as REAL PPTX slides & notes (post_event_reviews/*.pptx + planner_notes.md)
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt

RNG = np.random.default_rng(7)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "prototype_data")
PDF_DIR = os.path.join(OUT_DIR, "retailer_agreements")
REV_DIR = os.path.join(OUT_DIR, "post_event_reviews")
for d in (OUT_DIR, PDF_DIR, REV_DIR):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Master setup: 6 SKUs, 3 Retailers x 2 Stores each = 6 Stores, 52 Hist + 8 Plan Wks
# ---------------------------------------------------------------------------

RETAILERS = {
    "RET_A": {
        "retailer_name": "FreshMart",
        "stores": ["FM_01", "FM_02"],
        "store_mult": {"FM_01": 1.15, "FM_02": 0.90},
        "quarterly_budget_cap": 18000.0,
        "max_slots_per_week": 2,
        "max_events_per_sku_per_quarter": 3,
        "min_gap_weeks": 2,
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.25,
        "min_retailer_margin_pct": 0.22,
        "mfg_funding_share": 0.65,
        "display_fee": 420.0,
        "feature_fee": 280.0,
        "no_substitute_overlap": True,
        "clause_ref": "Clause 4.2 & Schedule B",
    },
    "RET_B": {
        "retailer_name": "ValueStop",
        "stores": ["VS_01", "VS_02"],
        "store_mult": {"VS_01": 1.10, "VS_02": 0.85},
        "quarterly_budget_cap": 16000.0,
        "max_slots_per_week": 2,
        "max_events_per_sku_per_quarter": 3,
        "min_gap_weeks": 2,
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.30,
        "min_retailer_margin_pct": 0.18,
        "mfg_funding_share": 0.72,
        "display_fee": 360.0,
        "feature_fee": 240.0,
        "no_substitute_overlap": True,
        "clause_ref": "Section 3.1 (Promo Terms)",
    },
    "RET_C": {
        "retailer_name": "QuickPick",
        "stores": ["QP_01", "QP_02"],
        "store_mult": {"QP_01": 0.80, "QP_02": 0.65},
        "quarterly_budget_cap": 8500.0,
        "max_slots_per_week": 2,
        "max_events_per_sku_per_quarter": 2,
        "min_gap_weeks": 2,
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.20,
        "min_retailer_margin_pct": 0.25,
        "mfg_funding_share": 0.50,
        "display_fee": 300.0,
        "feature_fee": 210.0,
        "no_substitute_overlap": True,
        "clause_ref": "Exhibit A (Margin Floor)",
    },
}

SKUS = [
    ("SKU_01", "Classic Salted Chips 150g", "Chips", "SUB_CHIPS", 220, 3.50, 2.45, 0.90, -3.50, 0.28, 0.18, 0.45, 0.18),
    ("SKU_02", "Spicy Masala Chips 150g", "Chips", "SUB_CHIPS", 190, 3.50, 2.45, 0.92, -3.65, 0.30, 0.19, 0.45, 0.18),
    ("SKU_03", "Party Pack Salted 300g", "Chips", "SUB_PARTY", 125, 5.50, 3.85, 1.45, -3.10, 0.30, 0.20, 0.00, 0.20),
    ("SKU_04", "Cheese Crackers 120g", "Crackers", "SUB_CRACKERS", 170, 3.20, 2.24, 0.88, -2.75, 0.22, 0.15, 0.40, 0.20),
    ("SKU_05", "Herb Crackers 120g", "Crackers", "SUB_CRACKERS", 145, 3.20, 2.24, 0.90, -2.55, 0.20, 0.14, 0.40, 0.20),
    ("SKU_06", "Roasted Almonds 100g", "Nuts", "SUB_NUTS", 95, 5.80, 4.06, 2.15, -1.55, 0.14, 0.10, 0.00, 0.16),
]

SKU_COLS = [
    "sku_id", "sku_name", "category", "substitute_group", "base_store_wk_units",
    "reg_retail_price", "wholesale_price", "mfg_cogs", "true_own_elast",
    "true_disp_lift", "true_feat_lift", "true_sister_cross", "pantry_dip_rate",
]
SISTER_MAP = {"SKU_01": "SKU_02", "SKU_02": "SKU_01", "SKU_04": "SKU_05", "SKU_05": "SKU_04"}

OPTIONS = [
    ("NONE", "NONE", 0.00, 0, 0),
    ("TPR_15", "TPR", 0.15, 0, 0),
    ("TPR_20", "TPR", 0.20, 0, 0),
    ("TPR_25", "TPR", 0.25, 0, 0),
    ("TPR_30", "TPR", 0.30, 0, 0),
    ("DISP_20", "TPR_DISPLAY", 0.20, 1, 0),
    ("FEAT_20", "TPR_FEATURE", 0.20, 0, 1),
    ("DF_25", "TPR_DISPLAY_FEATURE", 0.25, 1, 1),
]
OPT_MAP = {o[0]: o for o in OPTIONS}


def find_browser() -> str:
    for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Edge/Chrome not found for PDF contract generation.")


def generate_contract_pdfs() -> None:
    browser = find_browser()
    for ret_id, cfg in RETAILERS.items():
        name = cfg["retailer_name"]
        pdf_path = os.path.join(PDF_DIR, f"{name}_Agreement.pdf")
        html_path = os.path.join(PDF_DIR, f"{name}_Agreement.html")
        html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 36px; color: #1e293b; font-size: 10.5pt; line-height: 1.5; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #0d9488; padding-bottom: 6px; margin-bottom: 4px; }}
  .meta {{ color: #64748b; font-size: 9pt; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; width: 45%; }}
  .note {{ background: #f8fafc; border-left: 3px solid #0d9488; padding: 10px 14px; margin-top: 16px; font-size: 9.5pt; }}
</style></head><body>
  <h1>Trade Promotion Agreement — {name} ({ret_id})</h1>
  <div class="meta">Effective: FY 2027 · Reference: {cfg['clause_ref']} · Stores Covered (Prototype Sample): {', '.join(cfg['stores'])}</div>
  <p>This agreement governs quarterly promotional funding, slot allocations, discount depth limits, and minimum gross margin protections between the Snacks Manufacturer and <b>{name}</b>.</p>
  <table>
    <tr><th>Quarterly Cash Trade Budget Cap</th><td>${cfg['quarterly_budget_cap']:,.0f}</td></tr>
    <tr><th>Maximum Active Promo Slots per Week</th><td>{cfg['max_slots_per_week']} SKUs</td></tr>
    <tr><th>Maximum Events per SKU per Quarter</th><td>{cfg['max_events_per_sku_per_quarter']} events</td></tr>
    <tr><th>Minimum Cooldown Gap (Non-Promo Weeks)</th><td>{cfg['min_gap_weeks']} weeks</td></tr>
    <tr><th>Allowed Discount Depth Band</th><td>{cfg['allowed_depth_min']:.0%} – {cfg['allowed_depth_max']:.0%}</td></tr>
    <tr><th>Minimum Retailer Gross Margin Floor</th><td>{cfg['min_retailer_margin_pct']:.1%}</td></tr>
    <tr><th>Manufacturer Scan-Back Funding Share</th><td>{cfg['mfg_funding_share']:.0%} of retail price reduction</td></tr>
    <tr><th>Fixed End-Cap Display / Flyer Feature Fee</th><td>${cfg['display_fee']:,.0f} / ${cfg['feature_fee']:,.0f} per event</td></tr>
    <tr><th>Close-Substitute Non-Overlap Clause</th><td>Mandatory — no simultaneous promos on close substitutes in the same store/week.</td></tr>
  </table>
  <div class="note"><b>Compliance Note:</b> Promotional calendars violating any term above will be rejected prior to execution. All approved plans require signed Category Manager authorization.</div>
</body></html>"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_doc)
        subprocess.run([
            browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/"),
        ], capture_output=True, check=True)
        os.remove(html_path)

    with open(os.path.join(PDF_DIR, "contracts_extracted.json"), "w", encoding="utf-8") as f:
        json.dump(RETAILERS, f, indent=2)


def generate_review_slides_and_notes() -> None:
    prs = Presentation()
    slides_data = [
        ("Q1 Post-Event Review — Snacks Portfolio", [
            "Dummy prototype review deck used by the GenAI / RAG Insights module.",
            "3 retail chains: FreshMart (RET_A), ValueStop (RET_B), QuickPick (RET_C).",
            "Key theme: 60%+ of legacy deep-discount + display events failed to break even.",
        ]),
        ("PER_SLIDE_01 | Roasted Almonds (SKU_06) — Avoid Deep Displays", [
            "Running 25% off + display + feature on Roasted Almonds at FreshMart (RET_A) lost money.",
            "Shoppers buying premium almonds are less price-sensitive (-1.55 elasticity).",
            "Fixed display and feature fees wiped out incremental gross profit.",
        ]),
        ("PER_SLIDE_02 | Chips Cannibalization — Classic vs. Spicy Masala", [
            "Promoting Classic Salted Chips (SKU_01) and Spicy Masala Chips (SKU_02) in the same week severely cannibalized Classic Salted.",
            "Same pattern observed between Cheese Crackers (SKU_04) and Herb Crackers (SKU_05).",
            "Recommendation: enforce strict no-substitute-overlap rule per store and week.",
        ]),
        ("PER_SLIDE_03 | QuickPick (RET_C) Margin Floor & Depth Cap", [
            "A 25% TPR on SKU_01 at QuickPick violated the 20% contract depth cap and pushed retailer margin to 23.3% (below 25% floor).",
            "At 20% TPR, QuickPick margin lands cleanly on 25.0% and generates strong ROI.",
            "Holiday spikes (Big Game Weekend) boost chips baseline ~22% — separate holiday lift from promo lift.",
        ]),
    ]
    for title, bullets in slides_data:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        tf = slide.shapes.placeholders[1].text_frame
        tf.clear()
        for idx, b in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = b
            p.font.size = Pt(18)
    prs.save(os.path.join(REV_DIR, "Q1_Post_Event_Review.pptx"))

    notes_text = """# Planner Notes — FY 2026 Post-Event Takeaways

## NOTE_01 | Classic Salted Chips (SKU_01) at FreshMart (RET_A)
Classic Salted Chips responds strongly to clean 20-25% TPR during Big Game Weekend without paying fixed end-cap display fees. Watch out for post-promo pantry loading in the 2 weeks after deep discounts.

## NOTE_02 | ValueStop (RET_B) Deep TPR Performance
ValueStop permits up to 30% discount depth with 72% scan-back funding, keeping retailer margin well above the 18% floor. Clean TPR events outperform Display+Feature bundles on smaller SKUs.

## NOTE_03 | Shipments vs POS Sell-Out Warning
Retailers forward-buy stock one week ahead of scheduled promotions (+17% to +20% shipment spike). Always forecast consumer demand on POS sell-out, never raw shipments.

## NOTE_04 | QuickPick (RET_C) Store Capacity
QuickPick convenience stores only hold 2 active promo slots per week with strict 25% margin floor and 20% max discount. Never stack Party Pack + Classic Salted + Cheese Crackers in the same week.
"""
    with open(os.path.join(REV_DIR, "planner_notes.md"), "w", encoding="utf-8") as f:
        f.write(notes_text)


def main():
    print("Generating aligned prototype dummy data (all 7 inputs)...")
    sku_df = pd.DataFrame(SKUS, columns=SKU_COLS)
    sku_df["mfg_unit_gp"] = (sku_df["wholesale_price"] - sku_df["mfg_cogs"]).round(4)
    sku_df.to_csv(os.path.join(OUT_DIR, "sku_master.csv"), index=False)

    # 5. Holiday calendar (52 hist + 8 planning weeks = 60 weeks)
    start = pd.Timestamp("2026-01-05")
    hol_map = {
        6: ("Big Game Weekend", 0.22),
        14: ("Spring Festival", 0.14),
        21: ("Long Weekend", 0.16),
        26: ("Summer Peak", 0.20),
        35: ("Labor Weekend", 0.15),
        43: ("Halloween Week", 0.18),
        47: ("Thanksgiving Week", 0.26),
        51: ("Year-End Holiday", 0.30),
        58: ("Big Game Weekend", 0.22),  # future planning week 58 (wk 6 of 8-wk Q1 plan!)
    }
    hol_rows = []
    for w in range(1, 61):
        d = start + pd.Timedelta(weeks=w - 1)
        hname, hlift = hol_map.get(w, ("None", 0.0))
        hol_rows.append({
            "week_idx": w,
            "week_start": d.strftime("%Y-%m-%d"),
            "week_of_year": ((w - 1) % 52) + 1,
            "is_future": int(w > 52),
            "holiday_name": hname,
            "is_holiday": int(hname != "None"),
            "true_holiday_lift": hlift,
        })
    hol_df = pd.DataFrame(hol_rows)
    hol_df.to_csv(os.path.join(OUT_DIR, "holiday_calendar.csv"), index=False)

    # 4. Competitor prices (syndicated data)
    comp_rows = []
    comp_lookup = {}
    for ret_id in RETAILERS:
        for cat in ["Chips", "Crackers", "Nuts"]:
            for _, hr in hol_df.iterrows():
                w = int(hr["week_idx"])
                rival_promo = int(RNG.random() < (0.28 if hr["is_holiday"] else 0.16))
                c_idx = round(float(RNG.uniform(0.82, 0.90) if rival_promo else RNG.uniform(0.98, 1.03)), 4)
                comp_lookup[(ret_id, cat, w)] = c_idx
                comp_rows.append({
                    "week_idx": w,
                    "week_start": hr["week_start"],
                    "retailer_id": ret_id,
                    "category": cat,
                    "competitor_price_index": c_idx,
                    "competitor_on_promo": rival_promo,
                })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "competitor_prices_syndicated.csv"), index=False)

    # 3. Price & promo history (retailer x sku x 52 hist weeks)
    promo_map = {}
    hist_cal = hol_df[hol_df["is_future"] == 0]
    for ret_id in RETAILERS:
        for _, sr in sku_df.iterrows():
            last_w = -10
            for _, hr in hist_cal.iterrows():
                w = int(hr["week_idx"])
                p = 0.22 + (0.18 if hr["is_holiday"] else 0.0)
                if (w - last_w) >= 2 and RNG.random() < p:
                    oid = OPTIONS[int(RNG.integers(1, len(OPTIONS)))][0]
                    promo_map[(ret_id, sr["sku_id"], w)] = oid
                    last_w = w

    # Seed weeks 1..8 cleanly as "Last Year's 8-week Q1 Plan" with intentional realistic failures!
    for k in list(promo_map.keys()):
        if k[2] <= 8:
            del promo_map[k]
    seeded_ly = [
        ("RET_A", "SKU_01", 2, "TPR_20"),
        ("RET_A", "SKU_01", 3, "DF_25"),    # FAIL cooldown + substitute overlap!
        ("RET_A", "SKU_02", 3, "DISP_20"),  # FAIL substitute overlap!
        ("RET_A", "SKU_06", 4, "DF_25"),    # Negative ROI (almonds + fixed fees)
        ("RET_A", "SKU_03", 6, "TPR_20"),   # Big Game slot 1
        ("RET_A", "SKU_04", 6, "DISP_20"),  # Big Game slot 2
        ("RET_A", "SKU_05", 6, "FEAT_20"),  # Big Game slot 3 -> FAIL slot limit (3>2) & substitute overlap!
        ("RET_B", "SKU_01", 1, "TPR_25"),
        ("RET_B", "SKU_02", 4, "DF_25"),
        ("RET_B", "SKU_06", 5, "DF_25"),    # Negative ROI
        ("RET_B", "SKU_01", 6, "TPR_30"),   # Big Game winner
        ("RET_B", "SKU_04", 8, "FEAT_20"),
        ("RET_C", "SKU_01", 2, "TPR_25"),   # FAIL depth > 20% AND margin < 25%!
        ("RET_C", "SKU_06", 4, "DISP_20"),  # Negative ROI
        ("RET_C", "SKU_02", 6, "TPR_20"),   # Big Game winner
    ]
    for ret_id, sku_id, w, oid in seeded_ly:
        promo_map[(ret_id, sku_id, w)] = oid

    promo_rows = []
    pos_rows = []
    for ret_id, rcfg in RETAILERS.items():
        for _, sr in sku_df.iterrows():
            sku_id = sr["sku_id"]
            sister = SISTER_MAP.get(sku_id)
            lag1, lag2 = 0.0, 0.0
            for _, hr in hist_cal.iterrows():
                w = int(hr["week_idx"])
                oid = promo_map.get((ret_id, sku_id, w), "NONE")
                _, mech, depth, disp, feat = OPT_MAP[oid]
                sis_oid = promo_map.get((ret_id, sister, w), "NONE") if sister else "NONE"
                sis_depth = OPT_MAP[sis_oid][2]
                next_oid = promo_map.get((ret_id, sku_id, w + 1), "NONE")
                lead1 = OPT_MAP[next_oid][2]
                comp_idx = comp_lookup[(ret_id, sr["category"], w)]
                p_reg = float(sr["reg_retail_price"])
                p_act = round(p_reg * (1.0 - depth), 2)

                promo_rows.append({
                    "week_idx": w,
                    "week_start": hr["week_start"],
                    "retailer_id": ret_id,
                    "sku_id": sku_id,
                    "reg_retail_price": p_reg,
                    "actual_retail_price": p_act,
                    "is_promo": int(depth > 0),
                    "option_id": oid,
                    "mechanic": mech,
                    "promo_depth": depth,
                    "is_display": disp,
                    "is_feature": feat,
                    "sister_promo_depth": sis_depth,
                    "lead1_promo_depth": lead1,
                    "lag1_promo_depth": lag1,
                    "lag2_promo_depth": lag2,
                })

                # 1. Generate store-level POS sell-out!
                seasonal = 1.0 + 0.10 * np.sin(2 * np.pi * (int(hr["week_of_year"]) - 8) / 52.0)
                hol_mult = 1.0 + float(hr["true_holiday_lift"])
                log_own = float(sr["true_own_elast"]) * np.log(1.0 - depth) if depth > 0 else 0.0
                log_disp = np.log(1.0 + float(sr["true_disp_lift"])) * disp
                log_feat = np.log(1.0 + float(sr["true_feat_lift"])) * feat
                log_sis = float(sr["true_sister_cross"]) * np.log(1.0 - sis_depth) if sis_depth > 0 else 0.0
                dip_k = float(sr["pantry_dip_rate"]) * abs(float(sr["true_own_elast"])) * 0.42
                log_dip = -dip_k * (0.65 * lag1 + 0.35 * lag2) - 0.12 * lead1
                log_comp = 0.30 * np.log(comp_idx)

                for st_id in rcfg["stores"]:
                    base_st = float(sr["base_store_wk_units"]) * rcfg["store_mult"][st_id] * seasonal * hol_mult
                    noise = float(RNG.normal(0.0, 0.06))
                    units = max(5, int(round(np.exp(np.log(base_st) + log_own + log_disp + log_feat + log_sis + log_dip + log_comp + noise))))
                    pos_rows.append({
                        "week_idx": w,
                        "week_start": hr["week_start"],
                        "retailer_id": ret_id,
                        "store_id": st_id,
                        "sku_id": sku_id,
                        "category": sr["category"],
                        "pos_units": units,
                        "pos_revenue": round(units * p_act, 2),
                        "true_baseline_units": round(base_st, 1),
                    })

                lag2, lag1 = lag1, depth

    promo_df = pd.DataFrame(promo_rows)
    pos_df = pd.DataFrame(pos_rows)
    promo_df.to_csv(os.path.join(OUT_DIR, "price_promo_history.csv"), index=False)
    pos_df.to_csv(os.path.join(OUT_DIR, "pos_sellout_sku_store_week.csv"), index=False)

    # 2. Shipments (forward-buy buffered 1 week before promo!)
    merged_ship = pos_df[["week_idx", "week_start", "retailer_id", "store_id", "sku_id", "pos_units"]].merge(
        promo_df[["week_idx", "retailer_id", "sku_id", "lead1_promo_depth"]],
        on=["week_idx", "retailer_id", "sku_id"],
    )
    buf = 1.0 + 0.19 * (merged_ship["lead1_promo_depth"] > 0).astype(float) + RNG.normal(0.0, 0.06, len(merged_ship))
    ship_df = merged_ship[["week_idx", "week_start", "retailer_id", "store_id", "sku_id"]].copy()
    ship_df["shipped_units"] = np.maximum(0, np.round(merged_ship["pos_units"] * buf)).astype(int)
    ship_df.to_csv(os.path.join(OUT_DIR, "shipments_weekly.csv"), index=False)

    # 6. Real retailer agreement PDFs + extracted JSON
    generate_contract_pdfs()
    # 7. Real PPTX post-event review slides + planner notes
    generate_review_slides_and_notes()

    print(f"Done! Created prototype_data/ with:")
    print(f"  - pos_sellout_sku_store_week.csv: {len(pos_df):,} rows (6 SKUs x 6 stores x 52 wks)")
    print(f"  - shipments_weekly.csv          : {len(ship_df):,} rows")
    print(f"  - price_promo_history.csv       : {len(promo_df):,} rows")
    print(f"  - competitor_prices_syndicated  : {len(comp_df):,} rows")
    print(f"  - holiday_calendar.csv          : {len(hol_df):,} rows (52 hist + 8 plan wks)")
    print(f"  - retailer_agreements/*.pdf     : 3 real PDFs + contracts_extracted.json")
    print(f"  - post_event_reviews/           : Q1_Post_Event_Review.pptx (4 slides) + planner_notes.md")


if __name__ == "__main__":
    main()

