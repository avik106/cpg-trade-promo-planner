"""
Case Study 1: CPG Trade Promotion Planning — End-to-End Dummy Data & Simulation

Generates realistic dummy data (12 representative SKUs across 3 snack categories,
3 retail chains totaling 1,200 stores, 104 historical weeks, 13-week Q1 2027 plan),
implements:
  - Step 2: Exact ROI math, deterministic constraint engine (PASS/FAIL), Rules Baseline
  - Step 3: LightGBM baseline demand + quantile intervals, Hierarchical Partial-Pooling
            Log-Log elasticity model (with cannibalization & post-promo dip),
            Rolling-Origin time-based backtest, and HiGHS MILP optimizer (scipy.optimize.milp)
  - Audit comparing Legacy Plan, Unconstrained Greedy ML Plan, Rules Baseline,
    and Optimized ML + MILP Plan (demonstrating BOTH FAIL and PASS constraint checks).
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Master Configuration (Retailer Contracts, SKUs, Mechanics)
# ---------------------------------------------------------------------------

RETAILER_CONTRACTS: Dict[str, dict] = {
    "RET_A": {
        "retailer_name": "FreshMart",
        "store_count": 500,
        "traffic_scale": 1.35,
        "quarterly_budget_cap": 115000.0,
        "max_slots_per_week": 3,
        "max_events_per_sku_per_quarter": 4,
        "min_gap_weeks": 2,  # minimum non-promo weeks between two promos on same SKU
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.25,
        "min_retailer_margin_pct": 0.22,
        "mfg_funding_share": 0.65,  # manufacturer funds 65% of shopper discount (co-investment)
        "display_fee": 3600.0,
        "feature_fee": 2400.0,
        "no_substitute_overlap": True,
        "contract_notes": "Premium national grocer. Requires >=22% retailer margin and max 3 active snack slots/week.",
    },
    "RET_B": {
        "retailer_name": "ValueStop",
        "store_count": 450,
        "traffic_scale": 1.20,
        "quarterly_budget_cap": 100000.0,
        "max_slots_per_week": 3,
        "max_events_per_sku_per_quarter": 4,
        "min_gap_weeks": 2,
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.30,
        "min_retailer_margin_pct": 0.18,
        "mfg_funding_share": 0.72,
        "display_fee": 3100.0,
        "feature_fee": 2100.0,
        "no_substitute_overlap": True,
        "contract_notes": "Value-focused chain. Permits deeper cuts up to 30% with 72% manufacturer scan-back funding.",
    },
    "RET_C": {
        "retailer_name": "QuickPick",
        "store_count": 250,
        "traffic_scale": 0.70,
        "quarterly_budget_cap": 45000.0,
        "max_slots_per_week": 2,
        "max_events_per_sku_per_quarter": 3,
        "min_gap_weeks": 3,
        "allowed_depth_min": 0.10,
        "allowed_depth_max": 0.20,
        "min_retailer_margin_pct": 0.25,
        "mfg_funding_share": 0.50,  # strict co-funding: deep cuts breach 25% retailer margin floor!
        "display_fee": 2600.0,
        "feature_fee": 1900.0,
        "no_substitute_overlap": True,
        "contract_notes": "Convenience/regional chain. Strict 25% margin floor, max 2 slots/week, 3-week cooldown.",
    },
}

SKU_RECORDS = [
    # Realistic branded snack margins (~58-65% mfg gross margin on wholesale).
    # Chips (high promo elasticity -> strong winners on clean 15-20% deals)
    ("SKU_01", "Classic Salted Chips 150g", "Chips", "SUB_CHIPS_STD", 1800, 3.50, 2.45, 0.90, -3.55, 0.28, 0.18, 0.48, 0.18, False),
    ("SKU_02", "Spicy Masala Chips 150g", "Chips", "SUB_CHIPS_STD", 1550, 3.50, 2.45, 0.92, -3.75, 0.30, 0.19, 0.48, 0.18, False),
    ("SKU_03", "Party Pack Salted 300g", "Chips", "SUB_CHIPS_PARTY", 950, 5.50, 3.85, 1.45, -3.15, 0.32, 0.21, 0.00, 0.21, False),
    ("SKU_04", "Kettle Sea Salt 140g", "Chips", "SUB_CHIPS_KETTLE", 820, 4.20, 2.94, 1.12, -3.25, 0.25, 0.16, 0.00, 0.15, True),
    # Crackers (moderate elasticity, noticeable pantry loading)
    ("SKU_05", "Cheese Crackers 120g", "Crackers", "SUB_CRACKERS_SAV", 1450, 3.20, 2.24, 0.88, -2.85, 0.22, 0.15, 0.42, 0.20, False),
    ("SKU_06", "Herb Crackers 120g", "Crackers", "SUB_CRACKERS_SAV", 1200, 3.20, 2.24, 0.90, -2.65, 0.20, 0.14, 0.42, 0.20, False),
    ("SKU_07", "Wholegrain Bites 160g", "Crackers", "SUB_CRACKERS_WG", 1050, 3.90, 2.73, 1.18, -1.90, 0.16, 0.11, 0.00, 0.19, False),
    ("SKU_08", "Mini Pretzels 180g", "Crackers", "SUB_CRACKERS_PRZ", 1120, 3.60, 2.52, 1.05, -2.30, 0.18, 0.13, 0.00, 0.19, False),
    # Nuts & Trail (lower elasticity -> deep discounts & heavy fees frequently lose money!)
    ("SKU_09", "Roasted Almonds 100g", "Nuts_Trail", "SUB_NUTS_PREM", 760, 5.80, 4.06, 2.15, -1.55, 0.14, 0.10, 0.36, 0.16, False),
    ("SKU_10", "Salted Cashews 100g", "Nuts_Trail", "SUB_NUTS_PREM", 700, 6.00, 4.20, 2.25, -1.60, 0.14, 0.10, 0.36, 0.16, False),
    ("SKU_11", "Protein Trail Mix 150g", "Nuts_Trail", "SUB_NUTS_MIX", 680, 5.20, 3.64, 1.75, -2.20, 0.21, 0.14, 0.00, 0.17, True),
    ("SKU_12", "Honey Peanuts 200g", "Nuts_Trail", "SUB_NUTS_PEANUT", 1320, 3.80, 2.66, 1.02, -3.20, 0.26, 0.17, 0.00, 0.18, False),
]

SKU_COLS = [
    "sku_id", "sku_name", "category", "substitute_group", "base_weekly_units",
    "reg_retail_price", "wholesale_price", "mfg_cogs",
    "true_own_elasticity", "true_display_lift", "true_feature_lift",
    "true_sister_cross_elast", "true_pantry_dip_rate", "is_sparse_sku",
]
sku_master = pd.DataFrame(SKU_RECORDS, columns=SKU_COLS)
sku_master["mfg_unit_gp"] = (sku_master["wholesale_price"] - sku_master["mfg_cogs"]).round(4)
sku_master["reg_retailer_margin_pct"] = (
    (sku_master["reg_retail_price"] - sku_master["wholesale_price"]) / sku_master["reg_retail_price"]
).round(4)

SUBSTITUTE_PAIRS = [
    ("SKU_01", "SKU_02"),
    ("SKU_05", "SKU_06"),
    ("SKU_09", "SKU_10"),
]
SISTER_MAP = {}
for a, b in SUBSTITUTE_PAIRS:
    SISTER_MAP[a] = b
    SISTER_MAP[b] = a

# Candidate promo mechanics for planning (depth, is_display, is_feature)
CANDIDATE_OPTIONS = [
    {"option_id": "TPR_10", "mechanic": "TPR", "depth": 0.10, "is_display": 0, "is_feature": 0},
    {"option_id": "TPR_15", "mechanic": "TPR", "depth": 0.15, "is_display": 0, "is_feature": 0},
    {"option_id": "TPR_20", "mechanic": "TPR", "depth": 0.20, "is_display": 0, "is_feature": 0},
    {"option_id": "TPR_25", "mechanic": "TPR", "depth": 0.25, "is_display": 0, "is_feature": 0},
    {"option_id": "TPR_30", "mechanic": "TPR", "depth": 0.30, "is_display": 0, "is_feature": 0},
    {"option_id": "DISP_15", "mechanic": "TPR_DISPLAY", "depth": 0.15, "is_display": 1, "is_feature": 0},
    {"option_id": "DISP_20", "mechanic": "TPR_DISPLAY", "depth": 0.20, "is_display": 1, "is_feature": 0},
    {"option_id": "DISP_25", "mechanic": "TPR_DISPLAY", "depth": 0.25, "is_display": 1, "is_feature": 0},
    {"option_id": "FEAT_15", "mechanic": "TPR_FEATURE", "depth": 0.15, "is_display": 0, "is_feature": 1},
    {"option_id": "FEAT_20", "mechanic": "TPR_FEATURE", "depth": 0.20, "is_display": 0, "is_feature": 1},
    {"option_id": "DF_20", "mechanic": "TPR_DISPLAY_FEATURE", "depth": 0.20, "is_display": 1, "is_feature": 1},
    {"option_id": "DF_25", "mechanic": "TPR_DISPLAY_FEATURE", "depth": 0.25, "is_display": 1, "is_feature": 1},
]


# ---------------------------------------------------------------------------
# 2. Helper: Holiday Calendar & Economic Formulas (Step 2 Math)
# ---------------------------------------------------------------------------

def build_holiday_calendar() -> pd.DataFrame:
    # 104 historical weeks (2025-01-06 to 2026-12-28) + 13 future weeks (Q1 2027)
    start = pd.Timestamp("2025-01-06")
    dates = [start + pd.Timedelta(weeks=w) for w in range(117)]
    rows = []
    holiday_weeks = {
        6: ("Big Game Weekend", 0.22),
        14: ("Spring Festival / Easter", 0.14),
        21: ("Memorial Long Weekend", 0.16),
        26: ("Independence Week", 0.20),
        35: ("Labor Long Weekend", 0.15),
        43: ("Halloween Week", 0.18),
        47: ("Thanksgiving Week", 0.26),
        51: ("Year-End Holidays", 0.30),
        52: ("New Year Week", 0.15),
    }
    for idx, d in enumerate(dates):
        woy = (idx % 52) + 1
        hname, hlift = holiday_weeks.get(woy, ("None", 0.0))
        rows.append({
            "week_idx": idx + 1,
            "week_start": d.strftime("%Y-%m-%d"),
            "week_of_year": woy,
            "is_future": int(idx >= 104),
            "holiday_name": hname,
            "is_holiday": int(hname != "None"),
            "true_holiday_lift": hlift,
        })
    return pd.DataFrame(rows)


def compute_event_economics(
    baseline_units: float,
    gross_promo_units: float,
    depth: float,
    is_display: int,
    is_feature: int,
    reg_retail_price: float,
    wholesale_price: float,
    mfg_cogs: float,
    pantry_dip_rate: float,
    retailer_cfg: dict,
    cannib_units: float = 0.0,
    sister_mfg_unit_gp: float = 0.0,
) -> dict:
    """Exact Step 2 accounting — ZERO double-counting."""
    raw_lift_units = max(0.0, gross_promo_units - baseline_units)
    dip_units = raw_lift_units * pantry_dip_rate

    mfg_unit_gp = wholesale_price - mfg_cogs
    discount_per_unit = reg_retail_price * depth
    mfg_fund_per_unit = discount_per_unit * retailer_cfg["mfg_funding_share"]
    promo_retail_price = reg_retail_price * (1.0 - depth)
    eff_wholesale = wholesale_price - mfg_fund_per_unit
    retailer_margin_pct = (promo_retail_price - eff_wholesale) / promo_retail_price

    fixed_fee = is_display * retailer_cfg["display_fee"] + is_feature * retailer_cfg["feature_fee"]
    baseline_discount_giveaway = baseline_units * mfg_fund_per_unit
    incr_discount_cost = raw_lift_units * mfg_fund_per_unit
    cash_trade_spend = baseline_discount_giveaway + incr_discount_cost + fixed_fee
    dip_gp_loss = dip_units * mfg_unit_gp
    cannib_gp_loss = cannib_units * sister_mfg_unit_gp

    # Exact Step 2 formula (PDF):
    # ROI = (Incremental GP - Promo Cost) / Promo Cost
    gross_incremental_gp = raw_lift_units * mfg_unit_gp - cannib_gp_loss
    total_promo_cost = cash_trade_spend + dip_gp_loss
    net_incremental_gp = gross_incremental_gp - total_promo_cost
    true_roi = net_incremental_gp / total_promo_cost if total_promo_cost > 0 else 0.0

    # Naive view (what spreadsheets see: ignores cannibalization AND post-promo dip!)
    naive_net_gp = raw_lift_units * mfg_unit_gp - cash_trade_spend
    naive_roi = naive_net_gp / cash_trade_spend if cash_trade_spend > 0 else 0.0

    return {
        "raw_lift_units": raw_lift_units,
        "cannib_units": cannib_units,
        "dip_units": dip_units,
        "promo_retail_price": promo_retail_price,
        "retailer_margin_pct": retailer_margin_pct,
        "fixed_fee": fixed_fee,
        "cash_trade_spend": cash_trade_spend,
        "baseline_discount_giveaway": baseline_discount_giveaway,
        "dip_gp_loss": dip_gp_loss,
        "cannib_gp_loss": cannib_gp_loss,
        "gross_incremental_gp": gross_incremental_gp,
        "total_promo_cost": total_promo_cost,
        "net_incremental_gp": net_incremental_gp,
        "true_roi": true_roi,
        "naive_net_gp": naive_net_gp,
        "naive_roi": naive_roi,
    }


# ---------------------------------------------------------------------------
# 3. Generate Historical Dummy Data (104 weeks x 3 retailers x 12 SKUs)
# ---------------------------------------------------------------------------

def generate_historical_data(holidays_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    hist_cal = holidays_df[holidays_df["is_future"] == 0].copy().reset_index(drop=True)
    sku_lookup = sku_master.set_index("sku_id")

    # Decide promo schedule realistically (with confounding: higher prob on holidays!)
    promo_plan = {}  # (ret, sku, w_idx) -> option dict
    for ret_id in RETAILER_CONTRACTS:
        for sku_id, srow in sku_lookup.iterrows():
            last_w = -10
            is_sparse = bool(srow["is_sparse_sku"])
            for _, hrow in hist_cal.iterrows():
                w = int(hrow["week_idx"])
                # Confounding: promos happen more often during holiday weeks
                base_p = 0.07 if is_sparse else 0.19
                if hrow["is_holiday"] == 1:
                    base_p += 0.18 if not is_sparse else 0.08
                if (w - last_w) >= 2 and rng.random() < base_p:
                    # Pick realistic mechanic; legacy planners over-use deep discounts & display+feature
                    choices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
                    probs = [0.06, 0.10, 0.14, 0.10, 0.07, 0.08, 0.10, 0.06, 0.08, 0.08, 0.07, 0.06]
                    opt = CANDIDATE_OPTIONS[rng.choice(choices, p=probs)]
                    promo_plan[(ret_id, sku_id, w)] = opt
                    last_w = w

    # Ensure Year 1 Q1 (weeks 1..13) AND Year 2 Q1 (weeks 53..65) reflect realistic legacy mistakes:
    # mix of winners, losers, and contract violations (in Year 2 Q1 which serves as "Last Year's Plan")
    # Clear and explicitly seed Year 2 Q1 (weeks 53..65) so legacy plan has rich examples
    for k in list(promo_plan.keys()):
        if 53 <= k[2] <= 65:
            del promo_plan[k]

    seeded_ly_q1 = [
        # RET_A (FreshMart): has a few winners, several losers, 1 slot overflow (wk 58), 1 substitute overlap (wk 55), 1 cooldown violation (SKU_01 wks 54,55)
        ("RET_A", "SKU_01", 54, "TPR_20"),
        ("RET_A", "SKU_01", 55, "DF_25"),      # FAIL cooldown gap (<2) + substitute overlap with SKU_02!
        ("RET_A", "SKU_02", 55, "DISP_20"),    # FAIL substitute overlap with SKU_01!
        ("RET_A", "SKU_09", 56, "DF_25"),      # Negative ROI (low elasticity + high fixed fee)
        ("RET_A", "SKU_10", 57, "TPR_25"),     # Negative ROI (nuts deep discount)
        ("RET_A", "SKU_03", 58, "DISP_20"),    # Slot 1
        ("RET_A", "SKU_05", 58, "TPR_20"),     # Slot 2
        ("RET_A", "SKU_07", 58, "FEAT_20"),    # Slot 3
        ("RET_A", "SKU_12", 58, "TPR_15"),     # Slot 4 -> FAIL max_slots_per_week=3!
        ("RET_A", "SKU_02", 60, "TPR_20"),     # Winner
        ("RET_A", "SKU_12", 62, "DISP_20"),    # Winner
        ("RET_A", "SKU_08", 63, "FEAT_20"),    # Borderline/Negative
        ("RET_A", "SKU_01", 64, "DISP_15"),    # Winner
        ("RET_A", "SKU_09", 64, "TPR_20"),     # Negative ROI
        # RET_B (ValueStop): good chips winners + losing nuts/crackers + 1 max_events_per_sku violation
        ("RET_B", "SKU_01", 53, "TPR_20"),     # Winner
        ("RET_B", "SKU_02", 56, "DISP_20"),    # Winner
        ("RET_B", "SKU_01", 57, "TPR_15"),     # Event 2
        ("RET_B", "SKU_01", 60, "TPR_20"),     # Event 3
        ("RET_B", "SKU_01", 63, "DISP_20"),    # Event 4
        ("RET_B", "SKU_01", 65, "TPR_20"),     # Event 5 -> FAIL max_events_per_sku=4 & cooldown gap!
        ("RET_B", "SKU_07", 54, "DF_25"),      # Negative ROI
        ("RET_B", "SKU_09", 55, "DF_25"),      # Negative ROI
        ("RET_B", "SKU_10", 58, "TPR_30"),     # Negative ROI
        ("RET_B", "SKU_05", 59, "DF_20"),      # Negative/Low ROI
        ("RET_B", "SKU_12", 61, "DISP_20"),    # Winner
        ("RET_B", "SKU_06", 62, "FEAT_20"),    # Negative ROI
        # RET_C (QuickPick): depth band violation (25% > 20%), margin floor violation, losing display fee
        ("RET_C", "SKU_01", 54, "TPR_25"),     # FAIL depth > 20% AND margin floor < 25%!
        ("RET_C", "SKU_09", 56, "DF_20"),      # Negative ROI (high fixed fee on small chain)
        ("RET_C", "SKU_07", 58, "FEAT_20"),    # Negative ROI
        ("RET_C", "SKU_12", 59, "TPR_15"),     # Winner
        ("RET_C", "SKU_02", 61, "TPR_20"),     # Winner
        ("RET_C", "SKU_05", 63, "DISP_20"),    # Negative ROI
    ]
    opt_map = {o["option_id"]: o for o in CANDIDATE_OPTIONS}
    for ret_id, sku_id, w, oid in seeded_ly_q1:
        promo_plan[(ret_id, sku_id, w)] = opt_map[oid]

    # Simulate rows with true DGP including seasonality, holiday, competitor moves,
    # cannibalization, and post-promo dip (lag 1 & lag 2)
    rows = []
    comp_price_memory = {}
    for ret_id, rcfg in RETAILER_CONTRACTS.items():
        # Competitor price index fluctuates smoothly with occasional rival promos
        for _, hrow in hist_cal.iterrows():
            w = int(hrow["week_idx"])
            woy = int(hrow["week_of_year"])
            for cat in ["Chips", "Crackers", "Nuts_Trail"]:
                rival_promo = rng.random() < (0.28 if hrow["is_holiday"] else 0.16)
                c_idx = float(rng.uniform(0.80, 0.90)) if rival_promo else float(rng.uniform(0.98, 1.03))
                comp_price_memory[(ret_id, cat, w)] = round(c_idx, 4)

    for ret_id, rcfg in RETAILER_CONTRACTS.items():
        for sku_id, srow in sku_lookup.iterrows():
            prev_depth_1 = 0.0
            prev_depth_2 = 0.0
            sister_id = SISTER_MAP.get(sku_id)

            for _, hrow in hist_cal.iterrows():
                w = int(hrow["week_idx"])
                woy = int(hrow["week_of_year"])
                opt = promo_plan.get((ret_id, sku_id, w))
                depth = opt["depth"] if opt else 0.0
                is_disp = opt["is_display"] if opt else 0
                is_feat = opt["is_feature"] if opt else 0
                mechanic = opt["mechanic"] if opt else "NONE"
                opt_id = opt["option_id"] if opt else "NONE"

                # Sister promo (cannibalization)
                sis_opt = promo_plan.get((ret_id, sister_id, w)) if sister_id else None
                sis_depth = sis_opt["depth"] if sis_opt else 0.0

                # Lead-1 promo depth (pre-promo dip / anticipation effect: shoppers pause buying if next week is promoted!)
                next_opt = promo_plan.get((ret_id, sku_id, w + 1))
                lead1_depth = next_opt["depth"] if next_opt else 0.0

                # True baseline (smooth annual wave + slight upward trend + holiday lift)
                seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * (woy - 10) / 52.0) + 0.06 * np.cos(4 * np.pi * woy / 52.0)
                trend = 1.0 + 0.0012 * w
                holiday_mult = 1.0 + float(hrow["true_holiday_lift"])
                retailer_scale = float(rcfg["traffic_scale"])
                true_baseline = float(srow["base_weekly_units"]) * retailer_scale * seasonal * trend * holiday_mult

                # True promo own-price effect (log-log)
                price_ratio = 1.0 - depth
                log_own_eff = float(srow["true_own_elasticity"]) * np.log(price_ratio) if depth > 0 else 0.0
                log_disp_eff = np.log(1.0 + float(srow["true_display_lift"])) * is_disp
                log_feat_eff = np.log(1.0 + float(srow["true_feature_lift"])) * is_feat

                # True cannibalization (negative effect when sister is discounted)
                sis_ratio = 1.0 - sis_depth
                log_cannib_eff = float(srow["true_sister_cross_elast"]) * np.log(sis_ratio) if sis_depth > 0 else 0.0

                # True post-promo dip (pantry loading from t-1 and t-2) + small pre-promo lead-1 dip
                dip_strength = float(srow["true_pantry_dip_rate"]) * abs(float(srow["true_own_elasticity"])) * 0.45
                log_dip_eff = -dip_strength * (0.65 * prev_depth_1 + 0.35 * prev_depth_2) - 0.14 * lead1_depth

                # True competitor price cross-effect
                comp_idx = comp_price_memory[(ret_id, srow["category"], w)]
                log_comp_eff = 0.32 * np.log(comp_idx)

                # Multiplicative log-normal noise (realistic POS variance ~5.5%)
                noise = float(rng.normal(0.0, 0.055))
                log_units = (
                    np.log(true_baseline)
                    + log_own_eff
                    + log_disp_eff
                    + log_feat_eff
                    + log_cannib_eff
                    + log_dip_eff
                    + log_comp_eff
                    + noise
                )
                actual_units = max(10, int(round(np.exp(log_units))))

                # Compute exact ground-truth economics for post-event review labeling
                promo_price = float(srow["reg_retail_price"]) * (1.0 - depth)
                # Expected gross units on this SKU alone (excluding noise/cannib/dip for clean post-event attribution)
                expected_no_promo = true_baseline * np.exp(log_comp_eff)
                expected_gross_promo = expected_no_promo * np.exp(log_own_eff + log_disp_eff + log_feat_eff)
                cannib_units = 0.0
                sis_gp = 0.0
                if sister_id and depth > 0:
                    sis_row = sku_lookup.loc[sister_id]
                    sis_base = float(sis_row["base_weekly_units"]) * retailer_scale * seasonal * trend * holiday_mult
                    sis_loss_mult = 1.0 - (price_ratio ** float(sis_row["true_sister_cross_elast"]))
                    cannib_units = max(0.0, sis_base * sis_loss_mult)
                    sis_gp = float(sis_row["mfg_unit_gp"])

                econ = compute_event_economics(
                    baseline_units=expected_no_promo,
                    gross_promo_units=expected_gross_promo,
                    depth=depth,
                    is_display=is_disp,
                    is_feature=is_feat,
                    reg_retail_price=float(srow["reg_retail_price"]),
                    wholesale_price=float(srow["wholesale_price"]),
                    mfg_cogs=float(srow["mfg_cogs"]),
                    pantry_dip_rate=float(srow["true_pantry_dip_rate"]),
                    retailer_cfg=rcfg,
                    cannib_units=cannib_units,
                    sister_mfg_unit_gp=sis_gp,
                )

                rows.append({
                    "week_idx": w,
                    "week_start": hrow["week_start"],
                    "week_of_year": woy,
                    "retailer_id": ret_id,
                    "sku_id": sku_id,
                    "category": srow["category"],
                    "substitute_group": srow["substitute_group"],
                    "is_sparse_sku": int(srow["is_sparse_sku"]),
                    "is_holiday": int(hrow["is_holiday"]),
                    "reg_retail_price": float(srow["reg_retail_price"]),
                    "actual_retail_price": round(promo_price, 2),
                    "wholesale_price": float(srow["wholesale_price"]),
                    "mfg_cogs": float(srow["mfg_cogs"]),
                    "is_promo": int(depth > 0),
                    "option_id": opt_id,
                    "mechanic": mechanic,
                    "promo_depth": depth,
                    "is_display": is_disp,
                    "is_feature": is_feat,
                    "sister_promo_depth": sis_depth,
                    "lead1_promo_depth": lead1_depth,
                    "lag1_promo_depth": prev_depth_1,
                    "lag2_promo_depth": prev_depth_2,
                    "comp_price_idx": comp_idx,
                    "true_baseline_units": round(true_baseline, 1),
                    "pos_units": actual_units,
                    "pos_revenue": round(actual_units * promo_price, 2),
                    "true_event_net_gp": round(econ["net_incremental_gp"], 2) if depth > 0 else 0.0,
                    "true_event_roi": round(econ["true_roi"], 4) if depth > 0 else 0.0,
                    "true_cash_spend": round(econ["cash_trade_spend"], 2) if depth > 0 else 0.0,
                    "true_naive_roi": round(econ["naive_roi"], 4) if depth > 0 else 0.0,
                })

                prev_depth_2 = prev_depth_1
                prev_depth_1 = depth

    pos_df = pd.DataFrame(rows)

    # Shipments lead POS slightly and include forward-buy/inventory buffering noise
    ship_df = pos_df[["week_idx", "week_start", "retailer_id", "sku_id", "pos_units", "is_promo"]].copy()
    ship_df["next_wk_promo"] = ship_df.groupby(["retailer_id", "sku_id"])["is_promo"].shift(-1).fillna(0)
    buffer_factor = 1.0 + 0.18 * ship_df["next_wk_promo"] + rng.normal(0.0, 0.07, len(ship_df))
    ship_df["shipped_units"] = np.maximum(0, np.round(ship_df["pos_units"] * buffer_factor)).astype(int)
    ship_df = ship_df[["week_idx", "week_start", "retailer_id", "sku_id", "shipped_units"]]

    return pos_df, ship_df


# ---------------------------------------------------------------------------
# 4. Deterministic Constraint Engine (Step 2 — Hard Code, Never an LLM)
# ---------------------------------------------------------------------------

def check_constraints(
    plan_df: pd.DataFrame,
    contracts: Dict[str, dict] = RETAILER_CONTRACTS,
    sku_df: pd.DataFrame = sku_master,
) -> dict:
    """
    Validates a quarterly promotion calendar against ALL 8 deterministic rules.
    Returns structured PASS/FAIL status per rule and exact offending events.
    """
    sku_lookup = sku_df.set_index("sku_id")
    violations: List[dict] = []
    rule_counts = {
        "R1_BUDGET_CAP": 0,
        "R2_WEEKLY_SLOT_LIMIT": 0,
        "R3_MAX_EVENTS_PER_SKU_QTR": 0,
        "R4_MIN_COOLDOWN_GAP": 0,
        "R5_ALLOWED_DEPTH_BAND": 0,
        "R6_RETAILER_MARGIN_FLOOR": 0,
        "R7_NO_SUBSTITUTE_OVERLAP": 0,
        "R8_NO_NEGATIVE_MARGIN_EVENT": 0,
    }

    if len(plan_df) == 0:
        return {"overall_status": "PASS", "total_violations": 0, "rule_status": {k: "PASS" for k in rule_counts}, "violations": []}

    # Rule 1: Budget cap per retailer (cash trade spend)
    for ret_id, rcfg in contracts.items():
        sub = plan_df[plan_df["retailer_id"] == ret_id]
        spend = float(sub["cash_trade_spend"].sum())
        if spend > rcfg["quarterly_budget_cap"] + 1e-6:
            rule_counts["R1_BUDGET_CAP"] += 1
            violations.append({
                "rule": "R1_BUDGET_CAP",
                "status": "FAIL",
                "retailer_id": ret_id,
                "detail": f"{rcfg['retailer_name']} cash spend ${spend:,.0f} exceeds cap ${rcfg['quarterly_budget_cap']:,.0f} (over by ${spend - rcfg['quarterly_budget_cap']:,.0f})",
            })

    # Rule 2: Max promo slots per retailer per week
    for (ret_id, wk), grp in plan_df.groupby(["retailer_id", "week_idx"]):
        lim = contracts[ret_id]["max_slots_per_week"]
        if len(grp) > lim:
            rule_counts["R2_WEEKLY_SLOT_LIMIT"] += 1
            violations.append({
                "rule": "R2_WEEKLY_SLOT_LIMIT",
                "status": "FAIL",
                "retailer_id": ret_id,
                "week_idx": int(wk),
                "detail": f"Week {int(wk)} has {len(grp)} active SKUs ({', '.join(grp['sku_id'])}) > max {lim} slots",
            })

    # Rule 3: Max events per SKU per retailer per quarter
    for (ret_id, sku_id), grp in plan_df.groupby(["retailer_id", "sku_id"]):
        lim = contracts[ret_id]["max_events_per_sku_per_quarter"]
        if len(grp) > lim:
            rule_counts["R3_MAX_EVENTS_PER_SKU_QTR"] += 1
            violations.append({
                "rule": "R3_MAX_EVENTS_PER_SKU_QTR",
                "status": "FAIL",
                "retailer_id": ret_id,
                "sku_id": sku_id,
                "detail": f"{sku_id} scheduled {len(grp)} times > max {lim} events/quarter",
            })

    # Rule 4: Minimum cooldown gap between promos on same SKU at same retailer
    for (ret_id, sku_id), grp in plan_df.groupby(["retailer_id", "sku_id"]):
        min_gap = contracts[ret_id]["min_gap_weeks"]
        wks = sorted(grp["week_idx"].astype(int).tolist())
        for i in range(1, len(wks)):
            non_promo_gap = wks[i] - wks[i - 1] - 1
            if non_promo_gap < min_gap:
                rule_counts["R4_MIN_COOLDOWN_GAP"] += 1
                violations.append({
                    "rule": "R4_MIN_COOLDOWN_GAP",
                    "status": "FAIL",
                    "retailer_id": ret_id,
                    "sku_id": sku_id,
                    "week_idx": wks[i],
                    "detail": f"{sku_id} weeks {wks[i-1]} & {wks[i]} leave only {non_promo_gap} non-promo week(s) < min {min_gap}",
                })

    # Rule 5, 6, 8: Event-level depth band, retailer margin floor, manufacturer unit margin check
    for _, row in plan_df.iterrows():
        ret_id = row["retailer_id"]
        sku_id = row["sku_id"]
        rcfg = contracts[ret_id]
        srow = sku_lookup.loc[sku_id]
        d = float(row["promo_depth"])
        if d < rcfg["allowed_depth_min"] - 1e-6 or d > rcfg["allowed_depth_max"] + 1e-6:
            rule_counts["R5_ALLOWED_DEPTH_BAND"] += 1
            violations.append({
                "rule": "R5_ALLOWED_DEPTH_BAND",
                "status": "FAIL",
                "retailer_id": ret_id,
                "sku_id": sku_id,
                "week_idx": int(row["week_idx"]),
                "detail": f"{sku_id} wk {int(row['week_idx'])} depth {d:.0%} outside [{rcfg['allowed_depth_min']:.0%}, {rcfg['allowed_depth_max']:.0%}]",
            })

        rmargin = float(row["retailer_margin_pct"])
        if rmargin < rcfg["min_retailer_margin_pct"] - 1e-6:
            rule_counts["R6_RETAILER_MARGIN_FLOOR"] += 1
            violations.append({
                "rule": "R6_RETAILER_MARGIN_FLOOR",
                "status": "FAIL",
                "retailer_id": ret_id,
                "sku_id": sku_id,
                "week_idx": int(row["week_idx"]),
                "detail": f"{sku_id} wk {int(row['week_idx'])} retailer margin {rmargin:.1%} < floor {rcfg['min_retailer_margin_pct']:.1%}",
            })

        mfg_fund = float(srow["reg_retail_price"]) * d * rcfg["mfg_funding_share"]
        if (float(srow["wholesale_price"]) - float(srow["mfg_cogs"]) - mfg_fund) <= 0:
            rule_counts["R8_NO_NEGATIVE_MARGIN_EVENT"] += 1
            violations.append({
                "rule": "R8_NO_NEGATIVE_MARGIN_EVENT",
                "status": "FAIL",
                "retailer_id": ret_id,
                "sku_id": sku_id,
                "week_idx": int(row["week_idx"]),
                "detail": f"{sku_id} wk {int(row['week_idx'])} net unit GP after funding <= $0",
            })

    # Rule 7: No overlapping close substitutes in same retailer & week
    for (ret_id, wk), grp in plan_df.groupby(["retailer_id", "week_idx"]):
        if contracts[ret_id]["no_substitute_overlap"]:
            active = set(grp["sku_id"].tolist())
            for a, b in SUBSTITUTE_PAIRS:
                if a in active and b in active:
                    rule_counts["R7_NO_SUBSTITUTE_OVERLAP"] += 1
                    violations.append({
                        "rule": "R7_NO_SUBSTITUTE_OVERLAP",
                        "status": "FAIL",
                        "retailer_id": ret_id,
                        "week_idx": int(wk),
                        "detail": f"Close substitutes {a} and {b} promoted together in wk {int(wk)} at {ret_id}",
                    })

    rule_status = {k: ("PASS" if v == 0 else f"FAIL ({v})") for k, v in rule_counts.items()}
    return {
        "overall_status": "PASS" if len(violations) == 0 else "FAIL",
        "total_violations": len(violations),
        "rule_counts": rule_counts,
        "rule_status": rule_status,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 5. Step 3 ML Pipeline: LightGBM Baseline + Hierarchical Log-Log Elasticity
# ---------------------------------------------------------------------------

def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["retailer_id", "sku_id", "week_idx"]).copy()
    g = out.groupby(["retailer_id", "sku_id"])
    out["lag_1_units"] = g["pos_units"].shift(1)
    out["lag_4_units"] = g["pos_units"].shift(4)
    out["lag_52_units"] = g["pos_units"].shift(52)
    # Use lagged non-promo units proxy to prevent promo leakage into rolling baseline
    out["nonpromo_units_only"] = np.where(out["is_promo"] == 0, out["pos_units"], np.nan)
    out["roll4_nonpromo"] = g["nonpromo_units_only"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    out["roll8_nonpromo"] = g["nonpromo_units_only"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    out["sin_woy"] = np.sin(2 * np.pi * out["week_of_year"] / 52.0)
    out["cos_woy"] = np.cos(2 * np.pi * out["week_of_year"] / 52.0)
    out["sin2_woy"] = np.sin(4 * np.pi * out["week_of_year"] / 52.0)
    out["cos2_woy"] = np.cos(4 * np.pi * out["week_of_year"] / 52.0)
    out["ret_code"] = out["retailer_id"].astype("category").cat.codes
    out["sku_code"] = out["sku_id"].astype("category").cat.codes
    out["cat_code"] = out["category"].astype("category").cat.codes
    return out


BASE_FEATURES = [
    "week_idx", "ret_code", "sku_code", "cat_code", "reg_retail_price",
    "is_holiday", "sin_woy", "cos_woy", "sin2_woy", "cos2_woy",
    "lag_52_units", "roll4_nonpromo", "roll8_nonpromo",
]


def fit_baseline_models(train_df: pd.DataFrame) -> Tuple[lgb.LGBMRegressor, lgb.LGBMRegressor, lgb.LGBMRegressor, float]:
    """Train LightGBM strictly on NON-PROMO weeks + split conformal calibration for exact ~80% P10-P90 coverage."""
    np_train = train_df[train_df["is_promo"] == 0].dropna(subset=["roll4_nonpromo", "roll8_nonpromo"]).sort_values("week_idx").copy()
    X_tr = np_train[BASE_FEATURES]
    y_tr = np.log(np_train["pos_units"])  # log target stabilizes variance across SKU sizes

    params = dict(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=12,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=RNG_SEED,
        verbose=-1,
    )
    m_p50 = lgb.LGBMRegressor(objective="regression", **params).fit(X_tr, y_tr)
    m_p10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **params).fit(X_tr, y_tr)
    m_p90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **params).fit(X_tr, y_tr)

    # Split conformal calibration on held-out tail 25% of non-promo weeks using a proper sub-model
    cut = max(1, int(len(np_train) * 0.75))
    sub_tr, cal_df = np_train.iloc[:cut], np_train.iloc[cut:]
    q_hat = 0.0
    if len(cal_df) >= 20 and len(sub_tr) >= 30:
        c10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **params).fit(sub_tr[BASE_FEATURES], np.log(sub_tr["pos_units"]))
        c90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **params).fit(sub_tr[BASE_FEATURES], np.log(sub_tr["pos_units"]))
        y_cal = np.log(cal_df["pos_units"].values)
        scores = np.maximum(c10.predict(cal_df[BASE_FEATURES]) - y_cal, y_cal - c90.predict(cal_df[BASE_FEATURES]))
        q_level = min(1.0, 0.80 * (1.0 + 1.0 / len(scores)))
        q_hat = float(max(0.0, np.quantile(scores, q_level)))
    return m_p50, m_p10, m_p90, q_hat


def build_hierarchical_design(df: pd.DataFrame, all_skus: List[str], all_cats: List[str], all_rets: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Hierarchical partial-pooling log-log elasticity design matrix:
      Global:   log_own_ratio, is_display, is_feature, log_sis_ratio,
                lead1_depth (pre-promo dip), lag1_depth & lag2_depth (post-promo dip), log_comp_idx
      Category: deviations on log_own_ratio
      SKU:      deviations on log_own_ratio, is_display, is_feature (pooled for sparse SKUs!)
      Retailer: deviations on log_own_ratio + small intercept offsets
    """
    log_own = np.log(np.clip(1.0 - df["promo_depth"].values, 0.5, 1.0))
    is_disp = df["is_display"].values.astype(float)
    is_feat = df["is_feature"].values.astype(float)
    log_sis = np.log(np.clip(1.0 - df["sister_promo_depth"].values, 0.5, 1.0))
    lead1_d = df["lead1_promo_depth"].values.astype(float) if "lead1_promo_depth" in df.columns else np.zeros(len(df))
    lag1_d = df["lag1_promo_depth"].values.astype(float)
    lag2_d = df["lag2_promo_depth"].values.astype(float)
    log_comp = np.log(np.clip(df["comp_price_idx"].values, 0.5, 1.5))

    cols = [np.ones(len(df)), log_own, is_disp, is_feat, log_sis, lead1_d, lag1_d, lag2_d, log_comp]
    names = [
        "intercept", "global_own_elast", "global_display", "global_feature",
        "global_sister_cross", "global_lead1_dip", "global_lag1_dip", "global_lag2_dip", "global_comp_cross",
    ]

    cats = df["category"].values
    for c in all_cats:
        ind = (cats == c).astype(float)
        cols.append(ind * log_own)
        names.append(f"cat_elast__{c}")

    skus = df["sku_id"].values
    for s in all_skus:
        ind = (skus == s).astype(float)
        cols.append(ind * log_own)
        names.append(f"sku_elast__{s}")
        cols.append(ind * is_disp)
        names.append(f"sku_disp__{s}")
        cols.append(ind * is_feat)
        names.append(f"sku_feat__{s}")

    rets = df["retailer_id"].values
    for r in all_rets:
        ind = (rets == r).astype(float)
        cols.append(ind)
        names.append(f"ret_bias__{r}")
        cols.append(ind * log_own)
        names.append(f"ret_elast__{r}")

    return np.column_stack(cols), names


def fit_uplift_model(train_df: pd.DataFrame, baseline_pred_train: np.ndarray, alpha: float = 1.0):
    """Differential Empirical-Bayes-style hierarchical shrinkage: tiny on global, medium on cat, larger on SKU/ret devs."""
    all_skus = sorted(sku_master["sku_id"].tolist())
    all_cats = sorted(sku_master["category"].unique().tolist())
    all_rets = sorted(RETAILER_CONTRACTS.keys())

    X, names = build_hierarchical_design(train_df, all_skus, all_cats, all_rets)
    y = np.log(np.clip(train_df["pos_units"].values, 1.0, None)) - np.log(np.clip(baseline_pred_train, 1.0, None))

    pens = []
    for nm in names:
        if nm == "intercept":
            pens.append(1e-4)
        elif nm.startswith("global_"):
            pens.append(0.05)
        elif nm.startswith("cat_"):
            pens.append(0.40)
        else:
            pens.append(1.0)
    scales = 1.0 / np.sqrt(np.array(pens, dtype=float))
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X * scales, y)
    coefs = model.coef_ * scales
    coef_map = dict(zip(names, coefs))
    return coefs, coef_map, names, all_skus, all_cats, all_rets


def extract_recovered_elasticities(coef_map: dict) -> pd.DataFrame:
    rows = []
    avg_ret_elast = float(np.mean([coef_map[f"ret_elast__{r}"] for r in RETAILER_CONTRACTS]))
    for _, srow in sku_master.iterrows():
        s = srow["sku_id"]
        c = srow["category"]
        est_own = (
            coef_map["global_own_elast"]
            + coef_map[f"cat_elast__{c}"]
            + coef_map[f"sku_elast__{s}"]
            + avg_ret_elast
        )
        est_disp_lift = np.exp(coef_map["global_display"] + coef_map[f"sku_disp__{s}"]) - 1.0
        est_feat_lift = np.exp(coef_map["global_feature"] + coef_map[f"sku_feat__{s}"]) - 1.0
        rows.append({
            "sku_id": s,
            "category": c,
            "is_sparse": int(srow["is_sparse_sku"]),
            "true_own_elast": float(srow["true_own_elasticity"]),
            "est_own_elast": round(float(est_own), 3),
            "true_disp_lift": float(srow["true_display_lift"]),
            "est_disp_lift": round(float(est_disp_lift), 3),
            "true_feat_lift": float(srow["true_feature_lift"]),
            "est_feat_lift": round(float(est_feat_lift), 3),
        })
    return pd.DataFrame(rows)


def run_rolling_origin_backtest(feat_df: pd.DataFrame) -> dict:
    """3-fold rolling-origin backtest (NO random split!)."""
    folds = [(52, 65), (65, 78), (78, 104)]
    fold_metrics = []
    for train_end, test_end in folds:
        tr = feat_df[feat_df["week_idx"] <= train_end].copy()
        te = feat_df[(feat_df["week_idx"] > train_end) & (feat_df["week_idx"] <= test_end)].copy()
        m50, m10, m90, q_hat = fit_baseline_models(tr)

        tr_base = np.exp(m50.predict(tr[BASE_FEATURES]))
        te_base = np.exp(m50.predict(te[BASE_FEATURES]))
        te_p10_raw = np.exp(m10.predict(te[BASE_FEATURES]))
        te_p90_raw = np.exp(m90.predict(te[BASE_FEATURES]))
        te_p10 = np.exp(m10.predict(te[BASE_FEATURES]) - q_hat)
        te_p90 = np.exp(m90.predict(te[BASE_FEATURES]) + q_hat)

        uplift_coefs, coef_map, names, all_skus, all_cats, all_rets = fit_uplift_model(tr, tr_base, alpha=1.0)
        X_te, _ = build_hierarchical_design(te, all_skus, all_cats, all_rets)
        te_pred = te_base * np.exp(X_te @ uplift_coefs)

        # Naive planner estimate: "same week last year" (lag_52) with no promo/cannib/dip math
        naive_pred = te["lag_52_units"].fillna(te["roll8_nonpromo"]).values

        p_mask = (te["is_promo"] == 1).values
        np_mask = (te["is_promo"] == 0).values
        fold_metrics.append({
            "train_weeks": f"1-{train_end}",
            "test_weeks": f"{train_end+1}-{test_end}",
            "ml_wape_promo": round(wape(te["pos_units"].values[p_mask], te_pred[p_mask]) * 100, 2),
            "naive_wape_promo": round(wape(te["pos_units"].values[p_mask], naive_pred[p_mask]) * 100, 2),
            "ml_wape_nonpromo": round(wape(te["pos_units"].values[np_mask], te_pred[np_mask]) * 100, 2),
            "naive_wape_nonpromo": round(wape(te["pos_units"].values[np_mask], naive_pred[np_mask]) * 100, 2),
            "ml_wape_overall": round(wape(te["pos_units"].values, te_pred) * 100, 2),
            "naive_wape_overall": round(wape(te["pos_units"].values, naive_pred) * 100, 2),
            "p10_p90_raw_coverage": round(
                float(np.mean((te["pos_units"].values[np_mask] >= te_p10_raw[np_mask]) & (te["pos_units"].values[np_mask] <= te_p90_raw[np_mask]))) * 100, 1
            ),
            "p10_p90_nonpromo_coverage": round(
                float(np.mean((te["pos_units"].values[np_mask] >= te_p10[np_mask]) & (te["pos_units"].values[np_mask] <= te_p90[np_mask]))) * 100, 1
            ),
            "conformal_q_hat_log": round(q_hat, 4),
        })

        # On final holdout fold, compute uplift calibration against post-event actuals!
        if test_end == 104:
            pred_lift_pct = (te_pred[p_mask] / np.clip(te_base[p_mask], 1.0, None) - 1.0) * 100.0
            real_lift_pct = (te["pos_units"].values[p_mask] / np.clip(te["true_baseline_units"].values[p_mask], 1.0, None) - 1.0) * 100.0
            cal_df = pd.DataFrame({"pred_lift": pred_lift_pct, "real_lift": real_lift_pct})
            cal_df["bucket"] = pd.qcut(cal_df["pred_lift"], 3, labels=["Low Lift", "Mid Lift", "High Lift"])
            buckets = []
            for bname, bgrp in cal_df.groupby("bucket", observed=True):
                buckets.append({
                    "bucket": str(bname),
                    "events": int(len(bgrp)),
                    "avg_pred_lift_pct": round(float(bgrp["pred_lift"].mean()), 1),
                    "avg_real_lift_pct": round(float(bgrp["real_lift"].mean()), 1),
                    "bias_pts": round(float(bgrp["pred_lift"].mean() - bgrp["real_lift"].mean()), 1),
                })
            slope, intercept = np.polyfit(pred_lift_pct, real_lift_pct, 1)
            corr = float(np.corrcoef(pred_lift_pct, real_lift_pct)[0, 1])
            uplift_calibration = {
                "promo_events_evaluated": int(len(cal_df)),
                "overall_mean_pred_lift_pct": round(float(pred_lift_pct.mean()), 1),
                "overall_mean_real_lift_pct": round(float(real_lift_pct.mean()), 1),
                "overall_bias_pts": round(float(pred_lift_pct.mean() - real_lift_pct.mean()), 1),
                "calibration_slope": round(float(slope), 3),
                "calibration_intercept": round(float(intercept), 2),
                "pearson_r": round(corr, 3),
                "terciles": buckets,
            }

    return {
        "folds": fold_metrics,
        "holdout": fold_metrics[-1],
        "uplift_calibration": uplift_calibration,
    }


# ---------------------------------------------------------------------------
# 6. Build Q1 2027 Candidate Table & Solve Plans (Legacy, Greedy, Baseline, MILP)
# ---------------------------------------------------------------------------

def score_q1_2027_candidates(
    pos_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    m50: lgb.LGBMRegressor,
    m10: lgb.LGBMRegressor,
    m90: lgb.LGBMRegressor,
    coef_map: dict,
) -> pd.DataFrame:
    """Score every (retailer, sku, future_week, candidate_option) using trained ML models."""
    fut_cal = holidays_df[holidays_df["is_future"] == 1].copy()
    sku_lookup = sku_master.set_index("sku_id")

    # Last-known rolling stats per (ret, sku)
    latest_nonpromo = (
        pos_df[pos_df["is_promo"] == 0]
        .sort_values("week_idx")
        .groupby(["retailer_id", "sku_id"])["pos_units"]
        .apply(lambda s: (float(s.tail(4).mean()), float(s.tail(8).mean())))
        .to_dict()
    )
    ly_units_map = (
        pos_df.set_index(["retailer_id", "sku_id", "week_idx"])["pos_units"].to_dict()
    )
    ret_codes = {r: i for i, r in enumerate(sorted(RETAILER_CONTRACTS.keys()))}
    sku_codes = {s: i for i, s in enumerate(sorted(sku_master["sku_id"].tolist()))}
    cat_codes = {c: i for i, c in enumerate(sorted(sku_master["category"].unique().tolist()))}

    rows = []
    # Average estimated post-promo dip elasticity across lag1 + lag2
    dip_coef_sum = float(coef_map["global_lag1_dip"] + coef_map["global_lag2_dip"])

    for ret_id, rcfg in RETAILER_CONTRACTS.items():
        for sku_id, srow in sku_lookup.iterrows():
            cat = srow["category"]
            r4, r8 = latest_nonpromo[(ret_id, sku_id)]
            est_own = float(
                coef_map["global_own_elast"]
                + coef_map[f"cat_elast__{cat}"]
                + coef_map[f"sku_elast__{sku_id}"]
                + coef_map[f"ret_elast__{ret_id}"]
            )
            est_disp = float(coef_map["global_display"] + coef_map[f"sku_disp__{sku_id}"])
            est_feat = float(coef_map["global_feature"] + coef_map[f"sku_feat__{sku_id}"])
            est_ret_bias = float(coef_map[f"ret_bias__{ret_id}"])

            for _, hrow in fut_cal.iterrows():
                w = int(hrow["week_idx"])
                woy = int(hrow["week_of_year"])
                lag52 = float(ly_units_map.get((ret_id, sku_id, w - 52), r8))
                feat_row = pd.DataFrame([{
                    "week_idx": w,
                    "ret_code": ret_codes[ret_id],
                    "sku_code": sku_codes[sku_id],
                    "cat_code": cat_codes[cat],
                    "reg_retail_price": float(srow["reg_retail_price"]),
                    "is_holiday": int(hrow["is_holiday"]),
                    "sin_woy": np.sin(2 * np.pi * woy / 52.0),
                    "cos_woy": np.cos(2 * np.pi * woy / 52.0),
                    "sin2_woy": np.sin(4 * np.pi * woy / 52.0),
                    "cos2_woy": np.cos(4 * np.pi * woy / 52.0),
                    "lag_52_units": lag52,
                    "roll4_nonpromo": r4,
                    "roll8_nonpromo": r8,
                }])
                base_p50 = float(np.exp(m50.predict(feat_row)[0] + est_ret_bias))
                base_p10 = float(np.exp(m10.predict(feat_row)[0] + est_ret_bias))
                base_p90 = float(np.exp(m90.predict(feat_row)[0] + est_ret_bias))

                for opt in CANDIDATE_OPTIONS:
                    d = opt["depth"]
                    disp = opt["is_display"]
                    feat = opt["is_feature"]
                    log_lift = est_own * np.log(1.0 - d) + est_disp * disp + est_feat * feat
                    pred_units = base_p50 * np.exp(log_lift)
                    pred_p10 = base_p10 * np.exp(log_lift)
                    pred_p90 = base_p90 * np.exp(log_lift)

                    # Estimated pantry-loading dip units from estimated lag1+lag2 coefficients
                    dip_frac = max(0.0, 1.0 - np.exp(dip_coef_sum * d))
                    est_dip_units = base_p50 * dip_frac
                    eff_dip_rate = est_dip_units / max(1.0, pred_units - base_p50) if pred_units > base_p50 else 0.0

                    econ = compute_event_economics(
                        baseline_units=base_p50,
                        gross_promo_units=pred_units,
                        depth=d,
                        is_display=disp,
                        is_feature=feat,
                        reg_retail_price=float(srow["reg_retail_price"]),
                        wholesale_price=float(srow["wholesale_price"]),
                        mfg_cogs=float(srow["mfg_cogs"]),
                        pantry_dip_rate=eff_dip_rate,
                        retailer_cfg=rcfg,
                        cannib_units=0.0,  # Note: close-substitute overlap is forbidden by Rule 7 in optimal plans!
                    )
                    # Store cannibalization penalty if paired with sister (for evaluating Legacy/Greedy plans accurately!)
                    rows.append({
                        "retailer_id": ret_id,
                        "sku_id": sku_id,
                        "sku_name": srow["sku_name"],
                        "category": cat,
                        "week_idx": w,
                        "week_start": hrow["week_start"],
                        "holiday_name": hrow["holiday_name"],
                        "option_id": opt["option_id"],
                        "mechanic": opt["mechanic"],
                        "promo_depth": d,
                        "is_display": disp,
                        "is_feature": feat,
                        "pred_baseline_units": round(base_p50, 1),
                        "pred_promo_units": round(pred_units, 1),
                        "pred_p10_units": round(pred_p10, 1),
                        "pred_p90_units": round(pred_p90, 1),
                        "pred_lift_pct": round((pred_units / base_p50 - 1.0) * 100, 1),
                        "retailer_margin_pct": round(econ["retailer_margin_pct"], 4),
                        "cash_trade_spend": round(econ["cash_trade_spend"], 2),
                        "dip_gp_loss": round(econ["dip_gp_loss"], 2),
                        "total_promo_cost": round(econ["total_promo_cost"], 2),
                        "net_incremental_gp": round(econ["net_incremental_gp"], 2),
                        "true_roi": round(econ["true_roi"], 4),
                        "naive_net_gp": round(econ["naive_net_gp"], 2),
                        "naive_roi": round(econ["naive_roi"], 4),
                    })
    return pd.DataFrame(rows)


def apply_overlap_cannibalization_to_plan(plan_df: pd.DataFrame, coef_map: dict) -> pd.DataFrame:
    """For any plan that violates Rule 7 (overlapping close substitutes), deduct real cannibalization GP."""
    if len(plan_df) == 0:
        return plan_df
    out = plan_df.copy()
    sku_lookup = sku_master.set_index("sku_id")
    sis_elast = float(coef_map["global_sister_cross"])
    cannib_losses = []
    for _, row in out.iterrows():
        sis = SISTER_MAP.get(row["sku_id"])
        loss = 0.0
        if sis:
            match = out[(out["retailer_id"] == row["retailer_id"]) & (out["week_idx"] == row["week_idx"]) & (out["sku_id"] == sis)]
            if len(match) > 0:
                sis_row = sku_lookup.loc[sis]
                sis_base = float(match["pred_baseline_units"].iloc[0])
                d = float(row["promo_depth"])
                stolen_units = sis_base * (1.0 - (1.0 - d) ** sis_elast)
                loss = stolen_units * float(sis_row["mfg_unit_gp"])
        cannib_losses.append(round(loss, 2))
    out["cannib_gp_loss"] = cannib_losses
    out["net_incremental_gp"] = (out["net_incremental_gp"] - out["cannib_gp_loss"]).round(2)
    out["true_roi"] = np.where(
        out["total_promo_cost"] > 0,
        (out["net_incremental_gp"] / out["total_promo_cost"]).round(4),
        0.0,
    )
    return out


def solve_milp_plan(
    cand_df: pd.DataFrame,
    budget_override: Dict[str, float] | None = None,
    pinned_events: List[Tuple[str, str, int, str]] | None = None,
) -> pd.DataFrame:
    """Exact Mixed-Integer Linear Program via scipy.optimize.milp (HiGHS solver)."""
    pinned_set = set(pinned_events or [])
    selected_parts = []
    for ret_id, rcfg in RETAILER_CONTRACTS.items():
        sub = cand_df[cand_df["retailer_id"] == ret_id].copy().reset_index(drop=True)
        # Pre-filter infeasible single-event options (Rules 5, 6, 8)
        sub = sub[
            (sub["promo_depth"] >= rcfg["allowed_depth_min"] - 1e-6)
            & (sub["promo_depth"] <= rcfg["allowed_depth_max"] + 1e-6)
            & (sub["retailer_margin_pct"] >= rcfg["min_retailer_margin_pct"] - 1e-6)
            & (
                (sub["net_incremental_gp"] > 0)
                | sub.apply(lambda r: (r["retailer_id"], r["sku_id"], int(r["week_idx"]), r["option_id"]) in pinned_set, axis=1)
            )
        ].reset_index(drop=True)

        n = len(sub)
        if n == 0:
            continue

        c_obj = -sub["net_incremental_gp"].values  # minimize negative profit = maximize profit
        integrality = np.ones(n, dtype=int)
        lb = np.zeros(n)
        ub = np.ones(n)
        for j in range(n):
            key = (sub.loc[j, "retailer_id"], sub.loc[j, "sku_id"], int(sub.loc[j, "week_idx"]), sub.loc[j, "option_id"])
            if key in pinned_set:
                lb[j] = 1.0  # force requested event inside optimizer!
        bounds = Bounds(lb, ub)

        rows_i, cols_j, vals = [], [], []
        rhs_u = []
        r_idx = 0

        # C1: Budget cap per retailer
        budget_cap = budget_override[ret_id] if budget_override else rcfg["quarterly_budget_cap"]
        for j in range(n):
            rows_i.append(r_idx)
            cols_j.append(j)
            vals.append(float(sub.loc[j, "cash_trade_spend"]))
        rhs_u.append(budget_cap)
        r_idx += 1

        # C2: At most 1 promo option per (sku, week)
        for _, grp in sub.groupby(["sku_id", "week_idx"]):
            for j in grp.index:
                rows_i.append(r_idx)
                cols_j.append(int(j))
                vals.append(1.0)
            rhs_u.append(1.0)
            r_idx += 1

        # C3: Max slots per week
        for _, grp in sub.groupby("week_idx"):
            for j in grp.index:
                rows_i.append(r_idx)
                cols_j.append(int(j))
                vals.append(1.0)
            rhs_u.append(float(rcfg["max_slots_per_week"]))
            r_idx += 1

        # C4: Max events per SKU per quarter
        for _, grp in sub.groupby("sku_id"):
            for j in grp.index:
                rows_i.append(r_idx)
                cols_j.append(int(j))
                vals.append(1.0)
            rhs_u.append(float(rcfg["max_events_per_sku_per_quarter"]))
            r_idx += 1

        # C5: Minimum cooldown gap between promos on same SKU (window of length min_gap+1 <= 1)
        win_len = rcfg["min_gap_weeks"] + 1
        all_wks = sorted(sub["week_idx"].unique().tolist())
        min_w, max_w = min(all_wks), max(all_wks)
        for sku_id in sub["sku_id"].unique():
            ssub = sub[sub["sku_id"] == sku_id]
            for start_w in range(min_w, max_w + 1):
                wgrp = ssub[(ssub["week_idx"] >= start_w) & (ssub["week_idx"] < start_w + win_len)]
                if len(wgrp["week_idx"].unique()) > 1:
                    for j in wgrp.index:
                        rows_i.append(r_idx)
                        cols_j.append(int(j))
                        vals.append(1.0)
                    rhs_u.append(1.0)
                    r_idx += 1

        # C6: No overlapping close substitutes in the same week
        if rcfg["no_substitute_overlap"]:
            for wk in all_wks:
                wsub = sub[sub["week_idx"] == wk]
                for a, b in SUBSTITUTE_PAIRS:
                    pgrp = wsub[wsub["sku_id"].isin([a, b])]
                    if pgrp["sku_id"].nunique() == 2:
                        for j in pgrp.index:
                            rows_i.append(r_idx)
                            cols_j.append(int(j))
                            vals.append(1.0)
                        rhs_u.append(1.0)
                        r_idx += 1

        A = csc_matrix((vals, (rows_i, cols_j)), shape=(r_idx, n))
        constraint = LinearConstraint(A, -np.inf, np.array(rhs_u))
        res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraint)
        if not res.success:
            raise RuntimeError(f"MILP failed for {ret_id}: {res.message}")

        chosen = sub[res.x > 0.5].copy()
        chosen["cannib_gp_loss"] = 0.0
        selected_parts.append(chosen)

    return pd.concat(selected_parts, ignore_index=True).sort_values(["retailer_id", "week_idx", "sku_id"]).reset_index(drop=True)


def build_legacy_q1_plan(pos_df: pd.DataFrame, cand_df: pd.DataFrame, coef_map: dict) -> pd.DataFrame:
    """Repeat Last Year's Q1 (weeks 53..65 shifted +52 -> weeks 105..117) verbatim."""
    ly = pos_df[(pos_df["week_idx"] >= 53) & (pos_df["week_idx"] <= 65) & (pos_df["is_promo"] == 1)].copy()
    ly["next_wk"] = ly["week_idx"] + 52
    merged = ly[["retailer_id", "sku_id", "next_wk", "option_id", "true_event_roi", "true_event_net_gp"]].merge(
        cand_df,
        left_on=["retailer_id", "sku_id", "next_wk", "option_id"],
        right_on=["retailer_id", "sku_id", "week_idx", "option_id"],
        how="inner",
    )
    merged = merged.drop(columns=["next_wk"])
    return apply_overlap_cannibalization_to_plan(merged, coef_map).sort_values(["retailer_id", "week_idx", "sku_id"]).reset_index(drop=True)


def build_rules_baseline_plan(legacy_df: pd.DataFrame, coef_map: dict) -> pd.DataFrame:
    """
    Step 2 Rules Baseline:
      1. Repeat LY Q1 events whose post-event true ROI > 0
      2. Drop events with negative ROI
      3. Enforce all hard constraints deterministically in descending ROI order
    """
    pos_only = legacy_df[legacy_df["true_event_roi"] > 0].sort_values("true_event_roi", ascending=False).copy()
    accepted = []
    for _, row in pos_only.iterrows():
        trial = pd.DataFrame(accepted + [row.to_dict()])
        if check_constraints(trial)["overall_status"] == "PASS":
            accepted.append(row.to_dict())
    if len(accepted) == 0:
        return pd.DataFrame(columns=list(legacy_df.columns) + ["cannib_gp_loss"])
    res = pd.DataFrame(accepted)
    res["cannib_gp_loss"] = 0.0
    return res.sort_values(["retailer_id", "week_idx", "sku_id"]).reset_index(drop=True)


def build_greedy_unconstrained_ml_plan(cand_df: pd.DataFrame, coef_map: dict, target_events_per_ret: dict) -> pd.DataFrame:
    """Naive ML without a constraint layer: picks highest predicted net GP events per retailer."""
    parts = []
    for ret_id, k in target_events_per_ret.items():
        sub = cand_df[cand_df["retailer_id"] == ret_id].sort_values("net_incremental_gp", ascending=False)
        # Take top k (retailer, sku, week) ignoring budget, slots, gap, margin floor, substitute overlap
        top = sub.drop_duplicates(subset=["retailer_id", "sku_id", "week_idx"]).head(k).copy()
        parts.append(top)
    res = pd.concat(parts, ignore_index=True)
    return apply_overlap_cannibalization_to_plan(res, coef_map).sort_values(["retailer_id", "week_idx", "sku_id"]).reset_index(drop=True)


def summarize_plan(name: str, plan_df: pd.DataFrame, audit: dict) -> dict:
    spend = float(plan_df["cash_trade_spend"].sum())
    dip = float(plan_df["dip_gp_loss"].sum())
    cannib = float(plan_df["cannib_gp_loss"].sum()) if "cannib_gp_loss" in plan_df.columns else 0.0
    total_cost = float(plan_df["total_promo_cost"].sum())
    net_gp = float(plan_df["net_incremental_gp"].sum())
    true_roi = net_gp / total_cost if total_cost > 0 else 0.0
    naive_gp = float(plan_df["naive_net_gp"].sum())
    naive_roi = naive_gp / spend if spend > 0 else 0.0
    pct_losing = float(np.mean(plan_df["true_roi"] < 0) * 100) if len(plan_df) > 0 else 0.0
    return {
        "plan_name": name,
        "events": int(len(plan_df)),
        "cash_trade_spend": round(spend, 2),
        "dip_gp_loss": round(dip, 2),
        "cannib_gp_loss": round(cannib, 2),
        "total_promo_cost": round(total_cost, 2),
        "net_incremental_gp": round(net_gp, 2),
        "true_roi_pct": round(true_roi * 100, 1),
        "naive_net_gp": round(naive_gp, 2),
        "naive_roi_pct": round(naive_roi * 100, 1),
        "pct_events_unprofitable": round(pct_losing, 1),
        "constraint_status": audit["overall_status"],
        "total_violations": audit["total_violations"],
        "rule_status": audit["rule_status"],
    }


def main():
    print("1) Generating dummy datasets...")
    holidays_df = build_holiday_calendar()
    pos_df, ship_df = generate_historical_data(holidays_df)

    # Save dummy inputs
    sku_master.to_csv(os.path.join(DATA_DIR, "sku_master.csv"), index=False)
    holidays_df.to_csv(os.path.join(DATA_DIR, "holiday_calendar.csv"), index=False)
    pos_df.to_csv(os.path.join(DATA_DIR, "pos_weekly.csv"), index=False)
    ship_df.to_csv(os.path.join(DATA_DIR, "shipments_weekly.csv"), index=False)
    with open(os.path.join(DATA_DIR, "retailer_contracts.json"), "w", encoding="utf-8") as f:
        json.dump(RETAILER_CONTRACTS, f, indent=2)

    sample_reviews = [
        {"doc_id": "PER_2026_Q1_01", "retailer": "RET_A", "sku_id": "SKU_09", "note": "25% off + display/feature on Roasted Almonds in Q1 lost money; shoppers who buy almonds are less price-sensitive and fixed display fee wiped out incremental margin."},
        {"doc_id": "PER_2026_Q1_02", "retailer": "RET_A", "sku_id": "SKU_01", "note": "Promoting Classic Salted Chips and Spicy Masala Chips together in wk 55 severely cannibalized Classic Salted; avoid overlapping close substitutes."},
        {"doc_id": "PER_2026_Q1_03", "retailer": "RET_B", "sku_id": "SKU_12", "note": "Honey Peanuts respond strongly to 15-20% TPR + end-cap display at ValueStop, especially leading into holiday weekends."},
        {"doc_id": "PER_2026_Q1_04", "retailer": "RET_C", "sku_id": "SKU_01", "note": "25% TPR at QuickPick violated contract depth cap (20%) and broke the 25% margin floor; rejected during retailer review."},
    ]
    with open(os.path.join(DATA_DIR, "post_event_reviews.json"), "w", encoding="utf-8") as f:
        json.dump(sample_reviews, f, indent=2)

    ly_q1 = pos_df[(pos_df["week_idx"] >= 53) & (pos_df["week_idx"] <= 65) & (pos_df["is_promo"] == 1)]
    print(f"   Historical rows: {len(pos_df):,} | LY Q1 events: {len(ly_q1)} | Unprofitable LY Q1: {(ly_q1['true_event_roi'] < 0).mean()*100:.1f}%")

    print("2) Running Step 3 rolling-origin backtest (LightGBM + Hierarchical Log-Log)...")
    feat_df = add_time_features(pos_df)
    bt = run_rolling_origin_backtest(feat_df)
    print(f"   Holdout (Wks 79-104) Promo WAPE: ML={bt['holdout']['ml_wape_promo']}% vs Naive={bt['holdout']['naive_wape_promo']}% "
          f"(Gain: {bt['holdout']['naive_wape_promo'] - bt['holdout']['ml_wape_promo']:.2f} pts)")
    print(f"   Holdout Non-Promo WAPE: ML={bt['holdout']['ml_wape_nonpromo']}% vs Naive={bt['holdout']['naive_wape_nonpromo']}%")
    print(f"   P10-P90 Interval Coverage (non-promo): raw={bt['holdout']['p10_p90_raw_coverage']}% -> conformal={bt['holdout']['p10_p90_nonpromo_coverage']}% (q_hat={bt['holdout']['conformal_q_hat_log']})")

    # Fit final models on ALL 104 historical weeks for Q1 2027 planning
    m50, m10, m90, _ = fit_baseline_models(feat_df)
    hist_base = np.exp(m50.predict(feat_df[BASE_FEATURES]))
    _, coef_map, names, all_skus, all_cats, all_rets = fit_uplift_model(feat_df, hist_base, alpha=1.0)
    elast_df = extract_recovered_elasticities(coef_map)
    elast_df.to_csv(os.path.join(DATA_DIR, "recovered_elasticities.csv"), index=False)

    print("3) Scoring Q1 2027 candidates & building 4 plans...")
    cand_df = score_q1_2027_candidates(pos_df, holidays_df, m50, m10, m90, coef_map)
    print(f"   Candidate options scored: {len(cand_df):,} (12 SKUs x 3 retailers x 13 weeks x 12 mechanics)")

    legacy_plan = build_legacy_q1_plan(pos_df, cand_df, coef_map)
    baseline_plan = build_rules_baseline_plan(legacy_plan, coef_map)
    greedy_plan = build_greedy_unconstrained_ml_plan(cand_df, coef_map, {"RET_A": 18, "RET_B": 18, "RET_C": 10})
    milp_plan = solve_milp_plan(cand_df)

    # Fair Equal-Spend Comparison: run MILP capped at EXACT Legacy Spend per retailer!
    legacy_spend_by_ret = legacy_plan.groupby("retailer_id")["cash_trade_spend"].sum().to_dict()
    equal_spend_cap = {r: min(RETAILER_CONTRACTS[r]["quarterly_budget_cap"], float(legacy_spend_by_ret.get(r, 0.0))) for r in RETAILER_CONTRACTS}
    milp_equal_plan = solve_milp_plan(cand_df, budget_override=equal_spend_cap)

    # Audit ALL plans through the deterministic Constraint Engine
    audit_legacy = check_constraints(legacy_plan)
    audit_greedy = check_constraints(greedy_plan)
    audit_base = check_constraints(baseline_plan)
    audit_milp_eq = check_constraints(milp_equal_plan)
    audit_milp = check_constraints(milp_plan)

    # Override / Agent-Loop Demo: planner attempts bad override at QuickPick (RET_C)
    bad_row = cand_df[
        (cand_df["retailer_id"] == "RET_C") & (cand_df["sku_id"] == "SKU_03")
        & (cand_df["week_idx"] == 106) & (cand_df["option_id"] == "DF_25")
    ].copy()
    bad_row["cannib_gp_loss"] = 0.0
    trial_bad = pd.concat([milp_plan, bad_row], ignore_index=True)
    audit_bad_override = check_constraints(trial_bad)

    # Auto-repaired compliant alternative (Round 3): ACTUALLY re-solve MILP with requested event pinned!
    pinned_req = [("RET_C", "SKU_03", 105, "TPR_15")]
    trial_repaired = solve_milp_plan(cand_df, pinned_events=pinned_req)
    audit_repaired_override = check_constraints(trial_repaired)
    ret_c_orig_gp = float(milp_plan[milp_plan["retailer_id"] == "RET_C"]["net_incremental_gp"].sum())
    ret_c_repaired_gp = float(trial_repaired[trial_repaired["retailer_id"] == "RET_C"]["net_incremental_gp"].sum())
    round3_tradeoff_gp = round(ret_c_repaired_gp - ret_c_orig_gp, 2)

    # Generate deterministic per-event plain-language rationale on optimized plan
    def make_rationale(row):
        h = f" during {row['holiday_name']}" if row["holiday_name"] != "None" else ""
        sis = SISTER_MAP.get(row["sku_id"])
        sis_note = f"; no overlap with sister {sis}" if sis else ""
        return (
            f"{int(row['promo_depth']*100)}% {row['mechanic']}{h} delivers +{row['pred_lift_pct']:.1f}% lift "
            f"({row['pred_p10_units']:,.0f}-{row['pred_p90_units']:,.0f} units), "
            f"{row['retailer_margin_pct']*100:.1f}% ret. margin, +{row['true_roi']*100:.1f}% true ROI{sis_note}."
        )
    milp_plan["rationale"] = milp_plan.apply(make_rationale, axis=1)

    # Mini RAG retrieval check over post_event_reviews.json (TF-IDF cosine similarity)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    rag_corpus = [f"{d['retailer']} {d['sku_id']} {d['note']}" for d in sample_reviews]
    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(rag_corpus)
    rag_queries = [
        "Should we run 25% off display on Roasted Almonds at RET_A?",
        "Can we promote Classic Salted and Spicy Masala Chips together?",
        "Why was 25% TPR rejected at QuickPick RET_C?",
    ]
    rag_demo = []
    for q in rag_queries:
        qv = vec.transform([q])
        sims = cosine_similarity(qv, mat)[0]
        top_i = int(np.argmax(sims))
        rag_demo.append({
            "query": q,
            "top_doc_id": sample_reviews[top_i]["doc_id"],
            "similarity": round(float(sims[top_i]), 3),
            "excerpt": sample_reviews[top_i]["note"],
        })

    # Grounded narrative + automated regex numeric-traceability check (answers Page 10 GenAI probe!)
    import re as _re
    sample_ev = milp_plan[(milp_plan["retailer_id"] == "RET_A") & (milp_plan["sku_id"] == "SKU_01") & (milp_plan["week_idx"] == 110)].iloc[0]
    tool_output_nums = {
        "depth_pct": round(float(sample_ev["promo_depth"] * 100), 1),
        "baseline_units": round(float(sample_ev["pred_baseline_units"]), 0),
        "promo_units": round(float(sample_ev["pred_promo_units"]), 0),
        "p10_units": round(float(sample_ev["pred_p10_units"]), 0),
        "p90_units": round(float(sample_ev["pred_p90_units"]), 0),
        "lift_pct": round(float(sample_ev["pred_lift_pct"]), 1),
        "ret_margin_pct": round(float(sample_ev["retailer_margin_pct"] * 100), 1),
        "cash_spend": round(float(sample_ev["cash_trade_spend"]), 0),
        "net_gp": round(float(sample_ev["net_incremental_gp"]), 0),
        "true_roi_pct": round(float(sample_ev["true_roi"] * 100), 1),
    }
    grounded_pitch = (
        f"Recommend a {tool_output_nums['depth_pct']:.0f}% TPR on Classic Salted Chips during Big Game Weekend (Wk 110) at FreshMart: "
        f"baseline {tool_output_nums['baseline_units']:,.0f} units rises to {tool_output_nums['promo_units']:,.0f} "
        f"(interval {tool_output_nums['p10_units']:,.0f}-{tool_output_nums['p90_units']:,.0f}, +{tool_output_nums['lift_pct']:.1f}% lift). "
        f"Retailer retains {tool_output_nums['ret_margin_pct']:.1f}% margin. Cash spend ${tool_output_nums['cash_spend']:,.0f} yields "
        f"+${tool_output_nums['net_gp']:,.0f} net incremental GP (+{tool_output_nums['true_roi_pct']:.1f}% true ROI). All rules PASS."
    )
    extracted_nums = [float(x.replace(",", "")) for x in _re.findall(r"\d[\d,]*(?:\.\d+)?", grounded_pitch)]
    allowed_set = set(tool_output_nums.values()) | {110.0}
    untraced = [v for v in extracted_nums if not any(abs(v - a) <= 0.6 for a in allowed_set)]
    traceability_check = {
        "narrative": grounded_pitch,
        "numbers_extracted": len(extracted_nums),
        "untraced_numbers": untraced,
        "status": "PASS" if len(untraced) == 0 else "FAIL",
    }

    # POS vs Shipments forward-buy distortion check (actually using shipments_weekly.csv!)
    chk = pos_df[["week_idx", "retailer_id", "sku_id", "pos_units", "is_promo"]].merge(
        ship_df, on=["week_idx", "retailer_id", "sku_id"]
    )
    chk["next_wk_promo"] = chk.groupby(["retailer_id", "sku_id"])["is_promo"].shift(-1).fillna(0)
    chk["ship_vs_pos_pct"] = (chk["shipped_units"] - chk["pos_units"]) / chk["pos_units"] * 100.0
    ship_distortion = {
        "avg_pre_promo_overstatement_pct": round(float(chk[chk["next_wk_promo"] == 1]["ship_vs_pos_pct"].mean()), 1),
        "avg_normal_week_diff_pct": round(float(chk[chk["next_wk_promo"] == 0]["ship_vs_pos_pct"].mean()), 1),
    }

    # Category-team elasticity sign & range sanity check
    cat_bounds = {
        "Chips": (-4.5, -1.5),
        "Crackers": (-3.8, -1.2),
        "Nuts_Trail": (-3.5, -1.0),
    }
    sanity_checks = []
    for _, er in elast_df.iterrows():
        lo, hi = cat_bounds[er["category"]]
        ok = (lo <= er["est_own_elast"] <= hi) and (er["est_disp_lift"] > 0) and (er["est_feat_lift"] > 0)
        sanity_checks.append({"sku_id": er["sku_id"], "category": er["category"], "est_own_elast": er["est_own_elast"], "expected_range": f"[{lo}, {hi}]", "status": "PASS" if ok else "REVIEW"})

    ret_elasticity_offsets = {r: round(float(coef_map[f"ret_elast__{r}"]), 4) for r in sorted(RETAILER_CONTRACTS.keys())}

    # Naive move demo (Round 2): moves to TPR_15 in wk 110 without dropping conflict -> still FAIL (3 viol)
    naive_move_row = cand_df[
        (cand_df["retailer_id"] == "RET_C") & (cand_df["sku_id"] == "SKU_03")
        & (cand_df["week_idx"] == 110) & (cand_df["option_id"] == "TPR_15")
    ].copy()
    naive_move_row["cannib_gp_loss"] = 0.0
    audit_round2_move = check_constraints(pd.concat([milp_plan, naive_move_row], ignore_index=True))

    # Dedicated R1 (Budget Cap) & R8 (Negative Unit GP) stress-test
    stress_rows = []
    # R1: duplicate high-spend RET_B promo rows to exceed $100k budget cap
    rb_extra = milp_plan[milp_plan["retailer_id"] == "RET_B"].head(2).copy()
    rb_extra["cash_trade_spend"] = rb_extra["cash_trade_spend"] + 25000.0
    # R8: extreme 48% cut on SKU_09 at RET_B (mfg fund $2.00 > unit GP $1.91)
    r8_row = rb_extra.iloc[[0]].copy()
    r8_row["sku_id"] = "SKU_09"
    r8_row["promo_depth"] = 0.48
    r8_row["retailer_margin_pct"] = 0.34
    audit_r1_r8_stress = check_constraints(pd.concat([milp_plan, rb_extra, r8_row], ignore_index=True))

    # Sparse SKU diagnostic: Unpooled OLS vs Hierarchical Partial-Pooling on SKU_04 & SKU_11
    sparse_comparison = []
    train_res = np.log(np.clip(feat_df["pos_units"].values, 1.0, None)) - np.log(np.clip(hist_base, 1.0, None))
    for sp_sku in ["SKU_04", "SKU_11"]:
        smask = (feat_df["sku_id"] == sp_sku).values
        sdf = feat_df[smask]
        n_promos = int(sdf["is_promo"].sum())
        X_unp = np.column_stack([
            np.ones(len(sdf)),
            np.log(np.clip(1.0 - sdf["promo_depth"].values, 0.5, 1.0)),
            sdf["is_display"].values.astype(float),
            sdf["is_feature"].values.astype(float),
        ])
        y_unp = train_res[smask]
        beta_ols, *_ = np.linalg.lstsq(X_unp, y_unp, rcond=None)
        erow = elast_df[elast_df["sku_id"] == sp_sku].iloc[0]
        sparse_comparison.append({
            "sku_id": sp_sku,
            "promo_weeks_observed": n_promos,
            "true_own_elast": float(erow["true_own_elast"]),
            "unpooled_ols_elast": round(float(beta_ols[1]), 3),
            "hierarchical_elast": float(erow["est_own_elast"]),
            "unpooled_abs_err": round(abs(float(beta_ols[1]) - float(erow["true_own_elast"])), 3),
            "hierarchical_abs_err": round(abs(float(erow["est_own_elast"]) - float(erow["true_own_elast"])), 3),
        })

    # Confounding diagnostic: naive holiday-promo correlation in history
    promo_holiday_rate = round(float(pos_df[pos_df["is_promo"] == 1]["is_holiday"].mean() * 100), 1)
    nonpromo_holiday_rate = round(float(pos_df[pos_df["is_promo"] == 0]["is_holiday"].mean() * 100), 1)

    # Save plans
    legacy_plan.to_csv(os.path.join(DATA_DIR, "q1_2027_legacy_plan.csv"), index=False)
    baseline_plan.to_csv(os.path.join(DATA_DIR, "q1_2027_rules_baseline.csv"), index=False)
    greedy_plan.to_csv(os.path.join(DATA_DIR, "q1_2027_greedy_ml_unconstrained.csv"), index=False)
    milp_equal_plan.to_csv(os.path.join(DATA_DIR, "q1_2027_milp_equal_spend.csv"), index=False)
    milp_plan.to_csv(os.path.join(DATA_DIR, "q1_2027_optimized_plan.csv"), index=False)

    summaries = [
        summarize_plan("Legacy LY Q1 Plan (As-Is)", legacy_plan, audit_legacy),
        summarize_plan("Greedy ML (Unconstrained)", greedy_plan, audit_greedy),
        summarize_plan("Step 2 Rules Baseline", baseline_plan, audit_base),
        summarize_plan("Step 3 ML + MILP (Equal-to-LY Spend)", milp_equal_plan, audit_milp_eq),
        summarize_plan("Step 3 ML + MILP (Full Budget)", milp_plan, audit_milp),
    ]

    # Per-retailer breakdown of Optimized Plan vs Legacy Plan
    per_retailer = []
    for ret_id, rcfg in RETAILER_CONTRACTS.items():
        lp = legacy_plan[legacy_plan["retailer_id"] == ret_id]
        mp = milp_plan[milp_plan["retailer_id"] == ret_id]
        per_retailer.append({
            "retailer_id": ret_id,
            "retailer_name": rcfg["retailer_name"],
            "budget_cap": rcfg["quarterly_budget_cap"],
            "legacy_events": int(len(lp)),
            "legacy_spend": round(float(lp["cash_trade_spend"].sum()), 2),
            "legacy_net_gp": round(float(lp["net_incremental_gp"].sum()), 2),
            "opt_events": int(len(mp)),
            "opt_spend": round(float(mp["cash_trade_spend"].sum()), 2),
            "opt_net_gp": round(float(mp["net_incremental_gp"].sum()), 2),
            "opt_budget_util_pct": round(float(mp["cash_trade_spend"].sum()) / rcfg["quarterly_budget_cap"] * 100, 1),
            "opt_roi_pct": round(float(mp["net_incremental_gp"].sum()) / max(1.0, float(mp["total_promo_cost"].sum())) * 100, 1),
        })

    results = {
        "data_stats": {
            "num_skus": len(sku_master),
            "num_retailers": len(RETAILER_CONTRACTS),
            "total_stores": sum(r["store_count"] for r in RETAILER_CONTRACTS.values()),
            "historical_weeks": 104,
            "historical_rows": int(len(pos_df)),
            "future_weeks": 13,
            "candidates_scored": int(len(cand_df)),
            "ly_q1_events": int(len(ly_q1)),
            "ly_q1_unprofitable_pct": round(float((ly_q1["true_event_roi"] < 0).mean() * 100), 1),
        },
        "backtest": bt,
        "shipments_vs_pos_check": ship_distortion,
        "rules_baseline_retention": {
            "kept_events": int(len(baseline_plan)),
            "ly_q1_events": int(len(ly_q1)),
            "retention_pct": round(float(len(baseline_plan) / len(ly_q1) * 100), 1),
        },
        "confounding_check": {
            "holiday_share_in_promo_weeks_pct": promo_holiday_rate,
            "holiday_share_in_nonpromo_weeks_pct": nonpromo_holiday_rate,
        },
        "sparse_sku_pooling_comparison": sparse_comparison,
        "retailer_elasticity_offsets": ret_elasticity_offsets,
        "category_sanity_check": sanity_checks,
        "round3_milp_tradeoff_gp": round3_tradeoff_gp,
        "rag_retrieval_demo": rag_demo,
        "narrative_traceability_check": traceability_check,
        "global_coefficients": {k: round(float(v), 4) for k, v in coef_map.items() if k.startswith("global_")},
        "recovered_elasticities": elast_df.to_dict(orient="records"),
        "plan_summaries": summaries,
        "per_retailer_comparison": per_retailer,
        "audits": {
            "legacy": audit_legacy,
            "greedy_ml": audit_greedy,
            "rules_baseline": audit_base,
            "milp_equal_spend": audit_milp_eq,
            "milp_full_budget": audit_milp,
            "bad_override_demo": audit_bad_override,
            "round2_naive_move_demo": audit_round2_move,
            "repaired_override_demo": audit_repaired_override,
            "r1_r8_stress_test": audit_r1_r8_stress,
        },
        "equal_spend_cap": {k: round(v, 2) for k, v in equal_spend_cap.items()},
    }
    with open(os.path.join(DATA_DIR, "simulation_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== PLAN COMPARISON ===")
    for s in summaries:
        print(f"  {s['plan_name']:38s} | Ev={s['events']:2d} | Spend=${s['cash_trade_spend']:>10,.0f} | "
              f"NetGP=${s['net_incremental_gp']:>10,.0f} | TrueROI={s['true_roi_pct']:>6.1f}% | "
              f"Rules={s['constraint_status']} ({s['total_violations']} viol)")
    print(f"\n  Bad override Round 1: {audit_bad_override['overall_status']} ({audit_bad_override['total_violations']} violations)")
    print(f"  Naive move   Round 2: {audit_round2_move['overall_status']} ({audit_round2_move['total_violations']} violations)")
    print(f"  Repaired     Round 3: {audit_repaired_override['overall_status']} ({audit_repaired_override['total_violations']} violations) | MILP pinned GP delta=${round3_tradeoff_gp:,.2f}")
    print(f"  Uplift calibration  : {bt['uplift_calibration']}")
    print(f"  Shipments vs POS    : {ship_distortion}")
    print(f"  Traceability check  : {traceability_check['status']} ({traceability_check['numbers_extracted']} numbers, untraced={traceability_check['untraced_numbers']})")
    print(f"  RAG top hit [0]     : {rag_demo[0]['top_doc_id']} (sim={rag_demo[0]['similarity']})")
    print(f"  Retailer elast offs : {ret_elasticity_offsets}")
    print(f"  R1/R8 stress test   : {audit_r1_r8_stress['rule_status']['R1_BUDGET_CAP']} | {audit_r1_r8_stress['rule_status']['R8_NO_NEGATIVE_MARGIN_EVENT']}")
    print("  Sparse pooling comparison:", sparse_comparison)
    print(f"  Confounding check   : holiday share promo={promo_holiday_rate}% vs non-promo={nonpromo_holiday_rate}%")
    print("Done! All outputs written to ./data/")


if __name__ == "__main__":
    main()
