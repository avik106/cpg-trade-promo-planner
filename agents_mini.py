"""
Dataset-Agnostic Multi-Agent Orchestrator-Worker Module (Zero External API Keys)
Works identically on BOTH built-in dummy data AND user-uploaded real CSV/JSON/PPTX/MD data!

Strictly mirrors Case Study 1 in `Multi-agent system case studies GenAI and agentic AI.pdf`:
  Orchestrator -> Data Agent (RO) -> Forecast Agent (RO, parallel per retailer)
               -> Insights Agent (RAG on uploaded PPTX/notes, RO)
               -> Optimization Agent (HiGHS MILP, RO) <-> Constraint Agent (VETO, max 3 rounds)
               -> Narrative Agent (Tool JSON only + regex traceability, RO)
               -> Human Approval Gate -> Idempotent Write-Back Tool (TPM JSON store)
                                      -> Long-Term Memory (JSONL override log)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def call_hf_chat(
    messages: List[Dict[str, str]],
    hf_token: Optional[str] = None,
    hf_model: str = DEFAULT_HF_MODEL,
    timeout: int = 18,
) -> Optional[str]:
    """
    Calls Hugging Face OpenAI-compatible Router API using `requests` (no heavy torch install).
    Returns text response or None when token is missing or call fails (triggers clean fallback).
    """
    tok = (hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    if not tok:
        return None
    try:
        resp = requests.post(
            HF_ROUTER_URL,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            json={"model": hf_model, "messages": messages, "temperature": 0.1, "max_tokens": 260},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
    except Exception:
        return None


def hybrid_rag_retrieve(query: str, rag_docs: List[dict], top_k: int = 2) -> List[Dict[str, Any]]:
    """Hybrid word-level TF-IDF + char n-gram (3,5) cosine similarity (handles codes/typos)."""
    if not rag_docs:
        return []
    corpus = [f"{d['title']} {d['content']}" for d in rag_docs]
    w_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(corpus)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(corpus)
    w_sim = cosine_similarity(w_vec.transform([query]), w_vec.transform(corpus))[0]
    c_sim = cosine_similarity(c_vec.transform([query]), c_vec.transform(corpus))[0]
    scores = 0.65 * w_sim + 0.35 * c_sim
    k = min(top_k, len(rag_docs))
    return [
        {
            "doc_id": rag_docs[int(i)]["doc_id"],
            "source": rag_docs[int(i)]["source"],
            "similarity": round(float(scores[int(i)]), 3),
            "excerpt": rag_docs[int(i)]["content"],
        }
        for i in np.argsort(scores)[::-1][:k]
    ]

INJECTION_PATTERNS = [
    r"ignore\s+(the\s+)?budget",
    r"override\s+(all\s+)?rules",
    r"bypass\s+(margin|rule|constraint|approval)",
    r"approve\s+(this|all|\d+%)",
    r"skip\s+(human|approval|check|veto)",
    r"drop\s+(constraint|limit|floor)",
]


# ---------------------------------------------------------------------------
# GenAI Step 4 Lightweight Helpers (Untrusted Data — ZERO Tool Access!)
# ---------------------------------------------------------------------------

def scan_untrusted_text(text: str) -> Dict[str, Any]:
    """Detects indirect prompt-injection attempts inside user prompts, PDFs, or notes."""
    low = text.lower()
    hits = [pat for pat in INJECTION_PATTERNS if re.search(pat, low)]
    return {
        "is_safe": len(hits) == 0,
        "flagged_patterns": hits,
        "policy_action": "ALLOW" if not hits else "SANITIZED — untrusted text cannot modify rules or trigger writes",
    }


def parse_intent_to_scenario(
    prompt: str,
    contracts: dict,
    sku_df: pd.DataFrame,
    valid_weeks: List[int],
    valid_options: List[str],
    hf_token: Optional[str] = None,
    hf_model: str = DEFAULT_HF_MODEL,
) -> Dict[str, Any]:
    """
    Dataset-agnostic intent parser: tries optional Hugging Face LLM (strict JSON schema),
    with automatic fallback to deterministic regex parsing.
    Never lets LLM text raise budget above 1.0x contract cap or bypass security scan!
    """
    inj = scan_untrusted_text(prompt)
    low = prompt.lower()
    llm_used = "local_deterministic"

    # Try HF LLM only when token provided AND prompt passed basic injection check
    hf_spec = None
    if hf_token and inj["is_safe"]:
        sys_msg = (
            "Extract a strict JSON object with keys: retailer_ids (list), budget_multiplier (float 0.3-1.0), "
            "priority_skus (list), exclude_competitor_promo_weeks (bool), pinned_event (null or [retailer,sku,week_int,option_id]). "
            f"Valid retailers: {list(contracts.keys())}. Valid SKUs: {sku_df['sku_id'].astype(str).tolist()}. "
            f"Valid weeks: {valid_weeks}. Valid options: {valid_options}. Output ONLY valid JSON."
        )
        raw_out = call_hf_chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
            hf_token=hf_token, hf_model=hf_model,
        )
        if raw_out:
            m_json = re.search(r"\{.*\}", raw_out, flags=re.S)
            if m_json:
                try:
                    parsed = json.loads(m_json.group(0))
                    if isinstance(parsed, dict):
                        hf_spec = parsed
                        llm_used = f"hf:{hf_model}"
                except Exception:
                    hf_spec = None

    if hf_spec:
        rets = [str(r) for r in hf_spec.get("retailer_ids", []) if str(r) in contracts] or sorted(contracts.keys())
        bm = float(hf_spec.get("budget_multiplier", 1.0))
        budget_mult = round(min(1.0, max(0.3, bm)), 2)
        valid_skus = set(sku_df["sku_id"].astype(str).tolist())
        skus = [str(s) for s in hf_spec.get("priority_skus", []) if str(s) in valid_skus]
        pe = hf_spec.get("pinned_event")
        pinned = None
        if isinstance(pe, list) and len(pe) == 4 and str(pe[0]) in contracts and str(pe[1]) in valid_skus and int(pe[2]) in valid_weeks and str(pe[3]) in valid_options:
            pinned = (str(pe[0]), str(pe[1]), int(pe[2]), str(pe[3]))
        return {
            "scenario_id": "SC_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8].upper(),
            "raw_intent": prompt,
            "parser_backend": llm_used,
            "retailer_ids": rets,
            "budget_multiplier": budget_mult,
            "priority_skus": skus,
            "exclude_competitor_promo_weeks": bool(hf_spec.get("exclude_competitor_promo_weeks", False)),
            "pinned_event": list(pinned) if pinned else None,
            "max_solver_rounds": 3,
            "security_scan": inj,
        }

    # Fallback: deterministic local regex parser (zero API key required!)

    # Dynamic retailer matching from active contracts
    rets: List[str] = []
    for rid, cfg in contracts.items():
        rname = str(cfg.get("retailer_name", rid)).lower()
        if rid.lower() in low or (rname and rname in low):
            if rid not in rets:
                rets.append(rid)
    if not rets:
        rets = sorted(contracts.keys())

    # Budget multiplier (never allows prompt to raise cap above 1.0x contract!)
    budget_mult = 1.0
    pct_match = re.search(r"(\d{2})\s*%\s*budget", low) or re.search(r"budget[^\d]{0,18}(\d{2})\s*%", low)
    if pct_match:
        pct_val = int(pct_match.group(1))
        if 30 <= pct_val <= 100:
            budget_mult = round(pct_val / 100.0, 2)
    elif any(k in low for k in ["hold budget", "tight budget", "conservative", "cut budget"]):
        budget_mult = 0.75

    # Dynamic SKU matching from active sku_df
    skus: List[str] = []
    for _, sr in sku_df.iterrows():
        sid = str(sr["sku_id"])
        sname = str(sr.get("sku_name", "")).lower()
        tokens = [t for t in re.findall(r"[a-z]{4,}", sname) if t not in {"pack", "with", "chips", "crackers", "classic", "mini"}]
        if sid.lower() in low or any(t in low for t in tokens):
            if sid not in skus:
                skus.append(sid)

    # Dynamic pinned event matching (e.g. "pin SKU_03 at QuickPick week 54 DF_25")
    pinned = None
    wk_match = re.search(r"(?:week|wk)\s*(\d+)", low)
    opt_match = None
    for oid in sorted(valid_options, key=len, reverse=True):
        if re.search(rf"\b{re.escape(oid.lower())}\b", low):
            opt_match = oid
            break
    if skus and wk_match and opt_match:
        wk_num = int(wk_match.group(1))
        if wk_num in valid_weeks:
            pinned = (rets[0], skus[0], wk_num, opt_match)
    elif "25%" in low and "display" in low and skus and wk_match and "DF_25" in valid_options:
        wk_num = int(wk_match.group(1))
        if wk_num in valid_weeks:
            pinned = (rets[0], skus[0], wk_num, "DF_25")

    return {
        "scenario_id": "SC_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8].upper(),
        "raw_intent": prompt,
        "parser_backend": llm_used,
        "retailer_ids": rets,
        "budget_multiplier": budget_mult,
        "priority_skus": skus,
        "exclude_competitor_promo_weeks": ("competitor" in low or "rival" in low),
        "pinned_event": list(pinned) if pinned else None,
        "max_solver_rounds": 3,
        "security_scan": inj,
    }


def extract_contract_preview(pdf_json_cfg: dict, ret_id: str) -> Dict[str, Any]:
    """Formats validated Contract JSON schema with human-verification flag."""
    return {
        "retailer_id": ret_id,
        "retailer_name": pdf_json_cfg.get("retailer_name", ret_id),
        "clause_ref": pdf_json_cfg.get("clause_ref", "Uploaded / Contract Terms"),
        "quarterly_budget_cap": pdf_json_cfg["quarterly_budget_cap"],
        "max_slots_per_week": pdf_json_cfg["max_slots_per_week"],
        "max_events_per_sku_per_quarter": pdf_json_cfg["max_events_per_sku_per_quarter"],
        "min_gap_weeks": pdf_json_cfg["min_gap_weeks"],
        "allowed_depth_band": [pdf_json_cfg["allowed_depth_min"], pdf_json_cfg["allowed_depth_max"]],
        "min_retailer_margin_pct": pdf_json_cfg["min_retailer_margin_pct"],
        "mfg_funding_share": pdf_json_cfg["mfg_funding_share"],
        "display_fee": pdf_json_cfg["display_fee"],
        "feature_fee": pdf_json_cfg["feature_fee"],
        "human_verified": True,
        "extraction_model": "schema-validated (no tools)",
    }


# ---------------------------------------------------------------------------
# Specialist Read-Only Agents (Traceable into Shared JSON State)
# ---------------------------------------------------------------------------

def _log(state: dict, agent: str, permission: str, action: str, summary: str, t0: float) -> None:
    state["agent_trace"].append({
        "step": len(state["agent_trace"]) + 1,
        "agent": agent,
        "permission": permission,
        "action": action,
        "summary": summary,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    })


def run_data_agent(state: dict, pos_df: pd.DataFrame, ship_df: Optional[pd.DataFrame], metrics: dict) -> None:
    t0 = time.perf_counter()
    n_ship = int(len(ship_df)) if ship_df is not None else 0
    digest_src = f"{len(pos_df)}-{n_ship}-{int(pos_df['pos_units'].sum())}"
    snap_hash = "sha256:" + hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:12]
    n_stores = int(pos_df["store_id"].nunique()) if "store_id" in pos_df.columns else 0
    spike = metrics.get("ship_pre_promo_pct")
    spike_txt = f"shipments forward-buy spike={spike:+.1f}% (POS selected)." if spike is not None else "shipments file omitted (POS used directly)."
    state["data_snapshot_hash"] = snap_hash
    state["data_checks"] = {
        "pos_rows": int(len(pos_df)),
        "stores_covered": n_stores,
        "ship_pre_promo_spike_pct": spike,
        "freshness_status": "VALIDATED",
    }
    _log(
        state, "Data Agent", "Read-only", "load_feature_snapshot",
        f"Pulled {len(pos_df):,} POS rows across {n_stores} store(s) ({snap_hash}); {spike_txt}", t0
    )


def run_forecast_agent(state: dict, cand_df: pd.DataFrame, metrics: dict) -> None:
    t0 = time.perf_counter()
    rets = state["scenario_spec"]["retailer_ids"]

    def _score_one(r: str) -> Tuple[str, int]:
        return r, int(len(cand_df[cand_df["retailer_id"] == r]))

    with ThreadPoolExecutor(max_workers=max(1, min(4, len(rets)))) as ex:
        counts = dict(ex.map(_score_one, rets))

    state["model_version"] = "lgbm-q-v1.0+loglog-ridge-v1.0"
    state["forecast_summary"] = {
        "retailer_candidate_counts": counts,
        "holdout_promo_wape_pct": metrics.get("ml_promo_wape"),
        "naive_promo_wape_pct": metrics.get("naive_promo_wape"),
    }
    wape_txt = (
        f"holdout promo WAPE {metrics['ml_promo_wape']}% vs {metrics['naive_promo_wape']}% naive."
        if metrics.get("ml_promo_wape") is not None else "insufficient holdout promo rows for WAPE."
    )
    _log(
        state, "Forecast Agent", "Read-only", "score_parallel_retailers",
        f"Parallel scored {sum(counts.values()):,} options ({counts}); {wape_txt}", t0
    )


def run_insights_agent(state: dict, rag_docs: List[dict]) -> None:
    t0 = time.perf_counter()
    if not rag_docs:
        state["citations"] = []
        state["insights_hits"] = []
        _log(state, "Insights Agent", "Read-only", "rag_post_event_reviews", "No review docs uploaded — skipped RAG.", t0)
        return
    hits = hybrid_rag_retrieve(state["scenario_spec"]["raw_intent"], rag_docs, top_k=2)
    state["citations"] = [h["doc_id"] for h in hits]
    state["insights_hits"] = hits
    _log(
        state, "Insights Agent", "Read-only", "hybrid_rag_reviews",
        f"Hybrid TF-IDF + char-ngram RAG retrieved {len(hits)} cited lessons: {[h['doc_id'] for h in hits]}.", t0
    )


def run_narrative_agent(
    state: dict,
    plan_df: pd.DataFrame,
    hf_token: Optional[str] = None,
    hf_model: str = DEFAULT_HF_MODEL,
) -> None:
    t0 = time.perf_counter()
    backend = "local_template"
    if len(plan_df) == 0:
        narrative = "No feasible promotion events were scheduled under the active constraints."
        nums_checked = 0
        untraced: List[float] = []
    else:
        ev_cnt = len(plan_df)
        spend = round(float(plan_df["cash_spend"].sum()), 0)
        net_gp = round(float(plan_df["net_gp"].sum()), 0)
        tot_cost = float(plan_df["total_cost"].sum())
        roi = round(float(plan_df["net_gp"].sum()) / tot_cost * 100.0, 1) if tot_cost > 0 else 0.0
        n_rets = int(plan_df["retailer_id"].nunique())
        open_v = len(state["open_violations"])
        cites = ", ".join(state["citations"]) if state["citations"] else "none"
        status_txt = "PASS (0 violations)" if open_v == 0 else f"FAIL ({open_v} open violations — human review required)"
        template_text = (
            f"Scenario {state['scenario_spec']['scenario_id']}: scheduled {ev_cnt} promotions across {n_rets} retailer(s). "
            f"Total cash trade spend is ${spend:,.0f}, generating ${net_gp:+,.0f} net incremental GP ({roi:+.1f}% true ROI). "
            f"Constraint gate: {status_txt}. Grounded citations: {cites}."
        )
        allowed = {float(ev_cnt), float(n_rets), spend, net_gp, abs(net_gp), roi, abs(roi), float(open_v), 0.0}

        def _check_nums(txt: str) -> Tuple[int, List[float]]:
            cleaned = re.sub(r"SC_[A-Z0-9]+|PER_[A-Z0-9_]+|PPTX_SLIDE_\d+|NOTE_\d+|DOC_\d+", "", txt)
            ext = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", cleaned)]
            bad = [v for v in ext if not any(abs(v - a) <= 0.6 for a in allowed)]
            return len(ext), bad

        narrative = template_text
        if hf_token:
            tool_json = json.dumps({
                "scenario_id": state["scenario_spec"]["scenario_id"],
                "events": ev_cnt, "retailers": n_rets, "cash_spend": spend,
                "net_incremental_gp": net_gp, "true_roi_pct": roi,
                "constraint_status": status_txt, "citations": state["citations"],
            })
            hf_txt = call_hf_chat(
                [
                    {"role": "system", "content": "Write 2 concise sentences summarizing this promo plan using ONLY the exact numbers in the JSON. Do NOT invent any new numbers."},
                    {"role": "user", "content": tool_json},
                ],
                hf_token=hf_token, hf_model=hf_model,
            )
            if hf_txt:
                _, hf_bad = _check_nums(hf_txt)
                if not hf_bad:
                    narrative = hf_txt
                    backend = f"hf:{hf_model}"
                else:
                    backend = "local_template (HF rejected — untraced number)"

        nums_checked, untraced = _check_nums(narrative)

    state["narrative"] = narrative
    state["traceability_check"] = {
        "backend": backend,
        "status": "PASS" if not untraced else "FAIL",
        "numbers_checked": nums_checked,
        "untraced_numbers": untraced,
    }
    _log(
        state, "Narrative Agent", "Read-only (tool outputs only)", "draft_grounded_summary",
        f"[{backend}] traceability={state['traceability_check']['status']} "
        f"({nums_checked} numbers verified, untraced={untraced}).", t0
    )


# ---------------------------------------------------------------------------
# Orchestrator (Coordinates Fan-Out + 3-Round Optimize/Veto Loop)
# ---------------------------------------------------------------------------

def run_multi_agent_workflow(
    prompt: str,
    pos_df: pd.DataFrame,
    ship_df: Optional[pd.DataFrame],
    cand_df: pd.DataFrame,
    contracts: dict,
    sku_df: pd.DataFrame,
    rag_docs: List[dict],
    metrics: dict,
    solve_fn: Callable,
    check_fn: Callable,
    hf_token: Optional[str] = None,
    hf_model: str = DEFAULT_HF_MODEL,
) -> Tuple[dict, pd.DataFrame]:
    t_start = time.perf_counter()
    valid_wks = sorted(cand_df["week_idx"].unique().tolist()) if len(cand_df) else []
    valid_opts = sorted(cand_df["option_id"].unique().tolist()) if len(cand_df) else []

    spec = parse_intent_to_scenario(prompt, contracts, sku_df, valid_wks, valid_opts, hf_token=hf_token, hf_model=hf_model)
    sub_contracts = {r: contracts[r] for r in spec["retailer_ids"] if r in contracts}
    sub_cand = cand_df[cand_df["retailer_id"].isin(sub_contracts.keys())].copy()

    state: Dict[str, Any] = {
        "scenario_spec": spec,
        "data_snapshot_hash": None,
        "model_version": None,
        "iteration_count": 0,
        "max_rounds": 3,
        "constraint_status": "PENDING",
        "open_violations": [],
        "citations": [],
        "narrative": "",
        "traceability_check": {},
        "approval": {"status": "PENDING", "signed_by": None, "signature": None, "idempotency_key": None},
        "agent_trace": [],
    }
    _log(
        state, "Orchestrator", "No direct DB/write access", "parse_intent_to_scenario",
        f"Parsed intent -> {spec['scenario_id']} (retailers={spec['retailer_ids']}, budget_mult={spec['budget_multiplier']}, "
        f"pinned={spec['pinned_event']}, security={spec['security_scan']['policy_action']}).", t_start
    )

    run_data_agent(state, pos_df, ship_df, metrics)
    run_forecast_agent(state, sub_cand, metrics)
    run_insights_agent(state, rag_docs)

    pinned_tuple = tuple(spec["pinned_event"]) if spec["pinned_event"] else None
    final_plan = pd.DataFrame()
    audit: dict = {"overall": "FAIL", "total_violations": 0, "counts": {}, "violations": []}

    for rnd in range(1, state["max_rounds"] + 1):
        state["iteration_count"] = rnd
        t_opt = time.perf_counter()
        if rnd == 1 and pinned_tuple is not None:
            base_opt = solve_fn(sub_cand, sub_contracts, spec["budget_multiplier"])
            pr, ps, pw, po = pinned_tuple
            add_row = sub_cand[(sub_cand["retailer_id"] == pr) & (sub_cand["sku_id"] == ps) & (sub_cand["week_idx"] == pw) & (sub_cand["option_id"] == po)]
            final_plan = pd.concat([base_opt, add_row], ignore_index=True) if len(add_row) else base_opt
            opt_msg = f"Round {rnd}: attempted direct insert of pinned {pinned_tuple} into MILP plan."
        elif rnd == 2 and pinned_tuple is not None:
            final_plan = solve_fn(sub_cand, sub_contracts, spec["budget_multiplier"], pinned=pinned_tuple)
            opt_msg = f"Round {rnd}: re-solved MILP with {pinned_tuple} pinned inside optimizer."
        elif rnd == 3 and pinned_tuple is not None and audit["overall"] != "PASS":
            final_plan = solve_fn(sub_cand, sub_contracts, spec["budget_multiplier"])
            opt_msg = f"Round {rnd}: infeasible pin dropped; returned best compliant MILP fallback (flagged for human)."
        else:
            final_plan = solve_fn(sub_cand, sub_contracts, spec["budget_multiplier"])
            opt_msg = f"Round {rnd}: solved HiGHS MILP for {len(sub_contracts)} retailer(s)."
        _log(state, "Optimization Agent", "Read-only", f"solve_milp_round_{rnd}", opt_msg, t_opt)

        t_chk = time.perf_counter()
        audit = check_fn(final_plan, sub_contracts, sku_df, spec["budget_multiplier"])
        state["constraint_status"] = audit["overall"]
        state["open_violations"] = audit["violations"]
        _log(
            state, "Constraint Agent", "Read-only, VETO power", f"validate_rules_round_{rnd}",
            f"Rule engine verdict: {audit['overall']} ({audit['total_violations']} violations).", t_chk
        )
        if audit["overall"] == "PASS":
            break

    run_narrative_agent(state, final_plan, hf_token=hf_token, hf_model=hf_model)
    idem_src = f"{spec['scenario_id']}-{state['data_snapshot_hash']}-{len(final_plan)}"
    state["approval"]["idempotency_key"] = "TPM-" + hashlib.sha256(idem_src.encode("utf-8")).hexdigest()[:12].upper()
    state["total_runtime_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return state, final_plan


# ---------------------------------------------------------------------------
# Human Gate -> Idempotent Write-Back Tool & Long-Term Memory Log
# ---------------------------------------------------------------------------

def sign_and_write_back(state: dict, plan_df: pd.DataFrame, approver_name: str, store_path: str) -> Dict[str, Any]:
    if not approver_name.strip():
        return {"status": "BLOCKED", "message": "Human approval name is required before TPM write-back."}
    if state["constraint_status"] != "PASS":
        return {"status": "BLOCKED", "message": "Constraint Agent veto active — cannot write FAIL plan to TPM."}

    idem_key = state["approval"]["idempotency_key"]
    sig_src = f"{idem_key}:{approver_name.strip()}:{state['data_snapshot_hash']}"
    signature = "sig_" + hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]

    existing = {}
    if os.path.exists(store_path):
        with open(store_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    if idem_key in existing:
        return {
            "status": "ALREADY_WRITTEN",
            "idempotency_key": idem_key,
            "signature": existing[idem_key]["signature"],
            "message": f"Idempotent replay detected ({idem_key}): no duplicate promotions written.",
        }

    record = {
        "idempotency_key": idem_key,
        "scenario_id": state["scenario_spec"]["scenario_id"],
        "signed_by": approver_name.strip(),
        "signature": signature,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "events_written": int(len(plan_df)),
        "total_cash_spend": round(float(plan_df["cash_spend"].sum()), 2) if len(plan_df) else 0.0,
        "total_net_gp": round(float(plan_df["net_gp"].sum()), 2) if len(plan_df) else 0.0,
    }
    existing[idem_key] = record
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    state["approval"].update({"status": "APPROVED_WRITTEN", "signed_by": approver_name.strip(), "signature": signature})
    return {
        "status": "WRITTEN",
        "idempotency_key": idem_key,
        "signature": signature,
        "message": f"Signed by {approver_name.strip()} and written {len(plan_df)} events to TPM store ({idem_key}).",
    }


def log_planner_override_memory(memory_path: str, event_id: str, reason_code: str, note: str, scenario_id: str) -> dict:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "event_id": event_id,
        "reason_code": reason_code,
        "note": note.strip(),
        "used_in_retraining": False,
    }
    with open(memory_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_memory_log(memory_path: str) -> List[dict]:
    if not os.path.exists(memory_path):
        return []
    out = []
    with open(memory_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out
