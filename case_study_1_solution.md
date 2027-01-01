# Case Study 1: CPG Trade Promotion Planning — Practical Solution Spec

> **Source Case Study:** [Multi-agent system case studies GenAI and agentic AI.pdf](file:///c:/Users/madhu/Desktop/c5i/Multi-agent%20system%20case%20studies%20GenAI%20and%20agentic%20AI.pdf)  
> **GitHub Repo:** [https://github.com/avik106/cpg-trade-promo-planner](https://github.com/avik106/cpg-trade-promo-planner) *(private)* · **Local Demo App:** [http://localhost:8501](http://localhost:8501) (`streamlit run app.py`)  
> **Approach:** Deliberately **simple, explainable models and code** — add complexity only when a simpler layer falls short. No unverified dummy numbers are claimed as results.

---

## 1. Problem Statement (Inputs, Outputs & Layer Mapping)

**Decision & Owner:** A snacks company (**400 SKUs × 3 retail chains / ~1,200 stores**, spending **~20% of revenue** on trade promos) currently builds quarterly promo calendars in spreadsheets in **3–4 weeks**, breaking retailer rules and ignoring side effects. Goal: pick next quarter’s promos per retailer to maximize net incremental profit with **zero broken rules**. **Planners** explore scenarios; a **Category Manager** approves before anything goes to the retailer.

| Inputs (from Problem Statement) | Outputs (from Problem Statement) |
|---|---|
| Weekly POS sell-out by SKU and store | A calendar **per retailer** |
| Shipments | A forecast **with an interval** per event (`P10–P90`) |
| Price and promo history (`mechanic`, `depth`, `display`, `feature`) | **ROI** per event (standardized `True ROI`) |
| Competitor prices from syndicated data | A **short rationale** per event |
| Holiday calendar | A **pass or fail** constraint check (`R1–R8`) |
| Retailer agreements as PDFs | |
| Post-event reviews as slides and notes | |

**Target KPIs:** Promo WAPE beats planner estimate by **15+ pts** · positive incremental GP at equal spend · **0** constraint violations · cycle time **< 1 week** · **70%+** planner acceptance (shadow KPI).

### Which Layer Owns Which Requirement?
| Layer | Inputs Used | Outputs Produced |
|---|---|---|
| **Logic, Rules & Solver** *(Sec. 2)* | Prices, costs, contract JSON, ML forecasts | **Calendar per retailer**, exact **`True ROI`**, **`PASS / FAIL`** (`R1–R8`) |
| **Simple ML** *(Sec. 3)* | POS sell-out, shipments (check), promo/price history, competitor prices, holidays | Demand **forecast + `P10–P90` range**, promo lift & price elasticity |
| **GenAI (Text Only)** *(Sec. 4)* | Contract PDFs, review slides/notes, English requests, tool JSON | Contract JSON, cited past lessons, **short grounded rationale** |
| **Agentic AI** *(Sec. 5)* | Planner request, tool outputs, human approvals/overrides | Multi-step routing, **max 3-round** retry loop, signed write-back |
| **Deployment** *(Sec. 6)* | Real historical data & live feedback | Replay gate, shadow rollout, monitoring, monthly retraining |

---

## 2. Deterministic Core (ROI Math, Rules & Optimizer)

*Never use an LLM for profit math, budgets, or contract compliance.*

### 2.1 Profit, Spend & Margin Formulas
For SKU $s$, retailer $r$, week $w$, discount $d \in [0, 1]$, display $I_{\text{disp}}$, feature $I_{\text{feat}}$, manufacturer funding share $s_r$, and unit gross profit $m_s = W_s - C_{\text{mfg}, s}$:

$$P_{\text{promo}} = P_{\text{reg}}(1 - d), \quad F_{\text{mfg}} = P_{\text{reg}} \cdot d \cdot s_r, \quad W_{\text{eff}} = W - F_{\text{mfg}}$$
$$\text{Retailer Margin \%} = \frac{P_{\text{promo}} - W_{\text{eff}}}{P_{\text{promo}}}$$
$$\text{Cash Spend} = \underbrace{Q_{\text{base}} \cdot F_{\text{mfg}}}_{\text{baseline giveaway}} + \underbrace{\Delta Q_{\text{raw}} \cdot F_{\text{mfg}}}_{\text{incremental discount}} + \underbrace{I_{\text{disp}} C_{\text{disp}} + I_{\text{feat}} C_{\text{feat}}}_{\text{fixed fees}}$$
$$\text{Total Promo Cost} = \text{Cash Spend} + \underbrace{Q_{\text{dip}} \cdot m_s}_{\text{post-promo dip GP loss}}$$
$$\text{True ROI} = \frac{\text{Incremental Gross Profit} - \text{Total Promo Cost}}{\text{Total Promo Cost}}$$

*(Where $\Delta Q_{\text{raw}} = Q_{\text{promo}} - Q_{\text{base}}$, and Incremental GP subtracts any stolen sister-SKU margin.)*

### 2.2 Hard Contract Rules (`R1–R8`, Pure Python)
`R1` Stay under retailer budget cap · `R2` Max active promos per week · `R3` Max promos per SKU per quarter · `R4` Minimum cooldown weeks between promos on the same SKU · `R5` Allowed discount range · `R6` Retailer minimum margin floor · `R7` No overlapping promos on close substitutes (same store in prod) · `R8` Never sell below unit cost.

```python
def check_constraints(plan_df, c):
    v = []
    if plan_df["cash_spend"].sum() > c["budget_cap"]: v.append("R1_BUDGET_CAP")
    if (plan_df.groupby("week").size() > c["max_slots_wk"]).any(): v.append("R2_WEEKLY_SLOT_LIMIT")
    if (plan_df.groupby("sku_id").size() > c["max_events_sku"]).any(): v.append("R3_MAX_EVENTS_PER_SKU_QTR")
    for _, g in plan_df.sort_values("week").groupby("sku_id"):
        if (g["week"].diff().dropna() <= c["min_gap_wks"]).any(): v.append("R4_MIN_COOLDOWN_GAP")
    if ((plan_df["depth"] < c["d_min"]) | (plan_df["depth"] > c["d_max"])).any(): v.append("R5_DEPTH_BAND")
    if (plan_df["retailer_margin_pct"] < c["margin_floor"]).any(): v.append("R6_MARGIN_FLOOR")
    if has_substitute_overlap(plan_df): v.append("R7_NO_SUBSTITUTE_OVERLAP")
    if ((plan_df["unit_gp"] - plan_df["mfg_fund_per_unit"]) <= 0).any(): v.append("R8_NO_NEG_MARGIN")
    return {"status": "PASS" if not v else "FAIL", "violations": sorted(set(v))}
```

*Simple Rules Baseline:* Repeat last year’s promos where `true_roi > 0`, drop losing ones, and keep only events that pass `check_constraints()`. ML must beat this benchmark.

### 2.3 Calendar Optimizer (`MILP` — Not ML)
ML only *predicts* profit for each candidate `(SKU, week, mechanic)`. A binary solver (`scipy.optimize.milp` / HiGHS, or OR-Tools in prod) turns those predictions into the best valid calendar:
$$\max_{x \in \{0,1\}} \sum_{s,w,m} \text{NetGP}_{s,r,w,m} \cdot x_{s,r,w,m}$$
subject to `R1–R8` and at most one promo option per SKU-week.

```python
from scipy.optimize import milp, LinearConstraint, Bounds
# Minimize -NetGP with binary x in {0, 1}; lb_pin[i]=1 locks an override during repair
res = milp(c=-cands["net_gp"].to_numpy(), integrality=np.ones(len(cands)),
           bounds=Bounds(lb=lb_pin, ub=np.ones(len(cands))),
           constraints=LinearConstraint(A_rules, lb=-np.inf, ub=b_caps))
```

---

## 3. ML Section (Simple, Explainable 2-Model Design)

*Instead of one black-box model, split demand into **(1) normal sales** + **(2) extra lift from a promo**. Both are fast, interpretable, and easy to debug.*

### 3.1 Data Check & Leakage Control
- **Use POS sell-out, not shipments:** Shipments spike before promos when retailers stock up early; compare pre-promo shipments vs. POS first to confirm.
- **Time-based splits only:** Always train on past weeks and test on future weeks (never random K-fold). Lags and rolling averages use strictly past values (`shift(1)`).
- **Watch confounding:** Promos often land on holiday weeks. Modeling normal + holiday sales *first* prevents wrongly crediting discounts for holiday spikes. Check true lift with **holdout stores** where possible.

```python
df = df.sort_values(["retailer_id", "sku_id", "week"])
df["lag_52"] = df.groupby(["retailer_id", "sku_id"])["pos_units"].shift(52)
np_sales = df["pos_units"].where(df["promo_flag"] == 0)
df["roll4_np"] = np_sales.groupby([df["retailer_id"], df["sku_id"]]).transform(
    lambda s: s.shift(1).rolling(4, min_periods=1).mean()
)
```

### 3.2 Model 1 — Normal Baseline (`LightGBM`)
- **Job:** Predict what a product would sell **without any promotion**.
- **Training:** `LightGBM` trained on **non-promo weeks only** (`promo_flag == 0`, prod grain `SKU × store × week`).
- **Simple features:** `lag_52`, 4-week rolling normal average, week-of-year, `is_holiday`, regular price, SKU & retailer IDs.
- **Low–High interval (`P10–P90`):** Run `LightGBM` quantile mode (`alpha = 0.10` and `0.90`). *Practical calibration:* if the band captures fewer than 80% of holdout weeks, widen both edges slightly by a single safety margin learned on validation data.

### 3.3 Model 2 — Promo Uplift (`Log-Log Ridge Regression`)
- **Job:** Predict how much a promo **multiplies** normal demand using plain, inspectable slopes:

$$\ln\!\left(\frac{Q}{\hat{Q}_{\text{base}}}\right) = \beta_0 + \beta_1 \ln(1 - d) + \beta_2 I_{\text{disp}} + \beta_3 I_{\text{feat}} + \beta_4 \ln(1 - d_{\text{sister}}) + \beta_5 d_{t-1} + \beta_6 d_{t+1} + \beta_7 \ln(\text{CompIdx})$$

| Feature | Expected Sign | Plain-English Check (Review w/ Category Team) |
|---|---|---|
| Discount depth (`ln(1 - d)`) | `< 0` | Slope = **price elasticity** (bigger discount → higher sales) |
| Display / Feature (`0/1`) | `> 0` | In-store display or flyer adds extra lift |
| Sister SKU discount | `> 0` | Sister promo steals some sales (**cannibalization**) |
| Prev / Next week promo | `< 0` | Shoppers stock up (**pre-/post-promo dip**) |
| Competitor price ratio | `> 0` | Rival discount pulls buyers away |

- **Sparse SKUs (simple fix):** Fit with `Ridge` regularization (stops wild slopes on small data) and fall back to the **category average slope** when a SKU has fewer than ~5 historical promos. *(Future upgrade if needed: a **Bayesian hierarchical** model for cold-start SKUs.)*

### 3.4 How We Validate Both Models
$$\text{WAPE} = \frac{\sum |y_i - \hat{y}_i|}{\sum |y_i|}$$
- Report `WAPE` **separately** for promo weeks vs. normal weeks across rolling time folds (target: beat planner estimate by **15+ pts** on promo weeks).
- Check `P10–P90` coverage (% of actuals inside the band), compare predicted vs. actual lift after promos, and confirm every elasticity sign makes business sense.

---

## 4. GenAI Section (Unstructured Text Only — Never Math)

*Inputs handled:* Retailer PDFs, post-event slides/notes, English requests.  
*Outputs produced:* Verified contract JSON, cited review lessons, **short grounded rationale** per event.

| Task | Simple Approach | Evaluation |
|---|---|---|
| **Contract PDF → JSON** | Small LLM extracts fields into fixed schema; human verifies once | Field F1 on **50 labeled contracts** |
| **Past event RAG** | Keyword + embedding search over slides/notes with doc citations | Recall@k & citation accuracy |
| **English → Scenario JSON** | Parse request into validated JSON (reject ambiguous asks) | Exact-match on **100 written intents** |
| **Short rationale** | Draft 1–2 lines using **only** numbers from tool JSON | 100% numeric traceability |

```json
// Extracted Contract JSON (verified once by human)
{ "retailer_id": "RET_ID", "budget_cap": 0.0, "max_slots_wk": 0, "max_events_sku": 0,
  "min_gap_wks": 0, "d_min": 0.0, "d_max": 0.0, "margin_floor": 0.0, "funding_share": 0.0 }
```

```python
# Simple anti-hallucination check: reject LLM text if it invents any number
def verify_numbers_traced(text: str, tool_nums: set[float], tol: float = 0.6) -> bool:
    found = [float(x.replace(",", "")) for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]
    return all(any(abs(n - t) <= tol for t in tool_nums) for n in found)
```

- **Safety & Fallback:** Treat PDFs/notes as **untrusted text** (no tool access; flag `ignore budget` / `override cap`). If the LLM fails `verify_numbers_traced()` or is offline, fall back to a plain template *(optional HF API via `.env`)*.

## 5. Agentic AI Section (Orchestration, Retry Loop & Human Gate)

*Honest limit:* Normal batch scoring (`Data → ML → Solver → Rules`) works fine as a **plain Python script**. Agents add value for **interactive requests, retrying failed constraints (max 3 rounds), pulling review context, and gating human sign-off**.

```mermaid
flowchart TD
    U["Planner / Category Manager"] --> O["Orchestrator Agent"]
    O --> D["Data Agent (SQL, Read-only)"]
    O --> F["Forecast Agent (LightGBM + Elasticity, Read-only)"]
    O --> I["Insights Agent (RAG on Reviews, Read-only)"]
    D --> F
    F --> OPT["Optimization Agent (HiGHS / OR-Tools MILP)"]
    OPT --> C["Constraint Agent (Rule Engine, Veto Power)"]
    C -- "FAIL (max 3 rounds)" --> OPT
    C -- "PASS (0 violations)" --> N["Narrative Agent (Tool Outputs Only)"]
    I --> N
    N --> H{"Human Approval Gate (Category Manager)"}
    H -- "Approve & Sign" --> W["Write-Back Tool (Idempotent TPM API)"]
    H -- "Override + Reason" --> M["Long-Term Memory (Retraining + RAG)"]
```

| Agent / Tool | Job | Permissions |
|---|---|---|
| **Orchestrator** | Parses request, scores **3 retailers in parallel**, tracks state | **No DB or write access** |
| **Data Agent** | Pulls history/features, checks data freshness | **Read-only** |
| **Forecast Agent** | Calls baseline + uplift models | **Read-only** |
| **Insights Agent** | Finds past review risks with citations (RAG) | **Read-only** |
| **Optimization Agent** | Solves `MILP`; re-runs pinned scenarios | **Read-only** |
| **Constraint Agent** | Runs `check_constraints()` (`R1–R8`) | **Read-only, VETO power** |
| **Narrative Agent** | Writes short pitch from tool JSON only | **Read-only** + number check |
| **Write-Back Tool** | Sends approved plan to TPM API | **Signed approval + idempotent** |

```python
# State lives in a shared JSON dict (NOT chat history). Loop capped at 3 rounds.
for r in range(1, 4):
    plan = solve_milp(cands, contract, pinned=state["pinned"])
    audit = check_constraints(plan, contract)
    if audit["status"] == "PASS": break
    state = relax_conflicts(state, audit["violations"], r)

# Human-signed, retry-safe write-back (duplicate calls do nothing)
def write_back_to_tpm(state, store):
    assert state["approval"]["status"] == "SIGNED", "Blocked: needs manager approval"
    k = state["approval"]["idempotency_key"]
    if k in store: return {"status": "ALREADY_WRITTEN"}
    store[k] = {"hash": sha256(state["events"]), "by": state["approval"]["signed_by"]}
    return {"status": "WRITTEN"}
```

## 6. Deployment Section (Practical Rollout Plan)

| Layer | Prototype (`This Repo`) | Production (`400 SKUs × 1,200 Stores`) |
|---|---|---|
| **Data** | Local CSV / JSON / PDF / PPTX | Lakehouse (**Snowflake / Databricks**), feature store, weekly refresh |
| **Models** | `LightGBM` + `Ridge` log-log | **MLflow** registry; weekly batch baseline + scenario uplift API |
| **Agent runtime** | [agents_mini.py](file:///c:/Users/madhu/Desktop/c5i/agents_mini.py) + Streamlit ([app.py](file:///c:/Users/madhu/Desktop/c5i/app.py)) | Containerized workflow (e.g., **LangGraph** on K8s) + tool APIs (**MCP**) |
| **Solver / Rules** | `scipy.optimize.milp` + Python | **OR-Tools / Pyomo** solver service + rule microservice |
| **LLMs & RAG** | `.env` HF API (local fallback) + text search | Gateway (routing, caching, limits): small model (extract), larger (chat/summary) |
| **Security** | Local JSON log + SHA-256 sign | **SSO**, **RBAC per retailer**, secrets vault, full tool-call audit log |
| **Release gate** | Code checks + `AppTest` | Replay **50 past planning scenarios** with known outcomes before release |
| **Rollout** | Built-in demo + `Upload Real Data` | **1 quarter shadow mode** → **1 retailer / 1 category** → full scale |
| **Monitoring** | Streamlit KPI scorecard | Forecast drift, data freshness, tool errors/loops, cost/latency, override rate |
| **Feedback** | `long_term_memory.jsonl` | Post-event actuals + planner overrides → **monthly retraining** |

### Simple Start / Stop Rules & Practical Risks
- **Widen rollout** when approved plans have **0 violations**, promo WAPE beats planners by **≥15 pts**, acceptance is **≥70%**, and realized GP beats last year.
- **Stop / roll back** if any rule violation slips through, forecast error jumps **>5 pts** for 2 cycles, planner overrides exceed **50%**, or data is **>7 days** stale → switch to read-only advisory mode.
- **Two easy fixes for common real-world bugs:**
  1. *Same SKU picked every week?* Cap promos per SKU per quarter and limit category concentration.
  2. *Solver timeout or LLM outage?* Return the best valid plan found so far (or skip LLM text and show plain tables).

## Appendix: Live Prototype UI Demo Screenshots (`http://localhost:8501`)

Live screenshots captured from the updated Streamlit app ([app.py](file:///c:/Users/madhu/Desktop/c5i/app.py)) running on sample fixture data (`prototype_data/`) for workflow demonstration only; also supports uploading real CSV/JSON/PPTX/MD data.

1. **Tab 1 — Promo Calendar & Rules:** ![Promo Calendar & Rules](screenshots/ui_tab1_calendar.png)
2. **Tab 2 — Multi-Agent Flow & Traceability:** ![Multi-Agent Flow](screenshots/ui_tab2_agents.png)
