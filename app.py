"""PC Build Studio — interactive Streamlit front end for the existing OPT advisor.

UI-only redesign. The rule-based, few-shot OPT and LoRA extraction paths,
compatibility engine, historical metrics and download formats remain intact.
Run with: streamlit run app.py
"""
from __future__ import annotations

import html
import json
import logging
import re
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

import advisor as A
import evaluation_summary as V
import pc_engine as E


st.set_page_config(
    page_title="PC Build Studio • OPT-125M",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styled HTML blocks below contain only controlled copy or escaped catalogue data.
st.markdown("""
<style>
:root { --ink:#eaf0ff; --muted:#9caecd; --accent:#a78bfa; --cyan:#67e8f9; --line:rgba(177,195,237,.16); }
.stApp { background: radial-gradient(ellipse 60% 40% at 75% 0%, rgba(104,62,202,.20), transparent 72%), radial-gradient(ellipse 60% 40% at 0% 30%, rgba(9,116,147,.10), transparent 75%), #080d18; }
[data-testid="stHeader"] { background:rgba(8,13,24,.60); }
[data-testid="stSidebar"] { background:linear-gradient(175deg,#111728,#0b1423 76%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.8rem; }
.block-container { max-width:1320px; padding-top:1.8rem; padding-bottom:4rem; }
h1,h2,h3 {letter-spacing:-.028em;}
.pc-hero { position:relative; overflow:hidden; border-radius:25px; padding:38px 44px; margin:0 0 19px;
  border:1px solid rgba(189,153,255,.23); background:linear-gradient(115deg, rgba(42,26,86,.95), rgba(18,36,65,.90) 66%, rgba(9,65,79,.62));
  box-shadow:0 28px 70px rgba(0,0,0,.20); }
.pc-hero:after { content:""; width:260px; height:260px; position:absolute; right:-65px; top:-70px;
  border-radius:50%; border:45px solid rgba(118,231,238,.065); box-shadow:0 0 0 60px rgba(157,118,248,.035); pointer-events:none; }
.pc-eyebrow { font-size:.76rem; text-transform:uppercase; letter-spacing:.19em; font-weight:800; color:#83f0ec; }
.pc-hero h1 { font-size:clamp(2.2rem,4.3vw,4.1rem); letter-spacing:-.06em; line-height:1.10; font-weight:850;
  color:#fafaff; margin:13px 0 15px; max-width:890px; }
.pc-hero h1 span { background:linear-gradient(90deg,#c5a6ff,#75edfa); background-clip:text; -webkit-background-clip:text; color:transparent; }
.pc-hero p {color:#c4d2e8; line-height:1.7; font-size:1.04rem; max-width:680px; margin:0;}
.pc-tags { display:flex; flex-wrap:wrap; gap:9px; margin-top:24px; }
.pc-tag {border-radius:999px; padding:6px 13px; color:#dcdefb; background:rgba(237,239,255,.075);
  border:1px solid rgba(226,236,255,.16); font-size:.76rem; font-weight:700;}
.pc-stat-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:9px 0 24px;}
.pc-stat {border:1px solid var(--line); border-radius:17px; background:rgba(17,28,48,.88); padding:16px 18px;}
.pc-stat .k {font-size:.76rem;color:#98a8cc;text-transform:uppercase;letter-spacing:.10em;}
.pc-stat .v {font-size:1.02rem; color:#f4f6ff; font-weight:750; margin-top:6px; }
.pc-section {display:flex;align-items:center;gap:12px;margin:30px 0 15px;}
.pc-num {width:35px;height:35px;display:flex;align-items:center;justify-content:center;border-radius:11px;
  color:#e5d4ff;font-size:.83rem;font-weight:800;border:1px solid rgba(193,164,255,.3); background:rgba(135,100,227,.22);}
.pc-section h2 {font-size:1.5rem!important;margin:0!important;font-weight:780; color:#f1f5ff;}
.pc-section-desc {color:#9eafcc;font-size:.89rem;margin:-8px 0 17px 47px;}
.pc-card { border-radius:18px; border:1px solid rgba(175,198,233,.15); padding:21px;
 background:linear-gradient(160deg,rgba(21,31,52,.94),rgba(16,26,44,.80)); margin-bottom:12px;}
.pc-card-kicker {font-size:.75rem;text-transform:uppercase;letter-spacing:.12em;color:#9baed4;font-weight:800;}
.pc-card-value {font-size:1.75rem;font-weight:800;letter-spacing:-.045em;color:#f3f6ff; margin:8px 0 5px;}
.pc-card-note {font-size:.83rem;color:#a7b7d2;line-height:1.5;}
.pc-process {border-radius:16px;padding:15px 17px;border:1px solid rgba(151,184,232,.13);
 background:rgba(17,27,48,.70); min-height:125px;}
.pc-process .step {color:#85e8ee;font-size:.75rem;letter-spacing:.12em;font-weight:850;}
.pc-process strong {display:block;color:#f0f4ff;margin:8px 0 4px;}
.pc-process span {color:#a8b8d3;font-size:.85rem;line-height:1.5;}
.pc-chip {display:inline-flex;border:1px solid rgba(152,182,232,.25);background:rgba(101,117,177,.14);
 border-radius:999px;padding:6px 12px;margin:0 7px 8px 0;color:#e5eaff;font-size:.85rem;font-weight:650;}
.pc-chip.strong {border-color:rgba(99,232,223,.33);color:#9dfaf2;background:rgba(53,170,172,.11);}
.pc-annotation {margin:8px 0;color:#9aacc9;font-size:.85rem;line-height:1.55;}
.pc-score {margin:12px 0 16px;}
.pc-score-head {display:flex;align-items:center;justify-content:space-between;margin:0 0 7px;gap:8px;}
.pc-score-head span {font-size:.8rem;color:#d4def1;}
.pc-score-head b {font-size:.82rem;color:#eef7ff;}
.pc-score-track {background:#25334b;height:8px;border-radius:99px;overflow:hidden;}
.pc-score-fill {height:100%;background:linear-gradient(90deg,#9b7cf6,#75e6ed);border-radius:99px;}
.pc-part { background:linear-gradient(140deg,rgba(21,36,61,.90),rgba(19,26,46,.90));border:1px solid rgba(156,189,236,.14);
 border-radius:17px;padding:18px 18px 15px;margin-bottom:12px;min-height:165px; }
.pc-part-label {font-size:.74rem;font-weight:800;letter-spacing:.11em;color:#8edfeb;text-transform:uppercase;}
.pc-part-name {color:#f5f8ff;font-size:1.02rem;font-weight:720;line-height:1.46;margin:12px 0 10px;min-height:43px;}
.pc-part-footer {display:flex;align-items:center;justify-content:space-between;gap:8px;}
.pc-part-price {font-weight:820;color:#caafff;font-size:1.12rem;}
.pc-part-desc {font-size:.79rem;color:#9caecb;margin-top:9px;line-height:1.55;}
.pc-budget-track {height:14px;border-radius:999px;background:#26364f;overflow:hidden;margin:14px 0 9px;}
.pc-budget-fill {height:100%;border-radius:999px;background:linear-gradient(90deg,#8b79f7,#63dfdc);}
.pc-footer {padding:22px 0 7px;margin-top:33px;border-top:1px solid var(--line);color:#91a2be;font-size:.80rem;}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {background:linear-gradient(95deg,#7b59e6,#556de0)!important;
 color:white!important;border:0!important;border-radius:11px!important;font-weight:750!important;box-shadow:0 7px 24px rgba(92,78,196,.30);}
.stButton button, .stDownloadButton button { border-radius:11px!important;}
[data-testid="stMetric"] {background:rgba(18,32,53,.74);padding:17px;border:1px solid var(--line);border-radius:15px;}
[data-testid="stMetricValue"] {font-size:clamp(1.15rem,2.2vw,1.9rem);}
[data-testid="stExpander"] {border-color:rgba(172,197,232,.15);border-radius:13px;}
@media(max-width:900px){ .pc-hero{padding:28px 24px}.pc-stat-grid{grid-template-columns:1fr}.pc-hero h1{font-size:2.45rem;} }
</style>
""", unsafe_allow_html=True)


def safe(value: object) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def section(number: str, title: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="pc-section"><span class="pc-num">{safe(number)}</span><h2>{safe(title)}</h2></div>'
        + (f'<p class="pc-section-desc">{safe(detail)}</p>' if detail else ""),
        unsafe_allow_html=True,
    )


def chip(label: str, strong: bool = False) -> str:
    css = "pc-chip strong" if strong else "pc-chip"
    return f'<span class="{css}">{safe(label)}</span>'


def format_money(amount: object) -> str:
    try:
        return f"RM {float(amount):,.2f}"
    except (TypeError, ValueError):
        return "—"


@st.cache_data(show_spinner=False)
def saved_model_accuracy() -> pd.DataFrame:
    return V.read_accuracy_table(A.ROOT, "manual_ood")


@st.cache_resource
def load_engine():
    return A.load_engine()


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model(mode: str):
    return A.ModelSession(mode)


engine = load_engine()
accuracy_table = saved_model_accuracy()

# Sidebar is a compact configuration panel; all substantive work stays in the main canvas.
with st.sidebar:
    st.markdown('<div class="pc-eyebrow">⚡ OPT / BUILD LAB</div>', unsafe_allow_html=True)
    st.markdown("### Control center")
    st.caption("Configure your advisor and choose the NLP extraction method.")
    st.divider()
    available = A.available_modes()
    mode = st.selectbox(
        "NLP extraction model",
        available,
        index=0,
        key="nlp_mode",
        help="Only the LoRA choice uses fine-tuned weights; the pretrained model uses few-shot prompting.",
    )
    if A.adapter_ready("extract"):
        st.success("LoRA adapter detected")
    else:
        st.warning("LoRA adapter missing — other modes are still available")
    with st.expander("How model choices work"):
        st.markdown(
            "**Rule-based** — quick deterministic extraction.\n\n"
            "**Pretrained OPT** — original 125M checkpoint with few-shot examples.\n\n"
            "**Fine-tuned OPT** — base checkpoint + trained LoRA adapter.\n\n"
            "All modes share the same hardware recommendation engine."
        )
    st.divider()
    strategy_label = st.selectbox(
        "Build strategy",
        ["Best Match", "Closest under budget"],
        key="strategy_choice",
        help="Best Match prioritizes the chosen usage. Closest under budget maximizes budget use while satisfying constraints.",
    )
    budget_strategy = "best_value" if strategy_label == "Best Match" else "closest_to_budget"
    st.divider()
    st.markdown("#### Model performance")
    st.caption("Saved offline evaluation · not live accuracy")
    if accuracy_table.empty:
        st.info("Comparable accuracy data are not available.")
    else:
        for _, score in accuracy_table.iterrows():
            label = str(score["Model"]).replace("OPT-125M", "OPT 125M")
            val = max(0., min(100., float(score["Field accuracy (%)"])))
            st.markdown(
                '<div class="pc-score"><div class="pc-score-head">'
                f'<span>{safe(label)}</span><b>{val:.2f}%</b></div>'
                '<div class="pc-score-track">'
                f'<div class="pc-score-fill" style="width:{val:.2f}%"></div>'
                '</div></div>', unsafe_allow_html=True,
            )
        st.caption(f"{int(accuracy_table['Test queries'].iloc[0])} manually written queries; metrics predate recent typo fixes.")
    st.divider()
    st.caption(f"Dataset pricing: USD 1 = RM {E.USD_TO_MYR:.2f} (fixed, not live).")
    st.caption("First OPT use downloads the official base model; CPU inference and free-host memory may be limiting.")


# Page introduction.
st.markdown(
    '<section class="pc-hero">'
    '<div class="pc-eyebrow">YOUR PERSONAL PC CONFIGURATOR · POWERED BY NLP</div>'
    '<h1>Build smarter.<br><span>Find your perfect setup.</span></h1>'
    '<p>Tell us what you need — in English, Malay, or Manglish. '
    'Our advisor extracts your requirements, searches real component data, '
    'and puts together a budget-aware PC build.</p>'
    '<div class="pc-tags"><span class="pc-tag">✦ OPT-125M</span>'
    '<span class="pc-tag">⌘ Natural-language input</span>'
    '<span class="pc-tag">✓ Compatibility checks</span>'
    '<span class="pc-tag">↗ MYR pricing</span></div></section>', unsafe_allow_html=True,
)

st.markdown(
    '<div class="pc-stat-grid">'
    '<div class="pc-stat"><div class="k">3 extraction methods</div><div class="v">Rules · Few-shot · LoRA</div></div>'
    '<div class="pc-stat"><div class="k">11 product categories</div><div class="v">Core parts + accessories</div></div>'
    '<div class="pc-stat"><div class="k">Your input matters</div><div class="v">Review before building</div></div>'
    '</div>', unsafe_allow_html=True,
)

section("01", "Tell us what you need", "Start with a sentence or try one of these examples. Typos and shorthand are welcome.")
examples = [
    ("🎮 Gaming setup", "i wan gamming pc bjt4.5k 2x8 ram, 1tb nvme, no moniter"),
    ("💻 Coding & study", "Need PC for coding and study, RM3.5k, 32GB ram 512 SSD, no mouse"),
    ("🎨 Creator workstation", "Nak PC utk editing video, bajet 6k, Ryzen CPU, 32GB RAM and 2tb SSD"),
]
ex_cols = st.columns(3)
for idx, (label, example) in enumerate(examples):
    if ex_cols[idx].button(label, key=f"quick_prompt_{idx}", use_container_width=True):
        st.session_state["request_text"] = example

left, right = st.columns([2.05, 1], gap="large")
with left:
    with st.container(border=True):
        with st.form("query_form", clear_on_submit=False):
            query = st.text_area(
                "Describe your ideal PC",
                key="request_text",
                placeholder=(
                    "e.g. Need a gaming pc around RM4500, 16GB RAM, 1TB NVMe, "
                    "prefer NVIDIA, no keyboard or mouse..."
                ),
                height=160,
                max_chars=1500,
            )
            analyse = st.form_submit_button(
                "✦ Analyse my requirements", type="primary", use_container_width=True
            )
        st.caption("We analyse your request only when you press the button. You can edit everything in step 2.")
with right:
    st.markdown(
        '<div class="pc-card"><div class="pc-card-kicker">⚡ How it works</div>'
        '<div class="pc-card-value">3 simple steps</div>'
        '<div class="pc-card-note">1. Write your requirements<br>'
        '2. Check what NLP understood<br>'
        '3. Generate and compare your build</div></div>', unsafe_allow_html=True,
    )
    st.info("💡 Try natural language: ‘bjet3k’, ‘ram 2x8’, ‘1tb nvme’, ‘xnak monitor’.")

if analyse:
    if not query.strip():
        st.warning("Please enter a request before analysing.")
    else:
        t0 = time.perf_counter()
        try:
            if mode == A.BASELINE:
                req, source, raw, report = A.analyse_requirements(query, engine.d, mode=mode)
            else:
                with st.spinner("Loading OPT and extracting your PC requirements…"):
                    session = load_model(mode)
                    req, source, raw, report = A.analyse_requirements(
                        query, engine.d, mode=mode, model_session=session
                    )
        except Exception as exc:
            logging.exception("NLP analysis failed")
            req, source, raw, report = A.analyse_requirements(
                query, engine.d, mode=A.BASELINE
            )
            source = f"Rule-based fallback (selected model failed: {type(exc).__name__})"
            st.warning("The selected OPT model could not run. We used the rule-based method instead; check deployment logs.")
        elapsed = time.perf_counter() - t0
        st.session_state.update({
            "parsed": req,
            "source": source,
            "raw": raw,
            "field_report": report,
            "analysis_seconds": elapsed,
            "parsed_query": query,
            "request_id": st.session_state.get("request_id", 0) + 1,
        })
        st.session_state.pop("build_result", None)
        st.session_state.pop("build_confirmed", None)
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "selected_mode": mode,
            "actual_source": source,
            "query": query,
            "elapsed_s": round(elapsed, 3),
            "model_only_prediction": req.get("model_prediction"),
            "confirmed_extraction_before_review": {
                key: req.get(key) for key in (
                    "use_case", "budget", "currency", "cpu_brand", "gpu_brand",
                    "ram_gb", "storage_gb", "extras", "compact"
                )
            },
            "raw_model_output": raw,
        }
        history = st.session_state.setdefault("analysis_history", [])
        history.append(entry)

if "parsed" in st.session_state:
    req = st.session_state["parsed"]
    rid = st.session_state["request_id"]
    section("02", "Review extracted requirements", "Confirm budgets and component constraints before requesting a build.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Analysis time", f"{st.session_state['analysis_seconds']:.2f}s")
    m2.metric("Detected catalogue filters", int(req.get("attribute_count", 0)))
    actual = st.session_state["source"]
    used_fallback = "fallback" in actual.lower()
    m3.metric("Actual extraction method", "Rule-based fallback" if used_fallback else actual.split(" + ")[0])
    st.caption("Your request: " + st.session_state["parsed_query"])

    core_labels = [
        ("🎯 Use", str(req.get("use_case", "general")).replace("_", " ").title()),
        ("💰 Budget", f"{req.get('currency','MYR')} {float(req.get('budget', 0)):,.0f}"),
        ("🧠 RAM", (str(req.get("ram_gb")) + " GB") if req.get("ram_gb") else "Auto"),
        ("💾 SSD", (str(req.get("storage_gb")) + " GB") if req.get("storage_gb") else "Auto"),
        ("⚙️ CPU", str(req.get("cpu_brand", "any")).title()),
        ("🎮 GPU", str(req.get("gpu_brand", "any")).title()),
    ]
    st.markdown(
        '<div style="margin:12px 0 9px">'
        + "".join(chip(f"{label}: {value}", strong=(value not in ("Auto", "Any")))
                  for label, value in core_labels)
        + '</div>', unsafe_allow_html=True,
    )
    if req.get("typo_corrections"):
        st.info("Interpreted wording: " + str(req.get("corrected_text", st.session_state["parsed_query"])))
    if req.get("budget_is_default"):
        st.info(f"No explicit budget detected, so RM {req['budget']:,.0f} is currently the default. Edit it below.")
    if re.search(
        r"(?i)\b(?:no|without|don't need|dont need|avoid)\s+(?:dedicated\s+|discrete\s+)?(?:gpu|graphics\s+card|video\s+card)\b",
        st.session_state["parsed_query"],
    ):
        st.warning("You requested no discrete GPU. This prototype cannot strictly enforce that exclusion across all profiles; verify the parts list.")
    if st.session_state.get("raw"):
        with st.expander("🔍 View raw OPT response and model-only JSON"):
            st.code(st.session_state["raw"], language="text")
            st.json(req.get("model_prediction"))
            st.caption("Final review values may incorporate explicit user text and deterministic verification.")
    if st.session_state.get("analysis_history"):
        last = st.session_state["analysis_history"][-1]
        st.download_button(
            "↓ Download this extraction (JSON)",
            json.dumps(last, ensure_ascii=False, indent=2, default=str),
            file_name="pc_advisor_last_nlp_prediction.json",
            mime="application/json",
            key=f"prediction_{rid}",
        )

    with st.expander("View all detected / automatic catalogue attributes"):
        report = st.session_state["field_report"]
        for label, source in (
            ("Detected from your message", "User-stated"),
            ("Auto-selected defaults", "Default"),
            ("Unavailable catalogue attributes", "Unavailable"),
        ):
            rows = report[report["Source"].eq(source)]
            if len(rows):
                st.markdown(f"**{label} · {len(rows)}**")
                st.dataframe(rows, hide_index=True, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### ⚙️ Customize your build")
        st.caption("NLP suggestions are pre-filled. Your corrections override the extracted values.")
        with st.form(f"review_{rid}"):
            c1, c2, c3 = st.columns(3)
            uses = list(E.USE_CASES)
            detected_use = req.get("use_case", "general")
            use = c1.selectbox("PC usage", uses,
                               index=uses.index(detected_use) if detected_use in uses else 0,
                               format_func=lambda x: x.replace("_", " ").title())
            budget = c2.number_input("Maximum budget", min_value=100, max_value=100000,
                                     value=max(100, min(100000, int(req.get("budget") or A.DEFAULT_BUDGET_MYR))), step=100)
            currs = ["MYR", "USD"]
            curr = str(req.get("currency", "MYR"))
            currency = c3.selectbox("Budget currency", currs, index=currs.index(curr) if curr in currs else 0)
            c1, c2, c3 = st.columns(3)
            cpus = ["any", "amd", "intel"]
            cpu = str(req.get("cpu_brand", "any"))
            cpu_brand = c1.selectbox("CPU preference", cpus, index=cpus.index(cpu) if cpu in cpus else 0)
            gpus = ["any", "nvidia", "amd", "intel"]
            gpu = str(req.get("gpu_brand", "any"))
            gpu_brand = c2.selectbox("GPU preference", gpus, index=gpus.index(gpu) if gpu in gpus else 0)
            ram = c3.number_input("Minimum RAM (GB; 0 = Auto)", min_value=0, max_value=1024,
                                  value=max(0, int(req.get("ram_gb") or 0)), step=8)
            c1, c2, c3 = st.columns(3)
            storage = c1.number_input("Minimum SSD (GB; 0 = Auto)", min_value=0,
                                      max_value=100000, value=max(0, int(req.get("storage_gb") or 0)), step=250)
            compact = c2.checkbox("Compact case", value=bool(req.get("compact", False)))
            extras = c3.multiselect("Add peripherals", ["monitor", "keyboard", "mouse"],
                                    default=[x for x in req.get("extras", []) if x in {"monitor", "keyboard", "mouse"}])
            build = st.form_submit_button("⚡ Generate my PC build", type="primary", use_container_width=True)
        if build:
            confirmed = dict(req)
            confirmed.update({
                "use_case": use,
                "budget": budget,
                "currency": currency,
                "cpu_brand": cpu_brand,
                "gpu_brand": gpu_brand,
                "ram_gb": ram or None,
                "storage_gb": storage or None,
                "extras": extras,
                "compact": compact,
                "budget_strategy": budget_strategy,
            })
            st.session_state.pop("build_result", None)
            try:
                with st.spinner("Matching compatible hardware and checking the budget…"):
                    result, violations = A.recommend(engine, confirmed)
                st.session_state["build_result"] = (result, violations)
                st.session_state["build_confirmed"] = confirmed
            except Exception:
                logging.exception("Recommendation failed")
                st.error("Could not generate a build. Check the hardware catalogue and deployment logs.")

if "build_result" in st.session_state:
    result, violations = st.session_state["build_result"]
    section("03", "Your recommended build", "A catalogue-backed configuration based on your reviewed requirements.")
    if not result.get("ok", False):
        st.warning(str(result.get("message", "No matching configuration could be found.")))
        st.info("Try increasing your budget, choosing 'Any' brand, or reducing minimum memory/storage requirements.")
    else:
        total = float(result.get("total_myr") or 0)
        budget_myr = float(result.get("budget_myr") or 0)
        remaining = budget_myr - total
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total estimate", format_money(total))
        m2.metric("Budget", format_money(budget_myr))
        m3.metric("Remaining", format_money(remaining))
        m4.metric("Products selected", str(len(result.get("items", []))))
        fraction = total / budget_myr if budget_myr > 0 else 0
        st.markdown(
            '<div class="pc-card" style="margin-top:17px">'
            '<div class="pc-score-head"><span>Budget utilization</span>'
            f'<b>{max(0.,fraction)*100:.1f}%</b></div>'
            '<div class="pc-budget-track"><div class="pc-budget-fill"'
            f' style="width:{max(0.,min(100.,fraction*100)):.2f}%"></div></div>'
            '<div class="pc-card-note">Estimated catalogue prices in MYR. '
            'This is not a live retailer quote.</div></div>', unsafe_allow_html=True,
        )
        if violations:
            st.error("Compatibility checks flagged: " + "; ".join(map(str, violations)))
        else:
            st.success("Passed the simplified budget and compatibility rules in this prototype.")
        for warning in result.get("warnings", []):
            st.warning(str(warning))

        items = result.get("items", [])
        display_rows = [{
            "Component": E.CAT_LABEL.get(item["category"], item["category"]),
            "Product": item["name"],
            "Key specifications": item["spec"],
            "Price (RM)": round(item["price_myr"], 2),
        } for item in items]
        build_df = pd.DataFrame(display_rows)
        tab1, tab2, tab3 = st.tabs(["✦ Build overview", "📋 Full parts list", "🔎 Technical details"])
        with tab1:
            st.markdown("#### Your selected components")
            for start in range(0, len(items), 2):
                cols = st.columns(2)
                for offset, item in enumerate(items[start:start + 2]):
                    category = str(item.get("category", ""))
                    label = E.CAT_LABEL.get(category, category)
                    icon = {
                        "cpu": "🧠", "gpu": "🎮", "mobo": "🔌", "ram": "⚡",
                        "ssd": "💾", "psu": "🔋", "case": "🖥️", "cooler": "❄️",
                        "keyboard": "⌨️", "mouse": "🖱️", "monitor": "📺",
                    }.get(category, "✦")
                    with cols[offset]:
                        st.markdown(
                            '<div class="pc-part">'
                            f'<div class="pc-part-label">{icon} {safe(label)}</div>'
                            f'<div class="pc-part-name">{safe(item.get("name", "Unknown product"))}</div>'
                            '<div class="pc-part-footer">'
                            f'<div class="pc-part-price">{safe(format_money(item.get("price_myr")))}</div>'
                            '<span class="pc-tag">Selected</span></div>'
                            f'<div class="pc-part-desc">{safe(str(item.get("spec", ""))[:180])}</div>'
                            '</div>', unsafe_allow_html=True,
                        )
            with st.container(border=True):
                st.markdown("#### Why this configuration?")
                st.write(E.template_explanation(result))
                st.caption("Explanation uses verified catalogue facts and a deterministic template. OPT handles requirement extraction, not component compatibility.")
        with tab2:
            st.dataframe(build_df, hide_index=True, use_container_width=True)
            st.download_button("↓ Download parts list (.csv)", build_df.to_csv(index=False).encode("utf-8"),
                               file_name="recommended_pc_build.csv", mime="text/csv")
        with tab3:
            st.caption("Inspect original dataset specifications for each selected component.")
            for item in items:
                label = E.CAT_LABEL.get(item["category"], item["category"])
                with st.expander(f"{label} · {item.get('name', '')}"):
                    st.write(str(item.get("spec", "")))
                    attrs = item.get("attributes", {})
                    if attrs:
                        st.dataframe(pd.DataFrame([
                            {"Attribute": k, "Dataset value": str(v)} for k, v in attrs.items()
                        ]), hide_index=True, use_container_width=True)

section("04", "Model lab & evaluation", "Explore the historical benchmark and download recorded experiment outputs.")
left, right = st.columns([1.15, 1], gap="large")
with left:
    with st.container(border=True):
        st.markdown("#### Accuracy comparison")
        if accuracy_table.empty:
            st.info("Comparable saved results are not available.")
        else:
            st.dataframe(accuracy_table.style.format({
                "Field accuracy (%)": "{:.2f}%",
                "Exact-match accuracy (%)": "{:.2f}%",
                "Valid JSON (%)": "{:.2f}%",
            }), hide_index=True, use_container_width=True)
            st.bar_chart(accuracy_table.set_index("Model")[["Field accuracy (%)"]])
            st.caption("Same historical manual test set; raw model-only results, before recent typo fixes. These are not live accuracy measurements.")
with right:
    with st.container(border=True):
        st.markdown("#### Saved experiment downloads")
        files = {
            "Evaluation scores": "results/opt125m_evaluation.csv",
            "Model predictions": "results/opt125m_predictions.csv",
            "Training loss": "results/opt125m_training.csv",
            "Extra saved comparison": "results/model_comparison.csv",
            "Raw pretrained responses": "results/opt_raw_predictions.csv",
        }
        for label, rel in files.items():
            path = A.ROOT / rel
            if path.is_file():
                st.download_button(f"↓ {label}", path.read_bytes(),
                                   file_name=path.name, mime="text/csv", key=f"saved_{path.name}",
                                   use_container_width=True)
        st.caption("Recorded outputs are from previous notebook runs—not fresh model predictions for this session.")

if st.session_state.get("analysis_history"):
    with st.expander("📥 View and export this session's NLP predictions"):
        log_df = pd.DataFrame([
            {**{k: v for k, v in record.items()
                if k not in ("model_only_prediction", "confirmed_extraction_before_review")},
             "model_only_prediction": json.dumps(record.get("model_only_prediction"), ensure_ascii=False),
             "verified_fields": json.dumps(record.get("confirmed_extraction_before_review"), ensure_ascii=False)}
            for record in st.session_state["analysis_history"]
        ])
        st.dataframe(log_df, hide_index=True, use_container_width=True)
        st.download_button("↓ Download session predictions CSV", log_df.to_csv(index=False).encode("utf-8"),
                           file_name="streamlit_opt_predictions.csv", mime="text/csv")
        st.caption("Session history is temporary. Nothing is automatically uploaded to GitHub.")

st.markdown(
    '<div class="pc-footer">⚡ PC Build Studio · BMDS2123 NLP prototype · '
    'Models extract requirements; the recommendation engine checks simplified compatibility. '
    'Verify actual component fit, BIOS support and prices before purchasing.</div>',
    unsafe_allow_html=True,
)
