"""PC Build Advisor — compact, one-screen-at-a-time Streamlit interface.

The underlying rule-based/OPT extraction, catalogue matching, saved evaluation,
and trained LoRA adapter are unchanged. Use `streamlit run app.py`.

Designed to avoid a long vertically scrolling page: Describe, Review, Build and
Models are separate lightweight views. Smaller screens may still need scrolling.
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
    page_title="PC Build Advisor · Build your fit",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS is intentionally limited to appearance and spacing: no clipping, frozen
# body, fake buttons, or disabling page scroll for smaller/mobile screens.
st.markdown("""
<style>
:root{--ink:#19283E;--muted:#687992;--brand:#4F46E5;--edge:#DDE5F0;--surface:#FFFFFF;--page:#F3F6FA;}
.stApp,[data-testid="stAppViewContainer"]{background:#F3F6FA;color:var(--ink);}
[data-testid="stHeader"]{background:#F3F6FA!important;border-bottom:1px solid #E5EAF2;}
.block-container,[data-testid="stMainBlockContainer"]{
  max-width:1150px!important;padding-top:4.7rem!important;padding-bottom:1.25rem!important;
}
h1,h2,h3{letter-spacing:-.03em;color:#1B2940;}
/* Reference-inspired simple top navigation, without a crowded sidebar. */
.pc-brand{display:flex;align-items:center;gap:12px;margin:3px 0 8px;}
.pc-brand-icon{width:39px;height:39px;border-radius:12px;display:grid;place-items:center;
  background:#E8E8FF;color:#4339C0;font-size:21px;}
.pc-brand-name{color:#1A2C44;font-size:1.11rem;font-weight:820;line-height:1.2;}
.pc-brand-sub{color:#7A879A;font-size:.73rem;margin-top:2px;}
.pc-nav-caption{margin:5px 0 9px;color:#8895A8;font-size:.72rem;}
.pc-page-intro{border:1px solid #DAE3F0;border-radius:17px;background:linear-gradient(110deg,#FFFFFF 0%,#F4F7FF 78%,#EFF9F8 100%);
 padding:19px 24px;margin:8px 0 15px;box-shadow:0 8px 24px rgba(29,43,79,.04);}
.pc-page-intro h1{color:#1A2941;font-size:clamp(1.45rem,2.8vw,2rem);margin:0 0 5px;letter-spacing:-.04em;line-height:1.2;}
.pc-page-intro p{font-size:.87rem;color:#61718A;line-height:1.6;margin:0;}
.pc-pill{display:inline-block;background:#EDF0FF;border-radius:30px;color:#4940B3;font-weight:700;font-size:.73rem;padding:6px 10px;margin:10px 6px 0 0;}
.pc-h{font-size:1.13rem;font-weight:780;color:#1E2D46;margin:9px 0 6px;}
.pc-desc{font-size:.83rem;color:#6D7B91;line-height:1.45;margin:0 0 12px;}
.pc-soft{background:linear-gradient(160deg,#FFFFFF,#F6F8FF);border:1px solid #DFE6F2;
 border-radius:13px;padding:14px 16px;}
.pc-soft-k{color:#77859B;font-weight:650;font-size:.72rem;}
.pc-soft-v{color:#182842;font-size:1.18rem;font-weight:800;margin-top:4px;}
.pc-tip{background:#EEF4FF;border:1px solid #D8E3FB;border-radius:13px;
 padding:15px;color:#536581;font-size:.85rem;line-height:1.7;}
.pc-tip b{color:#253C67;}
.pc-tag{display:inline-flex;color:#4239B2;background:#EEEDFF;border:1px solid #DED9FF;
 border-radius:8px;padding:6px 10px;margin:0 6px 7px 0;font-size:.79rem;font-weight:650;}
.pc-progress{height:9px;background:#E6ECF5;overflow:hidden;border-radius:99px;}
.pc-progress>div{height:100%;background:linear-gradient(90deg,#6256D9,#1CA996);border-radius:99px;}
.pc-score-head{display:flex;justify-content:space-between;gap:10px;font-size:.84rem;color:#51637E;margin-bottom:6px;}
.pc-score-head b{color:#233451;}
.pc-scores{display:grid;gap:15px;}
.pc-note{color:#78869B;font-size:.77rem;line-height:1.6;}
/* Each page gets its own palette. */
.pc-section-blue{background:linear-gradient(180deg,#F4F7FF,#FFFFFF);border:1px solid #DEE7FA;border-radius:15px;padding:18px;}
.pc-section-mint{background:linear-gradient(180deg,#EFF9F7,#FFFFFF);border:1px solid #D8EFE9;border-radius:15px;padding:18px;}
.pc-section-lilac{background:linear-gradient(180deg,#F6F3FF,#FFFFFF);border:1px solid #E5DEFC;border-radius:15px;padding:18px;}
.pc-how{border:1px solid #E0E7F1;border-radius:15px;background:#FFFFFF;padding:19px 20px;min-height:138px;}
.pc-how .num{color:#574BD1;font-size:.73rem;font-weight:830;letter-spacing:.08em;}
.pc-how h3{font-size:1rem;margin:9px 0;}
.pc-how p{color:#697991;font-size:.84rem;line-height:1.5;margin:0;}
/* Actual Streamlit controls stay native, accessible, and clickable. */
[data-testid="baseButton-primary"],.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"]{
 color:white!important;background:#4F46E5!important;border:1px solid #4F46E5!important;
 box-shadow:0 4px 11px rgba(79,70,229,.13)!important;
}
[data-testid="baseButton-primary"]:hover{background:#4036C0!important;}
.stButton button,.stFormSubmitButton button,.stDownloadButton button{border-radius:10px!important;font-weight:620!important;}
[data-testid="stForm"]{background:linear-gradient(180deg,#FFFFFF,#FBFCFF);border:1px solid #DBE4F2;border-radius:15px;padding:14px 16px;}
[data-testid="stMetric"]{background:#FFFFFF;border:1px solid #DDE5F2;border-radius:12px;padding:12px 14px;}
[data-testid="stMetricLabel"]{color:#6C7D94;}
[data-testid="stMetricValue"]{color:#1B2C45;font-size:1.35rem;}
[data-testid="stExpander"]{background:#FAFBFF;border:1px solid #E0E7F1;border-radius:12px;}
[data-testid="stDataFrame"]{border-radius:10px;}
/* Selected journey radio is an intentional minimalist stepper. */
[data-testid="stRadio"] [role="radiogroup"]{gap:9px;flex-wrap:wrap;}
/* Do not style every Streamlit button as a navigation link. */
@media(max-width:780px){
 .block-container,[data-testid="stMainBlockContainer"]{padding-top:4.4rem!important;}
 .pc-page-intro{padding:15px 16px;} .pc-section-blue,.pc-section-mint,.pc-section-lilac{padding:12px;}
}
</style>
""", unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def money(value: object) -> str:
    try:
        return f"RM {float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def small_title(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="pc-h">{esc(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="pc-desc">{esc(subtitle)}</p>', unsafe_allow_html=True)


def go_to(label: str) -> None:
    """Switch pages only before the radio is instantiated on the next run."""
    st.session_state["_go_to"] = label
    st.session_state["main_page"] = "Build PC"
    st.rerun()


@st.cache_resource

def get_engine():
    return A.load_engine()


@st.cache_resource(max_entries=1, show_spinner=False)

def get_model(mode: str):
    return A.ModelSession(mode)


@st.cache_data(show_spinner=False)

def model_scores() -> pd.DataFrame:
    return V.read_accuracy_table(A.ROOT, "manual_ood")


engine = get_engine()
accuracy = model_scores()

# Inspired by the uploaded CyberShield reference: small logo + top-level page nav.
PAGES = ("Build PC", "Model Evaluation", "About")
page_to_open = st.session_state.pop("_main_go_to", None)
if page_to_open in PAGES:
    st.session_state["main_page"] = page_to_open
if st.session_state.get("main_page") not in PAGES:
    st.session_state["main_page"] = PAGES[0]

brand, nav_a, nav_b, nav_c = st.columns([3.4, 1.15, 1.5, .95], gap="small")
with brand:
    st.markdown(
        '<div class="pc-brand"><div class="pc-brand-icon">🖥️</div><div>'
        '<div class="pc-brand-name">PC Build Advisor</div>'
        '<div class="pc-brand-sub">Natural language PC recommendations · OPT-125M</div>'
        '</div></div>', unsafe_allow_html=True,
    )
for column, page_label in zip((nav_a, nav_b, nav_c), PAGES):
    with column:
        active = st.session_state["main_page"] == page_label
        if st.button(("● " if active else "") + page_label,
                     key="nav_" + page_label.replace(" ", "_"),
                     use_container_width=True, type="primary" if active else "secondary"):
            st.session_state["main_page"] = page_label
            st.rerun()
st.divider()
page = st.session_state["main_page"]

# Values are persisted even while the user switches between pages or steps.
mode = st.session_state.get("nlp_mode", A.available_modes()[0])
strategy_label = st.session_state.get("strategy_choice", "Best Match")
budget_strategy = "best_value" if strategy_label == "Best Match" else "closest_to_budget"
STEPS = ("1 · Describe", "2 · Review", "3 · Your build")
if page == "Build PC":
    st.markdown(
        '<div class="pc-page-intro"><h1>Find a PC that fits your needs.</h1>'
        '<p>Describe what you need in English, Malay or Manglish. '
        'Review the results and get a compatible parts recommendation.</p>'
        '<span class="pc-pill">✓ Real hardware catalogue</span>'
        '<span class="pc-pill">✓ Budget-aware</span>'
        '<span class="pc-pill">✓ Three NLP methods</span></div>',
        unsafe_allow_html=True,
    )
    next_step = st.session_state.pop("_go_to", None)
    if next_step in STEPS:
        st.session_state["pc_view"] = next_step
    view = st.radio("Builder step", STEPS, key="pc_view", horizontal=True,
                    label_visibility="collapsed")
    if view == STEPS[0]:
        small_title("What kind of PC are you looking for?", "One sentence is enough. You can use short forms, typos, English, Malay or Manglish.")
        model_col, style_col = st.columns([1.55, 1], gap="medium")
        with model_col:
            mode = st.selectbox("Requirement extraction model", A.available_modes(),
                                key="nlp_mode",
                                help="Rule-based, few-shot OPT or trained LoRA OPT.")
        with style_col:
            strategy_label = st.selectbox("Build strategy",
                                ["Best Match", "Closest under budget"], key="strategy_choice")
        st.caption("Fine-tuned adapter: " + ("available" if A.adapter_ready("extract") else "not found") +
                   " · OPT modes may download the base model on first use.")
        examples = (
            ("🎮 Gaming", "i wan gaming pc bjt4.5k 2x8 ram 1tb nvme, no moniter"),
            ("💻 Study / coding", "Need PC for coding, RM3.5k, 32GB RAM, 512 SSD, no mouse"),
            ("🎬 Editing", "Nak PC untuk video editing, bajet 6k, Ryzen, 32GB RAM 2TB SSD"),
        )
        ex_cols = st.columns(3, gap="small")
        for idx, (label, example) in enumerate(examples):
            if ex_cols[idx].button(label, key=f"example_{idx}", use_container_width=True):
                st.session_state["request_text"] = example
                st.rerun()

        main, hint = st.columns([2.3, 1], gap="medium")
        with main:
            with st.form("describe_form"):
                query = st.text_area(
                    "Your requirements", key="request_text", height=128, max_chars=1500,
                    placeholder="Example: Gaming PC under RM4500, 16GB RAM, 1TB SSD, Ryzen CPU, no monitor",
                )
                analyse = st.form_submit_button(
                    "Analyse requirements  →", type="primary", use_container_width=True
                )
        with hint:
            st.markdown(
                '<div class="pc-tip"><b>✦ Easy to get started</b><br>'
                'Tell us your <b>budget</b> and what you use the PC for.<br>'
                'Optional: <b>RAM, SSD, brand</b> and accessories.<br><br>'
                '<span style="color:#6860BF">Example: “nak gaming pc rm4k 16gb ram 1tb ssd”</span></div>',
                unsafe_allow_html=True,
            )
        if analyse:
            if not query.strip():
                st.warning("Enter at least a short PC requirement, or choose an example.")
            else:
                start = time.perf_counter()
                try:
                    if mode == A.BASELINE:
                        req, source, raw, report = A.analyse_requirements(query, engine.d, mode=mode)
                    else:
                        with st.spinner("Loading OPT and extracting requirements…"):
                            session = get_model(mode)
                            req, source, raw, report = A.analyse_requirements(
                                query, engine.d, mode=mode, model_session=session
                            )
                except Exception as exc:
                    logging.exception("NLP analysis failed")
                    req, _, raw, report = A.analyse_requirements(query, engine.d, mode=A.BASELINE)
                    source = f"Rule-based fallback (selected model error: {type(exc).__name__})"
                    st.warning("OPT was unavailable; rule-based extraction was used instead.")
                elapsed = time.perf_counter() - start
                st.session_state.update({
                    "parsed": req, "source": source, "raw": raw, "field_report": report,
                    "analysis_seconds": elapsed, "parsed_query": query,
                    "request_id": st.session_state.get("request_id", 0) + 1,
                })
                st.session_state.pop("build_result", None)
                st.session_state.pop("build_confirmed", None)
                st.session_state.setdefault("analysis_history", []).append({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "selected_mode": mode, "actual_source": source, "query": query,
                    "elapsed_s": round(elapsed, 3),
                    "model_only_prediction": req.get("model_prediction"),
                    "confirmed_extraction_before_review": {
                        k: req.get(k) for k in (
                            "use_case", "budget", "currency", "cpu_brand", "gpu_brand",
                            "ram_gb", "storage_gb", "extras", "compact"
                        )
                    },
                    "raw_model_output": raw,
                })
                go_to(STEPS[1])

    elif view == STEPS[1]:
        if "parsed" not in st.session_state:
            small_title("Review your requirements")
            st.info("Describe your PC first. Your detected requirements will appear here.")
            if st.button("← Describe my PC", type="primary"):
                go_to(STEPS[0])
        else:
            req = st.session_state["parsed"]
            small_title("Make sure we understood you", "Correct anything below before generating your build.")
            core = [
                ("Purpose", str(req.get("use_case", "general")).replace("_", " ").title()),
                ("Budget", f"{req.get('currency','MYR')} {float(req.get('budget') or 0):,.0f}"),
                ("RAM", f"{req['ram_gb']} GB" if req.get("ram_gb") else "Auto"),
                ("SSD", f"{req['storage_gb']} GB" if req.get("storage_gb") else "Auto"),
                ("CPU", str(req.get("cpu_brand", "any")).title()),
                ("GPU", str(req.get("gpu_brand", "any")).title()),
            ]
            st.markdown(
                '<div style="margin:2px 0 11px">' + ''.join(
                    f'<span class="pc-tag">{esc(k)}: {esc(v)}</span>' for k, v in core
                ) + '</div>', unsafe_allow_html=True,
            )
            if req.get("budget_is_default"):
                st.caption("No budget was detected; please confirm the default amount.")
            if req.get("typo_corrections"):
                with st.expander("See interpreted spelling/short forms"):
                    st.write(req.get("corrected_text", st.session_state.get("parsed_query", "")))
            if re.search(
                r"(?i)\b(?:no|without|don't need|dont need|avoid)\s+(?:dedicated\s+|discrete\s+)?(?:gpu|graphics\s+card|video\s+card)\b",
                st.session_state.get("parsed_query", ""),
            ):
                st.warning("No dedicated GPU was requested. The current hardware rules cannot strictly guarantee this; inspect the parts list.")

            rid = st.session_state["request_id"]
            with st.form(f"review_form_{rid}"):
                c1, c2, c3, c4 = st.columns(4, gap="medium")
                uses = list(E.USE_CASES)
                detected_use = req.get("use_case", "general")
                use = c1.selectbox("Main purpose", uses,
                    index=uses.index(detected_use) if detected_use in uses else 0,
                    format_func=lambda x: x.replace("_", " ").title())
                budget = c2.number_input("Maximum budget", min_value=100, max_value=100000,
                    value=max(100, min(100000, int(req.get("budget") or A.DEFAULT_BUDGET_MYR))), step=100)
                currs = ["MYR", "USD"]
                current = str(req.get("currency", "MYR"))
                currency = c3.selectbox("Currency", currs,
                    index=currs.index(current) if current in currs else 0)
                ram = c4.number_input("Min. RAM (GB)", min_value=0, max_value=1024,
                    value=max(0, int(req.get("ram_gb") or 0)), step=8,
                    help="0 lets the system select RAM automatically")

                c1, c2, c3, c4 = st.columns(4, gap="medium")
                storage = c1.number_input("Min. SSD (GB)", min_value=0, max_value=100000,
                    value=max(0, int(req.get("storage_gb") or 0)), step=250,
                    help="0 lets the system select storage automatically")
                cpus = ["any", "amd", "intel"]
                cpu = str(req.get("cpu_brand", "any"))
                cpu_brand = c2.selectbox("CPU brand", cpus, index=cpus.index(cpu) if cpu in cpus else 0)
                gpus = ["any", "nvidia", "amd", "intel"]
                gpu = str(req.get("gpu_brand", "any"))
                gpu_brand = c3.selectbox("GPU brand", gpus, index=gpus.index(gpu) if gpu in gpus else 0)
                compact = c4.checkbox("Compact case", value=bool(req.get("compact", False)))

                ext, submit = st.columns([2.1, 1], gap="medium")
                extras = ext.multiselect("Include accessories", ["monitor", "keyboard", "mouse"],
                    default=[x for x in req.get("extras", []) if x in {"monitor", "keyboard", "mouse"}])
                with submit:
                    st.markdown('<div style="height:23px"></div>', unsafe_allow_html=True)
                    build = st.form_submit_button("Generate PC build  →", type="primary", use_container_width=True)

            with st.expander("Advanced: extraction details and JSON"):
                st.caption(f"Method used: {st.session_state['source']} · "
                           f"{st.session_state['analysis_seconds']:.2f} seconds")
                st.caption(st.session_state.get("parsed_query", ""))
                if st.session_state.get("raw"):
                    st.code(st.session_state["raw"], language="text")
                    st.json(req.get("model_prediction"))
                report = st.session_state.get("field_report")
                if isinstance(report, pd.DataFrame):
                    st.dataframe(report, hide_index=True, use_container_width=True)
                history = st.session_state.get("analysis_history", [])
                if history:
                    st.download_button("Download extraction (JSON)",
                        json.dumps(history[-1], ensure_ascii=False, indent=2, default=str),
                        file_name="pc_advisor_last_nlp_prediction.json", mime="application/json")
            if build:
                confirmed = dict(req)
                confirmed.update({
                    "use_case": use, "budget": budget, "currency": currency,
                    "cpu_brand": cpu_brand, "gpu_brand": gpu_brand,
                    "ram_gb": ram or None, "storage_gb": storage or None,
                    "extras": extras, "compact": compact,
                    "budget_strategy": budget_strategy,
                })
                st.session_state.pop("build_result", None)
                try:
                    with st.spinner("Selecting compatible parts…"):
                        result, violations = A.recommend(engine, confirmed)
                    st.session_state["build_result"] = result, violations
                    st.session_state["build_confirmed"] = confirmed
                except Exception:
                    logging.exception("Recommendation failed")
                    st.error("Could not generate a build. See deployment logs for details.")
                else:
                    go_to(STEPS[2])

    elif view == STEPS[2]:
        if "build_result" not in st.session_state:
            small_title("Your recommended PC")
            st.info("Generate a build from your reviewed requirements first.")
            if st.button("← Review requirements", type="primary"):
                go_to(STEPS[1] if "parsed" in st.session_state else STEPS[0])
        else:
            result, violations = st.session_state["build_result"]
            small_title("Your recommended PC", "A compact overview of the selected components and budget.")
            if not result.get("ok", False):
                st.warning(str(result.get("message", "No compatible build found under these requirements.")))
                st.caption("Try a larger budget, Any CPU/GPU brand or more flexible minimum RAM/SSD.")
                if st.button("← Adjust requirements", type="primary"):
                    go_to(STEPS[1])
            else:
                total = float(result.get("total_myr") or 0)
                limit = float(result.get("budget_myr") or 0)
                remaining = limit - total
                items = result.get("items", [])
                metrics = st.columns(4, gap="small")
                metrics[0].metric("Total estimate", money(total))
                metrics[1].metric("Budget", money(limit))
                metrics[2].metric("Remaining", money(remaining))
                metrics[3].metric("Selected parts", str(len(items)))

                table, details = st.columns([2.05, 1], gap="medium")
                with table:
                    st.markdown("**PC components**")
                    parts = pd.DataFrame([{
                        "Component": E.CAT_LABEL.get(i.get("category", ""), i.get("category", "")),
                        "Selected product": i.get("name", ""),
                        "RM": round(float(i.get("price_myr") or 0), 2),
                    } for i in items])
                    # All ~8–11 parts are visible in the normal desktop viewport;
                    # the table itself stays scrollable on small screens.
                    frame_height = min(475, max(210, 35 * (len(parts) + 1) + 20))
                    st.dataframe(parts, hide_index=True, use_container_width=True,
                        height=frame_height, column_config={
                            "RM": st.column_config.NumberColumn("Price (RM)", format="%.2f")
                        })
                    st.download_button("↓ Download parts list (CSV)",
                        parts.to_csv(index=False).encode("utf-8"),
                        file_name="recommended_pc_build.csv", mime="text/csv")
                with details:
                    used = max(0., min(100., total / limit * 100)) if limit > 0 else 0
                    st.markdown(
                        '<div class="pc-soft"><div class="pc-soft-k">Budget used</div>'
                        f'<div class="pc-soft-v">{used:.1f}%</div>'
                        f'<div class="pc-progress" style="margin-top:9px"><div style="width:{used:.2f}%"></div></div>'
                        '</div>', unsafe_allow_html=True,
                    )
                    if violations:
                        st.error("Compatibility flags: " + "; ".join(map(str, violations)))
                    else:
                        st.caption("✓ Passed the prototype's simplified compatibility checks")
                    categories = [i.get("category", "") for i in items]
                    if categories:
                        chosen = st.selectbox("Inspect one component", categories,
                            format_func=lambda x: E.CAT_LABEL.get(x, x))
                        item = next((i for i in items if i.get("category") == chosen), None)
                        if item:
                            st.markdown(f"**{esc(item.get('name', ''))}**")
                            st.caption(str(item.get("spec", ""))[:270] or "No specification supplied")
                    if st.button("← Edit build", use_container_width=True):
                        go_to(STEPS[1])
                with st.expander("Why this build? · Warnings and full product attributes"):
                    st.write(E.template_explanation(result))
                    for note in result.get("warnings", []):
                        st.warning(str(note))
                    for i in items:
                        st.markdown(f"**{E.CAT_LABEL.get(i.get('category'), i.get('category'))}: {i.get('name', '')}**")
                        st.caption(str(i.get("spec", "")))

elif page == "Model Evaluation":
    st.markdown(
        '<div class="pc-page-intro"><h1>Model evaluation</h1>'
        '<p>Compare the rule-based baseline, pretrained OPT-125M (few-shot), '
        'and fine-tuned OPT-125M (LoRA) on the same saved test data.</p>'
        '</div>', unsafe_allow_html=True,
    )
    small_title("Compare NLP models", "Saved measurements from a shared 37-query evaluation, not live scores.")
    if accuracy.empty:
        st.info("Model evaluation results are not available in this repository.")
    else:
        summary, detail = st.columns([1.15, 1], gap="medium")
        with summary:
            st.markdown("**Field accuracy**")
            bars = []
            for _, r in accuracy.iterrows():
                value = min(100., max(0., float(r["Field accuracy (%)"])))
                bars.append(
                    '<div><div class="pc-score-head">'
                    f'<span>{esc(r["Model"])}</span><b>{value:.2f}%</b></div>'
                    f'<div class="pc-progress"><div style="width:{value:.2f}%"></div></div></div>'
                )
            st.markdown('<div class="pc-panel pc-scores">' + ''.join(bars) + '</div>',
                unsafe_allow_html=True)
        with detail:
            st.markdown("**Evaluation details**")
            st.dataframe(accuracy.style.format({
                "Field accuracy (%)": "{:.2f}%",
                "Exact-match accuracy (%)": "{:.2f}%",
                "Valid JSON (%)": "{:.2f}%",
            }), use_container_width=True, hide_index=True, height=178)
            st.caption("Scores were recorded before the latest typo and short-form improvements. "
                       "The rule-based and OPT models should be re-evaluated on new natural user queries.")
    with st.expander("Download stored evaluation data / current session"):
        files = {
            "Saved accuracy": "results/opt125m_evaluation.csv",
            "Previous predictions": "results/opt125m_predictions.csv",
            "Training loss": "results/opt125m_training.csv",
            "Raw model outputs": "results/opt_raw_predictions.csv",
        }
        for label, rel in files.items():
            path = A.ROOT / rel
            if path.is_file():
                st.download_button(f"↓ {label}", path.read_bytes(),
                    file_name=path.name, mime="text/csv", key=f"dl_{path.name}")
        history = st.session_state.get("analysis_history", [])
        if history:
            log_df = pd.DataFrame([{
                **{k: v for k, v in record.items()
                   if k not in ("model_only_prediction", "confirmed_extraction_before_review")},
                "model_only_prediction": json.dumps(record.get("model_only_prediction"), ensure_ascii=False),
                "verified_fields": json.dumps(record.get("confirmed_extraction_before_review"), ensure_ascii=False),
            } for record in history])
            st.download_button("↓ This session's NLP predictions", log_df.to_csv(index=False).encode("utf-8"),
                file_name="streamlit_opt_predictions.csv", mime="text/csv")

elif page == "About":
    st.markdown(
        '<div class="pc-page-intro"><h1>How the PC advisor works</h1>'
        '<p>From everyday descriptions to a practical PC build, with transparent model comparisons.</p>'
        '</div>', unsafe_allow_html=True,
    )
    a,b,c = st.columns(3, gap="medium")
    with a:
        st.markdown('<div class="pc-how"><div class="num">STEP 01</div><h3>Describe</h3>'
                    '<p>Enter needs in natural English, Malay or Manglish, including common short forms.</p></div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown('<div class="pc-how"><div class="num">STEP 02</div><h3>Review</h3>'
                    '<p>Check the detected budget, RAM, SSD, CPU and GPU preferences before proceeding.</p></div>',
                    unsafe_allow_html=True)
    with c:
        st.markdown('<div class="pc-how"><div class="num">STEP 03</div><h3>Build</h3>'
                    '<p>Explore a recommended parts list and estimated catalogue cost.</p></div>',
                    unsafe_allow_html=True)
    st.markdown('### NLP approaches')
    st.markdown(
        '**Rule-based baseline:** fixed patterns and term matching.  \n'
        '**Pretrained OPT-125M:** original base model with few-shot prompts.  \n'
        '**Fine-tuned OPT-125M:** base model with a trained LoRA adapter. '
        'The component selector and compatibility checks are separate from OPT.'
    )
    st.info('Evaluation scores are saved historical results, not real-time prediction accuracy. '
            'Catalogue prices and compatibility checks are simplified and should be verified before purchasing.')
    if st.button("Start building a PC →", type="primary"):
        st.session_state["main_page"] = "Build PC"
        st.session_state["_go_to"] = STEPS[0]
        st.rerun()

st.markdown(
    '<div class="pc-note" style="border-top:1px solid #E1E8F2;padding-top:14px;margin-top:20px">'
    'BMDS2123 NLP prototype · NLP extracts requests; catalogue rules select and validate components. '
    'Estimated prices are not live quotes. Check real hardware fit before purchase.</div>',
    unsafe_allow_html=True,
)
