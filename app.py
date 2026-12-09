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
import full_catalog as FC
import review_requirements as RR
import build_history as BH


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
.pc-review-band{background:linear-gradient(110deg,#F0F3FF,#F8FAFE);border:1px solid #DCE3F7;
 border-radius:14px;padding:12px 16px;margin:8px 0 13px;}
.pc-review-band b{color:#29335D;font-size:.85rem;}
.pc-review-band p{color:#687793;font-size:.79rem;margin:4px 0 0;}
.pc-review-count{display:inline-block;border-radius:20px;padding:3px 8px;
 background:#E7F7F0;color:#176B55;font-weight:750;font-size:.73rem;margin-left:8px;}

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
/* Full-width, equally aligned journey steps. The three cards always
   share the same width as the content panel above and the form below. */
.pc-stepper{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));width:100%;
  align-items:stretch;gap:12px;margin:12px 0 22px;}
.pc-step{display:flex;align-items:center;justify-content:center;gap:12px;min-width:0;
  border:1px solid #E0E6F1;border-radius:14px;background:#FFFFFF;
  padding:13px 12px;box-shadow:0 3px 11px rgba(30,49,87,.025);}
.pc-step-dot{width:32px;height:32px;flex:0 0 32px;border-radius:50%;display:grid;
  place-items:center;font-size:.84rem;font-weight:800;border:1px solid #D9E1EE;
  background:#F5F7FB;color:#73829A;}
.pc-step-label{font-size:.96rem;line-height:1.2;font-weight:750;color:#718097;white-space:nowrap;}
.pc-step.active{background:linear-gradient(110deg,#F0EEFF,#F8F7FF);
  border-color:#C8C3FF;box-shadow:0 6px 15px rgba(79,70,229,.07);}
.pc-step.active .pc-step-dot{background:#4F46E5;color:#FFFFFF;border-color:#4F46E5;}
.pc-step.active .pc-step-label{color:#272263;}
.pc-step.done{background:#F3FBF9;border-color:#D5EEE9;}
.pc-step.done .pc-step-dot{background:#D9F5EC;color:#167260;border-color:#BCE9DB;}
.pc-step.done .pc-step-label{color:#285E55;}
@media(max-width:560px){
 .pc-stepper{gap:7px;margin:10px 0 16px;}
 .pc-step{flex-direction:column;gap:6px;padding:10px 4px;border-radius:11px;}
 .pc-step-dot{width:27px;height:27px;flex-basis:27px;font-size:.75rem;}
 .pc-step-label{font-size:.77rem;}
}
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
    """Switch pages only before the next render."""
    st.session_state["_go_to"] = label
    st.session_state["main_page"] = "Build PC"
    st.rerun()


def start_another_pc() -> None:
    """Reset just the active build; leave history and the NLP mode alone."""
    keep = {"build_history", "analysis_history", "nlp_mode", "main_page"}
    exact = {
        "parsed", "source", "raw", "field_report", "analysis_seconds",
        "parsed_query", "build_result", "build_confirmed", "request_text",
        "suggested_addons", "selected_addons", "reviewed_constraints",
        "history_choice", "history_import", "history_clear_confirm",
    }
    for key in list(st.session_state.keys()):
        if (key in exact or key.startswith("addon_categories_")
                or key.startswith("review_form_")) and key not in keep:
            del st.session_state[key]
    st.session_state["main_page"] = "Build PC"
    st.session_state["_go_to"] = "1 · Describe"
    st.rerun()


def history_label(entry: dict) -> str:
    purpose = str(entry.get("use_case", "general")).replace("_", " ").title()
    date = str(entry.get("created_at", ""))[:16].replace("T", " ")
    return f"{purpose} PC · {money(entry.get('total_myr'))} · {date} UTC"


def render_stepper(current: str, steps: tuple[str, ...]) -> None:
    current_idx = steps.index(current) if current in steps else 0
    chunks = ['<div class="pc-stepper">']
    for idx, step in enumerate(steps):
        state = 'active' if idx == current_idx else ('done' if idx < current_idx else '')
        num, label = [x.strip() for x in step.split('·', 1)] if '·' in step else (str(idx+1), step)
        chunks.append(f'<div class="pc-step {state}"><div class="pc-step-dot">{esc(num)}</div><div class="pc-step-label">{esc(label)}</div></div>')
    chunks.append('</div>')
    st.markdown(''.join(chunks), unsafe_allow_html=True)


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

@st.cache_resource(show_spinner=False)
def get_full_catalogue():
    return FC.read_catalogue(A.ROOT / "csv")

catalogue = get_full_catalogue()


def addon_map():
    return st.session_state.setdefault("selected_addons", {})


def label_for(category):
    return FC.LABELS.get(category, E.CAT_LABEL.get(category, category.replace("-", " ").title()))


# Inspired by the uploaded CyberShield reference: small logo + top-level page nav.
PAGES = ("Build PC", "History", "Model Evaluation", "About")
st.session_state.setdefault("build_history", [])
page_to_open = st.session_state.pop("_main_go_to", None)
if page_to_open in PAGES:
    st.session_state["main_page"] = page_to_open
if st.session_state.get("main_page") not in PAGES:
    st.session_state["main_page"] = PAGES[0]

brand, nav_a, nav_b, nav_c, nav_d = st.columns([3.0, 1.1, 1.15, 1.55, .9], gap="small")
with brand:
    st.markdown(
        '<div class="pc-brand"><div class="pc-brand-icon">🖥️</div><div>'
        '<div class="pc-brand-name">PC Build Advisor</div>'
        '<div class="pc-brand-sub">Natural language PC recommendations · OPT-125M</div>'
        '</div></div>', unsafe_allow_html=True,
    )
for column, page_label in zip((nav_a, nav_b, nav_c, nav_d), PAGES):
    with column:
        active = st.session_state["main_page"] == page_label
        nav_text = page_label
        if page_label == "History" and st.session_state["build_history"]:
            nav_text = f"History ({len(st.session_state['build_history'])})"
        if st.button(("● " if active else "") + nav_text,
                     key="nav_" + page_label.replace(" ", "_"),
                     use_container_width=True, type="primary" if active else "secondary"):
            st.session_state["main_page"] = page_label
            st.rerun()
st.divider()
page = st.session_state["main_page"]

# Values are persisted even while the user switches between pages or steps.
mode = st.session_state.get("nlp_mode", A.available_modes()[0])
# Default recommendation mode: favour requirement fit and value, not spending
# as close as possible to the user's maximum budget.
budget_strategy = "best_match"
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
    if st.session_state.get("pc_view") not in STEPS:
        st.session_state["pc_view"] = STEPS[0]
    view = st.session_state["pc_view"]
    render_stepper(view, STEPS)
    if view == STEPS[0]:
        small_title("What kind of PC are you looking for?", "One sentence is enough. You can use short forms, typos, English, Malay or Manglish.")
        model_col, style_col = st.columns([1.55, 1], gap="medium")
        with model_col:
            mode = st.selectbox("Requirement extraction model", A.available_modes(),
                                key="nlp_mode",
                                help="Rule-based, few-shot OPT or trained LoRA OPT.")
        with style_col:
            st.markdown(
                '<div class="pc-soft" style="padding:12px 14px">'
                '<div class="pc-soft-k">Recommendation style</div>'
                '<div style="font-weight:750;color:#293B65;margin-top:4px">✓ Best Match</div>'
                '<div style="font-size:.74rem;color:#6B7890;margin-top:3px">'
                'Fits your needs without trying to spend the entire budget.</div></div>',
                unsafe_allow_html=True,
            )
        st.caption("Fine-tuned adapter: " + ("available" if A.adapter_ready("extract") else "not found") +
                   " · OPT modes may download the base model on first use.")
        examples = [
            ("🎮 Gaming", "i wan gaming pc bjt4.5k 2x8 ram 1tb nvme, no moniter"),
            ("💻 Programming", "Need PC for coding, RM3.5k, 32GB RAM, 512 SSD, no mouse"),
            ("🎬 Editing", "Nak PC untuk video editing, bajet 6k, Ryzen, 32GB RAM 2TB SSD"),
            ("🏢 Office", "Need office PC below RM2500 for documents, meetings and browsing"),
            ("🌐 General", "General home use PC around RM2200, 16GB RAM, include monitor"),
            ("📺 Streaming", "PC for streaming and content creation, budget 5k, Nvidia GPU, 32GB RAM"),
            ("🤖 AI / ML", "Need AI machine learning PC 8k, Nvidia GPU, 64GB RAM, 2TB SSD"),
        ]
        for row_start in range(0, len(examples), 4):
            row = examples[row_start:row_start+4]
            ex_cols = st.columns(len(row), gap="small")
            for idx, (label, example) in enumerate(row, start=row_start):
                if ex_cols[idx-row_start].button(label, key=f"example_{idx}", use_container_width=True):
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
                'Optional: <b>RAM, SSD, brand, monitor</b> and accessories.<br><br>'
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
                    "suggested_addons": FC.detect_addon_mentions(query),
                })
                st.session_state.pop("build_result", None)
                st.session_state.pop("build_confirmed", None)
                st.session_state.setdefault("analysis_history", []).append({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "selected_mode": mode, "actual_source": source, "query": query,
                    "elapsed_s": round(elapsed, 3),
                    "model_only_prediction": req.get("model_prediction"),
                    "field_comparison": req.get("field_comparison", {}),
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
            st.caption(f"**Analysis time:** {st.session_state['analysis_seconds']:.2f} seconds")
            small_title("Review your requirements", "Confirm your main PC requirements before generating a build.")
            original = st.session_state.get("parsed_query", "")
            with st.expander("Your full original description", expanded=False):
                st.write(original)
            detail_rows = RR.rows_for_review(req.get("component_preferences", {}), engine.d)
            addon_mentions = st.session_state.get("suggested_addons", [])
            core = [
                ("Purpose", str(req.get("use_case", "general")).replace("_", " ").title()),
                ("Budget", f"{req.get('currency','MYR')} {float(req.get('budget') or 0):,.0f}"),
                ("RAM", f"{req['ram_gb']} GB" if req.get("ram_gb") else "Auto"),
                ("SSD", f"{req['storage_gb']} GB" if req.get("storage_gb") else "Auto"),
                ("CPU", str(req.get("cpu_brand", "any")).title()),
                ("GPU", str(req.get("gpu_brand", "any")).title()),
                ("Case", "Compact" if req.get("compact") else "Standard / Auto"),
                ("Peripherals", ", ".join(map(str.title, req.get("extras", []))) or "None requested"),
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
            # Additional accessories are described separately: their catalogue
            # can be searched, but arbitrary spoken properties are NOT silently
            # treated as verified compatibility filters.
            context_rows = RR.addon_context(original, addon_mentions)
            if context_rows:
                st.markdown("**Additional accessories mentioned in your request**")
                st.dataframe(pd.DataFrame(context_rows), hide_index=True,
                             use_container_width=True,
                             height=min(185, 37 * (len(context_rows) + 1)))
            st.markdown("**Optional accessories from your full dataset**")
            auto_default = st.session_state.get("suggested_addons", [])
            suggested = st.multiselect(
                "Include other components (you can edit these suggestions)",
                list(FC.ADDON_CATEGORIES), default=auto_default,
                format_func=label_for, key=f"addon_categories_{rid}",
                help="These optional categories are selected from the original CSV catalogue. Physical/connector compatibility isn't guaranteed.",
            )
            manual = list(addon_map().values())
            candidates = {x["category"]: x for x in manual}
            for cat in suggested:
                if cat not in candidates:
                    item = FC.suggested_addon(catalogue, cat, st.session_state.get("parsed_query", ""))
                    if item:
                        candidates[cat] = item
            if suggested or manual:
                addon_rows = [{"Type": label_for(i['category']),
                               "Product": i['name'], "Price (RM)": round(i['price_myr'], 2)}
                              for i in candidates.values()]
                if addon_rows:
                    st.dataframe(pd.DataFrame(addon_rows), hide_index=True,
                        use_container_width=True, height=min(230, 36 * (len(addon_rows) + 1)))
                    st.caption("Suggested categories use the lowest-priced item meeting supported explicit attributes (e.g. wireless headset). Accessory prices are deducted before the PC build is selected.")
                excluded = [label_for(c) for c in suggested if c not in candidates]
                if excluded:
                    st.warning("No priced product matching the detected requirements is available for: " + ", ".join(excluded))
            # Only show requirements detected from the description.
            # Users can edit or disable them below; no manual schema picker.

            with st.form(f"review_form_{rid}"):
                st.markdown("**Main requirements**")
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

                extras = st.multiselect("Include PC peripherals",
                    ["monitor", "keyboard", "mouse"],
                    default=[x for x in req.get("extras", []) if x in {"monitor", "keyboard", "mouse"}],
                    help="Only selected peripherals are included in the core PC build.")

                # Detailed attributes remain in the NLP result and are automatically
                # applied when supported by the dataset; the large editor and
                # unenforced free-text wishes box are intentionally hidden.
                st.caption("Detected hardware specifications are applied automatically when supported. "
                           "To change a specific detail, edit your description and analyse it again.")
                build = st.form_submit_button("Generate PC build  →", type="primary", use_container_width=True)

            with st.expander("Advanced: extraction details and JSON"):
                st.caption(f"Method used: {st.session_state['source']}")
                st.caption(st.session_state.get("parsed_query", ""))
                if st.session_state.get("raw"):
                    st.code(st.session_state["raw"], language="text")
                    st.json(req.get("model_prediction"))
                comparison = req.get("field_comparison")
                if comparison:
                    st.caption("Hybrid extraction: parsed OPT, deterministic rules and final values before user review. Rule values may include defaults.")
                    st.dataframe(pd.DataFrame([
                        {"Field": field, "OPT prediction": str(values["model"]),
                         "Rule prediction": str(values["rule"]),
                         "Final value": str(values["final"])}
                        for field, values in comparison.items()
                    ]), hide_index=True, use_container_width=True)
                report = st.session_state.get("field_report")
                if isinstance(report, pd.DataFrame):
                    st.dataframe(report, hide_index=True, use_container_width=True)
                history = st.session_state.get("analysis_history", [])
                if history:
                    st.download_button("Download extraction (JSON)",
                        json.dumps(history[-1], ensure_ascii=False, indent=2, default=str),
                        file_name="pc_advisor_last_nlp_prediction.json", mime="application/json")
            if build:
                try:
                    confirmed_preferences = RR.merge_review(
                        req.get("component_preferences", {}), detail_rows,
                        engine.d,
                    )
                except ValueError as exc:
                    st.error(f"One detected hardware specification could not be applied. Edit your description and analyse it again: {exc}")
                else:
                    confirmed = dict(req)
                    confirmed.update({
                        "use_case": use, "budget": budget, "currency": currency,
                        "cpu_brand": cpu_brand, "gpu_brand": gpu_brand,
                        "ram_gb": ram or None, "storage_gb": storage or None,
                        "extras": extras, "compact": compact,
                        "budget_strategy": budget_strategy,
                        "component_preferences": confirmed_preferences,
                        "additional_notes_unverified": "",
                        "selected_addon_categories": list(suggested),
                    })
                    st.session_state["reviewed_constraints"] = confirmed_preferences
                    st.session_state.pop("build_result", None)
                    try:
                        with st.spinner("Selecting compatible parts and reserving optional accessory costs…"):
                            extras_selected = {v['category']: v for v in addon_map().values()}
                            for extra_cat in suggested:
                                if extra_cat not in extras_selected:
                                    candidate = FC.suggested_addon(catalogue, extra_cat, st.session_state.get("parsed_query", ""))
                                    if candidate:
                                        extras_selected[extra_cat] = candidate
                            result, violations = FC.recommend_with_addons(
                                engine, confirmed, list(extras_selected.values()))
                        st.session_state["build_result"] = result, violations
                        st.session_state["build_confirmed"] = confirmed
                        if result.get("ok"):
                            archive, _ = BH.archive_build(
                                st.session_state["build_history"], result, confirmed,
                                st.session_state.get("parsed_query", ""),
                                st.session_state.get("source", "Unknown"),
                                st.session_state.get("nlp_mode", ""),
                            )
                            st.session_state["build_history"] = archive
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
            action_col, history_col, gap_col = st.columns([1.3, 1.0, 2.4], gap="small")
            with action_col:
                if st.button("＋ Build another PC", type="primary", use_container_width=True,
                             key="new_build_from_result"):
                    start_another_pc()
            with history_col:
                if st.button("View history", use_container_width=True, key="history_from_result"):
                    st.session_state["main_page"] = "History"
                    st.rerun()
            with st.expander("Confirmed requirements used to generate this build"):
                confirmed = st.session_state.get("build_confirmed", {})
                core_only = {k: confirmed.get(k) for k in (
                    "use_case", "budget", "currency", "cpu_brand", "gpu_brand",
                    "ram_gb", "storage_gb", "extras", "compact", "budget_strategy",
                    "selected_addon_categories",
                )}
                st.json(core_only)
                reviewed = RR.rows_for_review(confirmed.get("component_preferences", {}), engine.d)
                if reviewed:
                    st.dataframe(pd.DataFrame(reviewed), hide_index=True, use_container_width=True)
                st.download_button(
                    "Download confirmed requirements (JSON)",
                    json.dumps(confirmed, ensure_ascii=False, indent=2, default=str),
                    file_name="pc_advisor_confirmed_requirements.json",
                    mime="application/json", key="download_confirmed_review",
                )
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
                        "Component": label_for(i.get("category", "")),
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
                        st.caption("✓ Core PC passed the prototype's simplified compatibility checks")
                    if result.get("add_on_total_myr"):
                        st.info(f"Optional accessories: RM {result['add_on_total_myr']:,.2f}. Their physical, electrical and software compatibility is not verified.")
                    categories = [i.get("category", "") for i in items]
                    if categories:
                        chosen = st.selectbox("Inspect one component", categories,
                            format_func=label_for)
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
                        st.markdown(f"**{label_for(i.get('category', ''))}: {i.get('name', '')}**")
                        st.caption(str(i.get("spec", "")))

elif page == "History":
    st.markdown(
        '<div class="pc-page-intro"><h1>My PC build history</h1>'
        '<p>Review and compare your previously generated PC builds. '
        'Download a backup to keep them after this browser session ends.</p></div>',
        unsafe_allow_html=True,
    )
    entries = st.session_state["build_history"]
    control_left, control_right = st.columns([1, 2.4], gap="small")
    with control_left:
        if st.button("＋ Build another PC", type="primary", use_container_width=True,
                     key="new_build_from_history"):
            start_another_pc()
    with control_right:
        st.caption(f"{len(entries)} saved build(s) in this session · most recent first")
    with st.expander("Restore a history backup (JSON)"):
        backup = st.file_uploader("Choose your saved history file", type=["json"],
                                  key="history_import")
        if backup is not None and st.button("Import saved builds", key="history_restore"):
            if len(backup.getvalue()) > 2_000_000:
                st.error("The backup file is too large. Please choose a file under 2 MB.")
            else:
                try:
                    st.session_state["build_history"] = BH.import_json(
                        backup.getvalue(), st.session_state["build_history"])
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    st.error("Could not import this history file: " + str(exc))
                else:
                    st.rerun()
    if not entries:
        st.info("No builds saved yet. Generate your first PC build or restore a history backup above.")
    else:
        overview = pd.DataFrame([{
            "Date (UTC)": e.get("created_at", "")[:16].replace("T", " "),
            "Purpose": str(e.get("use_case", "general")).replace("_", " ").title(),
            "Budget (RM)": float(e.get("budget_myr", 0)),
            "Total (RM)": float(e.get("total_myr", 0)),
            "Remaining (RM)": float(e.get("remaining_myr", 0)),
            "Parts": len(e.get("items", [])),
        } for e in entries])
        st.dataframe(overview, hide_index=True, use_container_width=True,
                     height=min(310, 36 * (len(overview) + 1) + 20))
        st.markdown("**Explore a previous build**")
        ids = [str(e["id"]) for e in entries]
        entry_by_id = {str(e["id"]): e for e in entries}
        selected = st.selectbox("Select saved PC", ids,
                                format_func=lambda key: history_label(entry_by_id[key]),
                                key="history_choice")
        saved = entry_by_id[selected]
        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Estimated total", money(saved.get("total_myr")))
        m2.metric("Budget", money(saved.get("budget_myr")))
        m3.metric("Remaining", money(saved.get("remaining_myr")))
        m4.metric("Parts", str(len(saved.get("items", []))))
        st.caption("Original request: " + str(saved.get("query", "")))
        st.caption("NLP extraction: " + str(saved.get("extraction_method", "")))
        saved_rows = [{
            "Component": label_for(item.get("category", "")),
            "Product": item.get("name", ""),
            "Specifications": item.get("spec", ""),
            "Price (RM)": float(item.get("price_myr", 0)),
        } for item in saved.get("items", [])]
        st.dataframe(pd.DataFrame(saved_rows), hide_index=True, use_container_width=True,
                     height=min(420, max(160, 36 * (len(saved_rows) + 1) + 20)))
        with st.expander("Confirmed requirements and saved notes"):
            st.json(saved.get("confirmed_requirements", {}))
            for note in saved.get("warnings", []):
                st.warning(str(note))
        col1, col2, col3 = st.columns([1, 1, 1], gap="small")
        with col1:
            st.download_button("↓ Parts CSV", BH.parts_csv(saved),
                file_name="pc_build_" + selected[:8] + ".csv", mime="text/csv",
                use_container_width=True, key="history_parts_" + selected)
        with col2:
            st.download_button("↓ All history (JSON)", BH.export_json(entries),
                file_name="pc_build_history.json", mime="application/json",
                use_container_width=True, key="history_export_json")
        with col3:
            st.download_button("↓ History summary (CSV)", BH.summary_csv(entries),
                file_name="pc_build_history_summary.csv", mime="text/csv",
                use_container_width=True, key="history_export_csv")
        with st.expander("Manage saved builds"):
            st.caption("Only this browser session stores builds automatically. "
                       "Download JSON above to keep your history permanently or restore it later.")
            if st.button("Remove selected build", key="history_delete_one"):
                st.session_state["build_history"] = [
                    e for e in entries if str(e.get("id")) != selected]
                st.rerun()
            if st.checkbox("I want to clear all saved builds", key="history_clear_confirm"):
                if st.button("Clear all history", key="history_clear_all"):
                    st.session_state["build_history"] = []
                    st.rerun()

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
                   if k not in ("model_only_prediction", "confirmed_extraction_before_review", "field_comparison")},
                "field_comparison": json.dumps(record.get("field_comparison", {}), ensure_ascii=False),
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
                    '<p>Check the detected purpose, budget and main hardware preferences before proceeding.</p></div>',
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
