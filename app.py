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
    initial_sidebar_state="expanded",
)

# CSS is intentionally limited to appearance and spacing: no clipping, frozen
# body, fake buttons, or disabling page scroll for smaller/mobile screens.
st.markdown("""
<style>
:root { --ink:#17233B;--mute:#64748B;--purple:#6254E8;--line:#E8EBF2;--teal:#0B937D; }
.stApp { background:#F8FAFD; color:var(--ink); }
/* Reserve space for Streamlit's top toolbar.  The previous .8rem padding
   placed the white title card underneath the fixed translucent toolbar. */
[data-testid="stHeader"] { background:#F8FAFD!important; border-bottom:1px solid #EEF0F5; }
[data-testid="stAppViewContainer"] { background:#F8FAFD; }
[data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid var(--line); }
.block-container { max-width:1250px; padding-top:4.75rem!important; padding-bottom:1.0rem!important; }
[data-testid="stMainBlockContainer"] { padding-top:4.75rem!important; }
/* Sidebar is independent of the main content's toolbar clearance. */
[data-testid="stSidebar"] .block-container { padding-top:1rem!important; }
/* Keep headings legible even on systems with inherited browser/theme styles. */
.pc-top,.pc-top * { opacity:1!important; }
.pc-brand-name { color:#18253F!important; }
.pc-brand-sub { color:#52617A!important; }
.pc-top-pill { color:#5142BA!important; }
/* Apply the indigo palette to both older and current Streamlit buttons. */
button[data-testid="baseButton-primary"],
[data-testid="baseButton-primary"],
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"] {
 background:#5146DB!important;color:#FFFFFF!important;border-color:#5146DB!important;
}
button[data-testid="baseButton-primary"]:hover,
[data-testid="baseButton-primary"]:hover {background:#4135BF!important;border-color:#4135BF!important;}
h1,h2,h3 {letter-spacing:-.035em;}
.pc-top { display:flex;align-items:center;justify-content:space-between;gap:20px; padding:10px 20px;
  border:1px solid #E7EBF3;border-radius:17px;background:#FFFFFF;
  box-shadow:0 6px 25px rgba(31,42,77,.04); margin-bottom:11px; }
.pc-brand {display:flex;align-items:center;gap:12px;}
.pc-brand-icon {width:39px;height:39px;display:grid;place-items:center;border-radius:13px;
  background:#EEEDFF;font-size:1.45rem;}
.pc-brand-name {font-size:1.20rem;font-weight:800;letter-spacing:-.043em;color:#18253F;line-height:1.16;}
.pc-brand-sub {color:#78849B;font-size:.78rem;margin-top:3px;}
.pc-top-pill {border:1px solid #E6E6FD;background:#F5F4FF;border-radius:30px;color:#6254CC;
  font-size:.74rem;font-weight:700;padding:8px 12px;white-space:nowrap;}
.pc-h {font-size:1.26rem;font-weight:780;letter-spacing:-.035em;color:#192640;margin:8px 0 6px;}
.pc-desc {font-size:.84rem;color:#77849A;margin:0 0 15px;line-height:1.55;}
.pc-panel {background:#FFFFFF;border:1px solid #E8ECF4;border-radius:16px;padding:18px 20px;}
.pc-tip {background:#F1F5FF;border:1px solid #E5EAFD;border-radius:14px;padding:16px 17px;
  color:#586782;font-size:.86rem;line-height:1.72;}
.pc-tip b {color:#293858;}
.pc-tag {display:inline-block;color:#5345C5;font-size:.77rem;font-weight:700;background:#F1EFFF;
  border-radius:9px;padding:6px 10px;margin:0 7px 7px 0;}
.pc-soft {border:1px solid #E8ECF4;background:#FFFFFF;border-radius:13px;padding:13px 15px;}
.pc-soft-k {font-size:.73rem;color:#78849C;font-weight:600;}
.pc-soft-v {font-size:1.11rem;font-weight:780;color:#1C2941;margin-top:5px;}
.pc-progress {height:8px;background:#E8ECF6;border-radius:99px;overflow:hidden;}
.pc-progress > div {height:100%;border-radius:99px;background:linear-gradient(90deg,#786AF1,#28B49D);}
.pc-scores {display:grid;gap:12px;margin:12px 0;}
.pc-score-head {display:flex;justify-content:space-between;gap:8px;font-size:.85rem;margin-bottom:5px;color:#54627C;}
.pc-score-head b {color:#263551;}
.pc-note {color:#78869E;font-size:.79rem;line-height:1.55;}
.stButton button,.stFormSubmitButton button,.stDownloadButton button {border-radius:10px!important;font-weight:650;}
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"]{
  background:#6254E8!important;color:white!important;border-color:#6254E8!important;
  box-shadow:0 5px 13px rgba(98,84,232,.13);}
.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover{
  background:#5143D9!important;}
[data-testid="stForm"] {border:1px solid #E8ECF4;border-radius:15px;background:#FFFFFF;padding:12px 15px;}
[data-testid="stMetric"] {background:#FFFFFF;border:1px solid #E8ECF4;border-radius:12px;padding:10px 14px;}
[data-testid="stMetricLabel"] {color:#708099;}
[data-testid="stMetricValue"] {font-size:1.46rem;color:#1C2941;}
[data-testid="stExpander"] {border-color:#E8ECF4;border-radius:12px;}
[data-testid="stRadio"] [role="radiogroup"] {flex-wrap:wrap;gap:6px;}
/* Avoid extra vertical padding of Streamlit's default widgets. */
div[data-testid="stVerticalBlock"] {gap:.68rem;}
@media(max-width:760px){
  .pc-top{padding:12px 14px}.pc-top-pill{display:none}.pc-brand-name{font-size:1.1rem}
  .pc-panel{padding:12px}.pc-h{font-size:1.12rem}
  .block-container,[data-testid="stMainBlockContainer"]{padding-top:4.5rem!important;}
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

# Compact sidebar: user settings belong here; results live in the main views.
with st.sidebar:
    st.markdown("### 🖥️ PC Build Advisor")
    st.caption("Personalize your PC-building experience")
    mode = st.selectbox(
        "Requirement extraction",
        A.available_modes(),
        key="nlp_mode",
        help="Only fine-tuned OPT uses trained LoRA weights. The base model may download on first use.",
    )
    strategy_label = st.selectbox(
        "Recommendation style", ["Best Match", "Closest under budget"], key="strategy_choice"
    )
    budget_strategy = "best_value" if strategy_label == "Best Match" else "closest_to_budget"
    if A.adapter_ready("extract"):
        st.caption("✓ Fine-tuned adapter is included")
    else:
        st.caption("LoRA adapter unavailable. Baseline and pretrained modes remain selectable.")
    with st.expander("Model accuracy (saved tests)"):
        if accuracy.empty:
            st.info("No comparable saved scores found.")
        else:
            for _, r in accuracy.iterrows():
                st.caption(f"{r['Model']} · **{float(r['Field accuracy (%)']):.2f}%**")
            st.caption("Historical field accuracy on the same manual test set, not live accuracy.")
    st.caption(f"Prices: fixed USD 1 = RM {E.USD_TO_MYR:.2f}. Check actual retailers before buying.")

st.markdown(
    '<div class="pc-top"><div class="pc-brand">'
    '<div class="pc-brand-icon">🖥️</div><div><div class="pc-brand-name">Build your perfect PC</div>'
    '<div class="pc-brand-sub">Describe it. Refine it. Build it.</div></div></div>'
    '<div class="pc-top-pill">English · Malay · Manglish · OPT-125M</div></div>',
    unsafe_allow_html=True,
)

STEPS = ("1 · Describe", "2 · Review", "3 · Your build", "4 · Models")
next_view = st.session_state.pop("_go_to", None)
if next_view in STEPS:
    st.session_state["pc_view"] = next_view
view = st.radio(
    "Section", STEPS, key="pc_view", horizontal=True, label_visibility="collapsed"
)

if view == STEPS[0]:
    small_title("What kind of PC are you looking for?", "One sentence is enough. You can use short forms, typos, English, Malay or Manglish.")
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

else:  # STEPS[3]: model comparison, accessible without scrolling past the build.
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

st.markdown(
    '<div class="pc-note" style="margin-top:12px">BMDS2123 NLP prototype · '
    'OPT extracts requirements, while catalogue rules choose and validate components. '
    'Prices are estimates; verify real hardware compatibility before purchase.</div>',
    unsafe_allow_html=True,
)
