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
    page_title="PC Build Advisor | Find your fit",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styled HTML blocks below contain only controlled copy or escaped catalogue data.
st.markdown("""
<style>
:root {
  --ink:#20304A; --muted:#66758E; --accent:#4F46E5; --accent-soft:#EEF0FF;
  --mint:#0F9F8D; --line:#E5EAF3; --paper:#FFFFFF; --page:#F5F7FB;
  --panel:#FFFFFF; --panel-soft:#FAFBFF; --panel-blue:#F4F7FF; --panel-mint:#F4FBFA;
  --panel-lilac:#F8F6FF; --shadow:0 10px 28px rgba(31,45,80,.05);
}
.stApp {
  background:linear-gradient(180deg,#F6F8FC 0%, #F8FAFD 100%);
  color:var(--ink);
}
[data-testid="stHeader"] { background:rgba(246,248,252,.94); }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#FCFDFF 0%, #F8FAFE 100%);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] .block-container { padding-top:1.7rem; }
.block-container { max-width:1220px; padding-top:1.65rem; padding-bottom:3rem; }
h1,h2,h3,h4 { letter-spacing:-.035em; }
[data-testid="stSidebar"] h3 { color:#1D2941; }

/* Main hero */
.pc-hero { position:relative; display:flex; gap:24px; justify-content:space-between; align-items:center;
  overflow:hidden; border:1px solid #E5E9F2; border-radius:24px; padding:38px 40px; margin:0 0 16px;
  background:linear-gradient(115deg,#FFFFFF 25%,#F9FAFF 72%,#F2FBFA);
  box-shadow:0 16px 42px rgba(31,45,80,.06); }
.pc-hero-copy { position:relative; z-index:1; flex:1; max-width:730px; }
.pc-eyebrow { display:inline-flex; align-items:center; gap:5px; font-size:.72rem; letter-spacing:.12em;
  font-weight:800; text-transform:uppercase; color:#5147CC; }
.pc-hero .pc-eyebrow { border-radius:30px; background:#EEEDFF; padding:8px 11px; letter-spacing:.09em; }
.pc-hero h1 { font-size:clamp(2.2rem,4.5vw,3.9rem); line-height:1.08; letter-spacing:-.065em;
  color:#192742; margin:17px 0 17px; font-weight:800; }
.pc-hero h1 span { color:#4F46E5; }
.pc-hero p { line-height:1.75; color:#66758E; font-size:1rem; max-width:560px; margin:0; }
.pc-tags { display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-top:23px; }
.pc-tag { display:inline-flex; align-items:center; background:#F2F4FA; border:1px solid #E7EAF3; color:#52617B;
  border-radius:9px; padding:6px 10px; font-size:.74rem; font-weight:650; }
.pc-visual { position:relative; min-width:225px; width:250px; height:246px; border:1px solid #E7E6FA;
  border-radius:19px; background:linear-gradient(160deg,#F2F2FF,#EBFAF7); display:flex; align-items:center;
  justify-content:center; flex-direction:column; box-shadow:0 14px 32px rgba(80,70,190,.08); }
.pc-visual-head { position:absolute; top:13px; left:16px; color:#918CC3; font-weight:750; font-size:.68rem; letter-spacing:.13em; }
.pc-tower { width:111px; height:159px; background:linear-gradient(145deg,#2A3558,#141F36); border-radius:15px;
  border:5px solid #3A4664; box-shadow:15px 13px 0 -6px rgba(79,70,229,.14),0 18px 27px rgba(24,37,74,.20);
  display:flex; align-items:center; flex-direction:column; justify-content:space-evenly; padding:9px 0; }
.pc-fan { width:44px; height:44px; border-radius:50%; border:6px solid #566687; box-shadow:inset 0 0 0 7px #2D405F,0 0 0 2px #61759C;
  background:radial-gradient(circle,#A3F3EA 0 5px,#526DD8 6px 12px,#223552 13px); }
.pc-tower-led { width:29px; height:4px; border-radius:20px; background:#81E7DB; box-shadow:0 0 10px rgba(53,218,200,.45); }
.pc-visual-note { position:absolute; bottom:13px; left:15px; right:15px; text-align:center; font-size:.72rem; font-weight:650; color:#4F5D81; }

/* Journey steps */
.pc-stat-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:11px; margin:14px 0 28px; }
.pc-stat { padding:15px 18px; border:1px solid #E7EBF3; border-radius:14px; background:#FFFFFF; display:flex; align-items:center; gap:12px; box-shadow:0 4px 14px rgba(43,65,105,.03); }
.pc-stat:nth-child(1){background:linear-gradient(180deg,#FFFFFF,#F8FAFF);}
.pc-stat:nth-child(2){background:linear-gradient(180deg,#FFFFFF,#F7FBFF);}
.pc-stat:nth-child(3){background:linear-gradient(180deg,#FFFFFF,#F7FCFB);}
.pc-stat .n { border-radius:11px; background:#F1F0FF; color:#5147CC; padding:9px 11px; font-size:.75rem; font-weight:800; }
.pc-stat .k { color:#77849B; font-size:.73rem; letter-spacing:.02em; }
.pc-stat .v { color:#25314A; font-size:.92rem; font-weight:750; margin:2px 0 0; }

.pc-section { display:flex; align-items:center; gap:11px; margin:32px 0 10px; }
.pc-num { width:34px; height:34px; flex-shrink:0; display:flex; align-items:center; justify-content:center;
  border-radius:11px; background:#EEEDFF; color:#5147CC; font-size:.8rem; font-weight:800; }
.pc-section h2 { font-size:1.39rem!important; margin:0!important; font-weight:760; color:#202C44; }
.pc-section-desc { color:#75839A; font-size:.88rem; margin:-3px 0 17px 45px; }

.pc-card { border-radius:16px; border:1px solid #E8EBF3; background:linear-gradient(180deg,#FFFFFF 0%, #F7FAFF 100%); padding:20px; margin-bottom:12px;
  box-shadow:0 8px 22px rgba(43,65,105,.04); }
.pc-card-kicker { font-size:.7rem; text-transform:uppercase; letter-spacing:.11em; color:#817ABD; font-weight:800; }
.pc-card-value { font-size:1.45rem; font-weight:800; letter-spacing:-.045em; color:#202C44; margin:10px 0 8px; }
.pc-card-note { font-size:.86rem; line-height:1.75; color:#6C7991; }
.pc-chip { display:inline-flex; border:1px solid #E8EAF2; background:#FFFFFF; color:#54617A;
  border-radius:9px; padding:7px 11px; margin:0 7px 8px 0; font-size:.83rem; font-weight:650; }
.pc-chip.strong { border-color:#CFCBFF; color:#453AB7; background:#F3F2FF; }
.pc-annotation { margin:8px 0; color:#718097; font-size:.83rem; line-height:1.55; }
.pc-score { margin:11px 0 17px; }
.pc-score-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; }
.pc-score-head span { font-size:.8rem; color:#65728B; }
.pc-score-head b { font-size:.82rem; color:#25334B; }
.pc-score-track { background:#E8ECF5; height:7px; border-radius:99px; overflow:hidden; }
.pc-score-fill { height:100%; border-radius:99px; background:linear-gradient(90deg,#7067EC,#4F46E5); }
.pc-part { background:linear-gradient(180deg,#FFFFFF 0%, #FBFCFF 100%); border:1px solid #E7EBF3; border-radius:15px; padding:17px 18px 16px;
 margin-bottom:11px; min-height:158px; box-shadow:0 6px 20px rgba(33,51,92,.03); }
.pc-part-label { font-size:.72rem; font-weight:800; letter-spacing:.09em; color:#5147CC; text-transform:uppercase; }
.pc-part-name { color:#23304A; font-size:1rem; font-weight:740; line-height:1.43; margin:12px 0 10px; min-height:43px; }
.pc-part-footer { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.pc-part-price { font-weight:810; color:#1B8F81; font-size:1.06rem; }
.pc-part-desc { font-size:.8rem; color:#78859B; margin-top:9px; line-height:1.5; }
.pc-budget-track { height:11px; border-radius:999px; background:#EAEDF5; overflow:hidden; margin:12px 0 8px; }
.pc-budget-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#5850E3,#20AF9A); }
.pc-footer { padding:22px 0 5px; margin-top:32px; border-top:1px solid var(--line); color:#8390A5; font-size:.8rem; }

/* New soft background panels for separation */
.pc-panel { border:1px solid var(--line); border-radius:18px; padding:16px 18px; margin:10px 0 16px; box-shadow:var(--shadow); }
.pc-panel-blue { background:linear-gradient(180deg,#FFFFFF 0%, #F5F8FF 100%); }
.pc-panel-mint { background:linear-gradient(180deg,#FFFFFF 0%, #F4FBFA 100%); }
.pc-panel-lilac { background:linear-gradient(180deg,#FFFFFF 0%, #F7F5FF 100%); }
.pc-panel-neutral { background:linear-gradient(180deg,#FFFFFF 0%, #FAFBFD 100%); }

/* Streamlit native widgets */
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] { background:#4F46E5!important;
 color:#FFF!important; border:1px solid #4F46E5!important; border-radius:10px!important; font-weight:730!important;
 box-shadow:0 5px 15px rgba(79,70,229,.15); }
.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover { background:#4338CA!important; }
.stButton button,.stDownloadButton button { border-radius:10px!important; }
[data-testid="stMetric"] { background:linear-gradient(180deg,#FFFFFF,#F8FAFE); padding:16px; border:1px solid #E7EBF3; border-radius:13px; }
[data-testid="stMetricLabel"] { color:#7A879E; }
[data-testid="stMetricValue"] { font-size:clamp(1.1rem,2.2vw,1.8rem); color:#25324B; }
[data-testid="stExpander"] { border:1px solid #E5E9F2; border-radius:12px; background:#FBFCFF; }
[data-testid="stForm"] { border:1px solid #E7EBF3; border-radius:14px; background:linear-gradient(180deg,#FFFFFF,#FBFCFF); }
[data-baseweb="textarea"] textarea, [data-baseweb="input"] input, .stNumberInput input {
  background:#FFFFFF!important; border-color:#D8DFEB!important;
}
[data-baseweb="select"] > div { background:#FFFFFF; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] {
  border-radius:10px 10px 0 0; background:#F3F5FA; padding:10px 14px; border:1px solid #E6EAF2; border-bottom:none;
}
.stTabs [aria-selected="true"] { background:#FFFFFF!important; color:#3F36C8!important; }
.stTabs [data-baseweb="tab-panel"] {
  background:linear-gradient(180deg,#FFFFFF 0%, #FAFBFF 100%); border:1px solid #E6EAF2; border-radius:0 14px 14px 14px; padding:12px 14px;
}

/* So containers with border=True look softer */
[data-testid="stVerticalBlockBorderWrapper"] {
  background:linear-gradient(180deg,#FFFFFF 0%, #FBFCFF 100%);
  border:1px solid #E7EBF3!important; border-radius:16px!important; box-shadow:0 6px 20px rgba(33,51,92,.03);
}

/* Alerts */
.stAlert { border-radius:12px; }

@media(max-width:850px){
 .pc-hero{padding:27px 23px;} .pc-visual{display:none;} .pc-stat-grid{grid-template-columns:1fr;}
 .pc-hero h1{font-size:2.45rem} .pc-section-desc{margin-left:0;}
}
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
    st.markdown('<div class="pc-eyebrow">✦ PC BUILD ADVISOR</div>', unsafe_allow_html=True)
    st.markdown("### Your preferences")
    st.caption("Pick a model and how you want to match parts.")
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
    st.markdown("#### Model accuracy")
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


# A quiet, welcoming top section. The PC illustration is pure CSS.
st.markdown(
    '<section class="pc-hero"><div class="pc-hero-copy">'
    '<div class="pc-eyebrow">✦ YOUR PERSONAL PC ADVISOR</div>'
    '<h1>Find the PC that <span>fits you.</span></h1>'
    '<p>Just describe what you need. We’ll understand your budget and preferences, '
    'then suggest compatible parts — without all the guesswork.</p>'
    '<div class="pc-tags"><span class="pc-tag">English · Malay · Manglish</span>'
    '<span class="pc-tag">3 NLP methods</span>'
    '<span class="pc-tag">Budget-aware recommendations</span></div></div>'
    '<div class="pc-visual" aria-hidden="true">'
    '<div class="pc-visual-head">BUILD PREVIEW</div>'
    '<div class="pc-tower"><div class="pc-fan"></div><div class="pc-fan"></div>'
    '<div class="pc-tower-led"></div></div>'
    '<div class="pc-visual-note">A setup built around you</div></div></section>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="pc-stat-grid">'
    '<div class="pc-stat"><div class="n">01</div><div><div class="k">First</div><div class="v">Describe your PC</div></div></div>'
    '<div class="pc-stat"><div class="n">02</div><div><div class="k">Next</div><div class="v">Review requirements</div></div></div>'
    '<div class="pc-stat"><div class="n">03</div><div><div class="k">Finally</div><div class="v">Explore your build</div></div></div>'
    '</div>', unsafe_allow_html=True,
)

section("01", "Describe your PC", "Tell us your budget, purpose and preferences — even short forms are fine.")
st.markdown('<div class="pc-panel pc-panel-blue">', unsafe_allow_html=True)
examples = [
    ("Gaming & esports", "i wan gamming pc bjt4.5k 2x8 ram, 1tb nvme, no moniter"),
    ("Work & study", "Need PC for coding and study, RM3.5k, 32GB ram 512 SSD, no mouse"),
    ("Creative work", "Nak PC utk editing video, bajet 6k, Ryzen CPU, 32GB RAM and 2tb SSD"),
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
        '<div class="pc-card"><div class="pc-card-kicker">A LITTLE HELP</div>'
        '<div class="pc-card-value">Not sure what to type?</div>'
        '<div class="pc-card-note">Try: <b>gaming PC below RM4k</b><br>'
        'Add: <b>16GB RAM + 1TB SSD</b><br>'
        'Or: <b>taknak monitor, bajet 3k</b></div></div>', unsafe_allow_html=True,
    )
    st.caption("Short forms and common typos are welcome. You can edit detected values before building.")

st.markdown('</div>', unsafe_allow_html=True)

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
    section("02", "Review your requirements", "Check what the model understood, then adjust anything you like.")
    st.markdown('<div class="pc-panel pc-panel-lilac">', unsafe_allow_html=True)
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
        st.markdown("#### Fine-tune your preferences")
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
    st.markdown('</div>', unsafe_allow_html=True)

if "build_result" in st.session_state:
    result, violations = st.session_state["build_result"]
    section("03", "Your PC build", "A parts list that matches your confirmed preferences and budget.")
    st.markdown('<div class="pc-panel pc-panel-mint">', unsafe_allow_html=True)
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

section("04", "Model comparison", "Saved evaluation results for the three requirement-extraction methods.")
st.markdown('<div class="pc-panel pc-panel-neutral">', unsafe_allow_html=True)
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
st.markdown('</div>', unsafe_allow_html=True)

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
    '<div class="pc-footer">PC Build Advisor · BMDS2123 NLP prototype · '
    'Models extract requirements; the recommendation engine checks simplified compatibility. '
    'Verify actual component fit, BIOS support and prices before purchasing.</div>',
    unsafe_allow_html=True,
)
