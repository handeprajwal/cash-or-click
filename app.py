"""
Cash or Click? Payment Readiness Decision Platform (BUS922 Capstone, Prajwal Hande)

Reads the saved outputs of the two Colab notebooks, never the raw Findex microdata:
  BUS922_outputs/        tables, models/ (model_A/B/C.joblib, meta.json, market_offsets.json, segments.json), model_card.md
  india_mena_outputs/    India and MENA tables

Run from the folder that holds both output folders:
  pip install -r requirements.txt
  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Cash or Click? | Payment Readiness Platform", page_icon="💳", layout="wide",
                   initial_sidebar_state="expanded")

try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _v = (1, 46)
WIDE = {"width": "stretch"} if _v >= (1, 46) else {"use_container_width": True}

# ------------------------------------------------------------------------------------------- look and feel
INK, BLUE, ORANGE, SAND, PAPER, MUTED = "#14252B", "#1E6A86", "#D9772B", "#CFC6B4", "#FBF8F2", "#5E6A6E"
TEAL_LIGHT, AMBER_LIGHT = "#8CC6DA", "#F0A26B"
COL_INDIA, COL_MENA = "#2a78d6", "#eb6834"
LEVER_COL = {"Prepaid": BLUE, "Break the habit": INK, "Wallets": ORANGE}
LEVER_TEXT = {
    "Prepaid": "Promote prepaid and pay-later: most shoppers already pay online.",
    "Break the habit": "Accounts are common but cash is a habit: prepaid incentives, pay-later and card acceptance.",
    "Wallets": "Keep cash on delivery and partner with wallets and cash top-up to reach adults without an account.",
}
GROUPS = ["Shops online, pays online", "Shops online, pays cash", "Has account, does not shop online", "No account"]
GROUP_COL = [BLUE, ORANGE, SAND, INK]
TYPE_NAMES = {1: "Working and online", 2: "Young and online", 3: "Rural workers, basic phone", 4: "Offline and not working"}
PRETTY = {"internet": "Uses the internet", "age": "Age", "female01": "Woman", "employed": "In the workforce", "urban": "Urban",
          "has_phone": "Owns a phone", "mena": "Lives in MENA", "educ_cat_tertiary": "Tertiary education",
          "educ_cat_primary": "Primary education", "educ_cat_secondary": "Secondary education",
          "inc_cat_q5_richest": "Richest fifth", "inc_cat_q1_poorest": "Poorest fifth", "inc_cat_q2": "Second fifth",
          "inc_cat_q3": "Middle fifth", "inc_cat_q4": "Fourth fifth"}

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}}
  h1, h2, h3 {{color: {INK}; letter-spacing: -0.01em;}}
  .hero {{background: linear-gradient(120deg, {INK} 0%, #1E3D47 60%, {BLUE} 100%); color: #F5F0E6; border-radius: 18px;
          padding: 26px 32px; margin-bottom: 18px;}}
  .hero h1 {{color: #F5F0E6; font-size: 2.0rem; margin: 0 0 6px 0; line-height: 1.2;}}
  .hero p {{color: #C9D4D6; font-size: 1.02rem; margin: 0;}}
  .chip {{display: inline-block; background: rgba(255,255,255,0.12); color: #F5F0E6; border-radius: 999px; padding: 3px 12px;
          margin: 12px 8px 0 0; font-size: 0.82rem;}}
  .kpi {{background: #FFFFFF; border: 1px solid #E6DFD1; border-radius: 14px; padding: 14px 16px; height: 100%;
         box-shadow: 0 1px 2px rgba(20,37,43,0.04); margin-bottom: 8px;}}
  .kpi .lab {{color: {MUTED}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em;}}
  .kpi .val {{color: {INK}; font-size: 1.7rem; font-weight: 700; line-height: 1.25;}}
  .kpi .sub {{color: {MUTED}; font-size: 0.82rem;}}
  .kpi .up {{color: #1E7A4C; font-weight: 600;}} .kpi .down {{color: #B23B1E; font-weight: 600;}}
  .insight {{background: #FFFFFF; border-left: 5px solid {BLUE}; border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;}}
  .insight.o {{border-left-color: {ORANGE};}} .insight.k {{border-left-color: {INK};}}
  .insight b {{color: {INK};}}
  .lever {{border-radius: 12px; padding: 14px 18px; color: #FFFFFF; font-size: 1.0rem; margin: 6px 0 14px 0;}}
  .section-note {{color: {MUTED}; font-size: 0.88rem; margin-top: -6px; margin-bottom: 6px;}}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", delta=None, good_up=True):
    d = ""
    if delta is not None and np.isfinite(delta):
        up = delta >= 0
        cls = "up" if (up == good_up) else "down"
        d = f' <span class="{cls}">{"▲" if up else "▼"} {abs(delta):.0f} pts</span>'
    col.markdown(f'<div class="kpi"><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}{d}</div></div>',
                 unsafe_allow_html=True)


def insight(text, kind=""):
    st.markdown(f'<div class="insight {kind}">{text}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="section-note">{text}</div>', unsafe_allow_html=True)


def style_fig(fig, h=420, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      font=dict(family="Inter, Arial, sans-serif", color=INK, size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                      hoverlabel=dict(bgcolor="#FFFFFF"))
    fig.update_xaxes(gridcolor="#EEE8DC", zeroline=False)
    fig.update_yaxes(gridcolor="#EEE8DC", zeroline=False)
    return fig


def pct(x, d=0):
    return "–" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"


def mil(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x / 1e6:,.{d}f} m"


# ------------------------------------------------------------------------------------------- data
def find_folder(*names):
    here = Path(__file__).resolve().parent
    for base in (here, here.parent, Path.cwd()):
        for n in names:
            if (base / n).is_dir():
                return base / n
    return None


OUT = find_folder("BUS922_outputs", "outputs")
IMO = find_folder("india_mena_outputs", "outputs_india_mena")
O, I = (str(OUT) if OUT else None), (str(IMO) if IMO else None)
M = str(OUT / "models") if OUT else None


@st.cache_data
def csv(folder, name, **kw):
    if folder is None:
        return None
    p = Path(folder) / name
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data
def js(folder, name):
    if folder is None:
        return None
    p = Path(folder) / name
    return json.loads(p.read_text()) if p.exists() else None


def short(s):
    return {"Iran, Islamic Rep.": "Iran", "Egypt, Arab Rep.": "Egypt", "West Bank and Gaza": "West Bank & Gaza"}.get(s, s)


def lever_for(unbanked, cash):
    """Same rule as the India and MENA notebook (Step B7)."""
    if pd.notna(unbanked) and unbanked >= 0.30:
        return "Wallets"
    if pd.notna(cash) and cash >= 0.30:
        return "Break the habit"
    return "Prepaid"


@st.cache_data
def load_indicators(folder):
    d = csv(folder, "step8_economy_indicators.csv")
    if d is None:
        return None
    d = d.copy()
    d["name"] = d["economy"].map(short)
    d["rank"] = d["readiness_index"].rank(ascending=False, method="min")
    d["lever"] = [lever_for(u, c) for u, c in zip(d["connected_unbanked_share"], d["cash_only_rate"])]
    d["focus"] = ((d["mena"] == 1) & d["cash_only_rate"].notna()) | (d["economycode"] == "IND")
    d["market_group"] = np.where(d["economycode"] == "IND", "India", np.where(d["mena"] == 1, "MENA", "Other"))
    return d


ind = load_indicators(O)
fm = ind[ind["focus"]].sort_values("readiness_index", ascending=False) if ind is not None else None
N_RANKED = int(ind["readiness_index"].notna().sum()) if ind is not None else 0
b1 = csv(I, "B1_readiness_and_size.csv")


def pooled(name):
    """Pooled benchmark rows from the India and MENA notebook (same scale as the index)."""
    if b1 is None:
        return None
    r = b1[b1["economy"] == name]
    if not len(r):
        return None
    r = r.iloc[0]
    return {"name": "MENA average (12, pooled)", "readiness_index": r["readiness_index"], "account_rate": r["account_rate"],
            "internet_rate": r["internet_rate"], "cash_only_rate": r["cash_only_rate"],
            "connected_unbanked_share": r["connected_no_account_share"], "online_shoppers_share_adults": r["online_shoppers_share"]}


MENA_AVG = pooled("MENA (12 economies)")


# ------------------------------------------------------------------------------------------- models
@st.cache_resource
def load_models(folder):
    if folder is None:
        return None, "models folder not found"
    try:
        import joblib
        return {k: joblib.load(Path(folder) / f"model_{k}.joblib") for k in "ABC"}, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


MARKETS = {"India": ("South Asia", 0, "India"),
           "MENA outside the Gulf": ("Middle East & North Africa (excluding high income)", 1, "MENA (not Gulf)"),
           "MENA Gulf (Saudi Arabia, Oman)": ("High income", 1, "MENA Gulf")}


def predict(models, meta, offsets, rows, market):
    reg, mena, key = MARKETS[market]
    X = pd.DataFrame([{**r, "regionwb": reg, "mena": mena} for r in rows])[meta["features"]]
    out = {}
    for k in "ABC":
        p = models[k].predict_proba(X)[:, 1]
        pw = meta["models"][k]["pos_weight"]
        pc = p / (p + (1 - p) * pw)                                       # undo class weights (Elkan 2001), as in the notebook
        off = (offsets or {}).get(k, {}).get(key, 0.0)                    # market level correction (notebook Step 8C)
        out[k] = 1 / (1 + np.exp(-(_logit(pc) + off)))
    return pd.DataFrame(out)


def assign_type(seg, cats):
    """Place a profile on the MCA dimensions (Step 8B) and return the nearest shopper type."""
    q = len(seg["profile"])
    z = np.array([1.0 if c == f"{c.split(' = ')[0]} = {cats[c.split(' = ')[0]]}" else 0.0 for c in seg["categories"]])
    cm = np.array(seg["col_mass"])
    f = ((z / q - cm) / np.sqrt(cm)) @ np.array(seg["axes"])
    d = np.sqrt(((np.array(seg["centers"]) - f) ** 2).sum(axis=1))
    t = int(np.argmin(d))
    return t + 1, bool(d[t] <= seg["radius90"][t])


# ------------------------------------------------------------------------------------------- sidebar
PAGES = ["🏠 Executive overview", "🔎 Market deep dive", "⚖️ Compare markets", "🌏 India and MENA",
         "👥 Customer segments", "🧪 Segment simulator", "💰 Business case planner", "🧠 Model insights and governance"]
with st.sidebar:
    st.markdown(f"<div style='font-size:1.35rem;font-weight:800;color:{INK}'>💳 Cash or Click?</div>"
                f"<div style='color:{MUTED};font-size:0.85rem;margin-bottom:10px'>Payment readiness decision platform</div>",
                unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("**Data:** World Bank Global Findex 2025 microdata (Gallup fieldwork 2024), 144,090 adults in 140 economies, survey-weighted.")
    st.caption(("✅" if OUT else "❌") + " BUS922_outputs  \n" + ("✅" if IMO else "❌") + " india_mena_outputs")
    st.caption("Results describe groups of adults, not individuals. Cash on delivery stays available in every scenario.")
    st.caption("BUS922 Capstone · Prajwal Hande")

if ind is None:
    st.error("**BUS922_outputs/step8_economy_indicators.csv not found.** Put app.py in the folder that holds BUS922_outputs and "
             "india_mena_outputs, then restart.")
    st.stop()


# =========================================================================================== 1. OVERVIEW
def page_overview():
    mena = fm[fm["market_group"] == "MENA"]
    india = fm[fm["market_group"] == "India"].iloc[0]
    st.markdown("""<div class="hero"><h1>Where should an e-commerce firm push digital payment, and where must cash stay?</h1>
      <p>Machine learning on the World Bank’s Global Findex 2025 survey, turned into market levers and a business case.</p>
      <span class="chip">12 MENA markets with payment data</span><span class="chip">India analysed separately</span>
      <span class="chip">3 predictive models</span><span class="chip">Tested on unseen economies</span></div>""", unsafe_allow_html=True)

    st.markdown("#### MENA at a glance")
    c = st.columns(5)
    kpi(c[0], "Adults", mil(mena["pop_adult"].sum(), 0), "12 markets with payment answers")
    kpi(c[1], "Online shoppers", mil(mena["online_shoppers_n_lower_bound"].sum()), "lower bound: account holders only")
    kpi(c[2], "Pay only cash", mil(mena["cash_only_shoppers_n"].sum()), f"{pct(MENA_AVG['cash_only_rate']) if MENA_AVG else ''} of shoppers")
    kpi(c[3], "Connected, no account", mil(mena["connected_unbanked_n"].sum()), "phone or internet, no account")
    kpi(c[4], "Readiness, pooled", f"{MENA_AVG['readiness_index']:.0f}/100" if MENA_AVG else "–", f"India {india['readiness_index']:.0f}/100")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### Opportunity matrix")
        note("Readiness against the share of adults who are connected but unbanked. Bubble size grows with adult population. "
             "The dashed line is the 30% wallet threshold.")
        d = fm.copy()
        d["Adults (m)"] = d["pop_adult"] / 1e6
        d["bubble"] = np.sqrt(d["Adults (m)"]) + 2
        fig = px.scatter(d, x="readiness_index", y="connected_unbanked_share", size="bubble", color="lever", text="name",
                         color_discrete_map=LEVER_COL, size_max=42,
                         hover_data={"readiness_index": ":.0f", "connected_unbanked_share": ":.0%", "cash_only_rate": ":.0%",
                                     "Adults (m)": ":.1f", "lever": True, "name": False, "bubble": False},
                         labels={"readiness_index": "Payment Readiness Index (0–100)", "connected_unbanked_share": "Connected but unbanked (share of adults)",
                                 "lever": "Lever", "cash_only_rate": "Cash-only shoppers"})
        fig.update_traces(textposition="top center", marker=dict(line=dict(width=1, color="#FFFFFF"), opacity=0.85))
        fig.add_hline(y=0.30, line_dash="dash", line_color=MUTED)
        fig.update_yaxes(tickformat=".0%", range=[-0.03, 0.85])
        fig.update_traces(textfont=dict(size=11))
        fig.add_annotation(x=95, y=0.03, text="Digital-ready", showarrow=False, font=dict(color=BLUE, size=12), xanchor="right")
        fig.add_annotation(x=95, y=0.78, text="Access gap: keep cash, add wallets", showarrow=False, font=dict(color=ORANGE, size=12), xanchor="right")
        st.plotly_chart(style_fig(fig, 480), **WIDE)
    with right:
        st.markdown("#### Lever by market")
        note("Rule: connected-unbanked ≥ 30% of adults → wallets; else cash-only ≥ 30% of shoppers → break the habit; else prepaid.")
        for lev in ["Prepaid", "Break the habit", "Wallets"]:
            mk = fm[fm["lever"] == lev]
            if len(mk):
                st.markdown(f'<div class="lever" style="background:{LEVER_COL[lev]};padding:10px 14px;margin:4px 0 8px 0">'
                            f'<b>{lev}</b> · {len(mk)} market{"s" if len(mk) > 1 else ""}<br>'
                            f'<span style="font-size:0.88rem;opacity:0.92">{", ".join(mk["name"])}</span></div>', unsafe_allow_html=True)
        top = fm.iloc[0]
        big_unb = mena.sort_values("connected_unbanked_n", ascending=False).iloc[0]
        cashy = mena.sort_values("cash_only_rate", ascending=False).iloc[0]
        insight(f"<b>Most ready:</b> {top['name']} scores {top['readiness_index']:.0f}/100, rank {int(top['rank'])} of {N_RANKED} economies.")
        insight(f"<b>Largest access gap:</b> {big_unb['name']} has {mil(big_unb['connected_unbanked_n'])} connected adults without an account.", "o")
        insight(f"<b>India:</b> {pct(india['account_rate'])} have an account, yet {pct(india['cash_only_rate'])} of online shoppers pay only cash: "
                f"the barrier is habit, not access.", "k")
        insight(f"<b>Most cash-heavy:</b> {cashy['name']}, where {pct(cashy['cash_only_rate'])} of online shoppers pay only cash.", "o")

    st.markdown("#### Readiness ranking")
    rk = fm.sort_values("readiness_index")
    fig = go.Figure(go.Bar(x=rk["readiness_index"], y=rk["name"], orientation="h", marker_color=[LEVER_COL[l] for l in rk["lever"]],
                           text=[f"{v:.0f}" for v in rk["readiness_index"]], textposition="outside",
                           hovertemplate="%{y}: %{x:.0f}<extra></extra>"))
    if MENA_AVG:
        fig.add_vline(x=MENA_AVG["readiness_index"], line_dash="dot", line_color=MUTED,
                      annotation_text=f"MENA pooled {MENA_AVG['readiness_index']:.0f}", annotation_position="top")
    fig.update_xaxes(range=[0, 100], title="Payment Readiness Index (0–100); colour = lever")
    st.plotly_chart(style_fig(fig, 430, legend=False), **WIDE)


# =========================================================================================== 2. DEEP DIVE
def market_brief(r, bench, bname, value_row):
    lines = [f"# Market brief: {r['name']}", "", f"Source: Global Findex 2025 microdata (survey-weighted). Benchmark: {bname}.", "",
             "| Indicator | Market | Benchmark |", "|---|---|---|"]
    for lab, k in [("Readiness index (0-100)", "readiness_index"), ("Has an account", "account_rate"), ("Uses the internet", "internet_rate"),
                   ("Online shoppers paying only cash", "cash_only_rate"), ("Connected, no account (share of adults)", "connected_unbanked_share")]:
        fmt = (lambda x: f"{x:.0f}") if k == "readiness_index" else pct
        lines.append(f"| {lab} | {fmt(r[k])} | {fmt(bench.get(k)) if bench else '-'} |")
    lines += ["", f"**Suggested lever:** {r['lever']}. {LEVER_TEXT[r['lever']]}", "",
              f"Online shoppers (lower bound): {mil(r['online_shoppers_n_lower_bound'])}; pay only cash: {mil(r['cash_only_shoppers_n'])}; "
              f"connected without an account: {mil(r['connected_unbanked_n'])}."]
    if value_row is not None:
        lines.append(f"Prepaid incentive value (15% switch, AED 3 incentive, AED 6 handling, 10% refusals x AED 20): "
                     f"AED {value_row['net_value_AED_per_month']:,.0f} a month per 100,000 orders.")
    lines += ["", "Results describe groups of adults, not individuals. Shopper numbers are lower bounds."]
    return "\n".join(lines)


def page_deep_dive():
    st.title("Market deep dive")
    names = fm["name"].tolist()
    a, b = st.columns(2)
    pick = a.selectbox("Market", names, index=names.index("Jordan") if "Jordan" in names else 0)
    bench_opts = (["MENA average (12, pooled)"] if MENA_AVG else []) + [n for n in names if n != pick]
    bname = b.selectbox("Compare with", bench_opts, index=0)
    r = fm[fm["name"] == pick].iloc[0]
    bench = MENA_AVG if bname.startswith("MENA average") else fm[fm["name"] == bname].iloc[0].to_dict()

    st.markdown(f'<div class="lever" style="background:{LEVER_COL[r["lever"]]}"><b>Suggested lever: {r["lever"]}.</b> '
                f'{LEVER_TEXT[r["lever"]]}</div>', unsafe_allow_html=True)
    c = st.columns(5)
    dd = lambda k: 100 * (r[k] - bench[k]) if bench is not None and pd.notna(bench.get(k)) else None
    kpi(c[0], "Readiness index", f"{r['readiness_index']:.0f}/100", f"rank {int(r['rank'])} of {N_RANKED}")
    kpi(c[1], "Has an account", pct(r["account_rate"]), "vs benchmark", dd("account_rate"))
    kpi(c[2], "Uses the internet", pct(r["internet_rate"]), "vs benchmark", dd("internet_rate"))
    kpi(c[3], "Shoppers paying only cash", pct(r["cash_only_rate"]), "vs benchmark", dd("cash_only_rate"), good_up=False)
    kpi(c[4], "Connected, no account", pct(r["connected_unbanked_share"]), "vs benchmark", dd("connected_unbanked_share"), good_up=False)
    if r["fin27_answers_n"] < 100:
        st.warning(f"Only {int(r['fin27_answers_n'])} payment answers in {pick}: treat the cash-only share as indicative.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Payment funnel (share of all adults)")
        shoppers = r["online_shoppers_share_adults"]
        stages = ["All adults", "Use the internet", "Have an account", "Shop online*", "Pay online or both*"]
        vals = [1, r["internet_rate"], r["account_rate"], shoppers, shoppers * (1 - r["cash_only_rate"])]
        fig = go.Figure(go.Funnel(y=stages, x=vals, texttemplate="%{x:.0%}", marker=dict(color=[INK, "#1E3D47", BLUE, TEAL_LIGHT, "#BFE0EA"]),
                                  hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        st.plotly_chart(style_fig(fig, 360, legend=False), **WIDE)
        st.caption("*Online shopping was asked only of account holders, so the last two stages are lower bounds.")
    with right:
        st.markdown(f"#### Profile vs {bname}")
        dims = ["Account", "Internet", "Non-cash payers", "Banked (connected)", "Readiness"]

        def vec(x):
            return [x["account_rate"], x["internet_rate"], 1 - x["cash_only_rate"], 1 - x["connected_unbanked_share"], x["readiness_index"] / 100]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=vec(bench) + [vec(bench)[0]], theta=dims + [dims[0]], name=bname, line_color=MUTED, fill="toself", opacity=0.35))
        fig.add_trace(go.Scatterpolar(r=vec(r) + [vec(r)[0]], theta=dims + [dims[0]], name=pick, line_color=LEVER_COL[r["lever"]], fill="toself", opacity=0.55))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#E6DFD1", tickfont=dict(size=10)),
                                     angularaxis=dict(tickfont=dict(size=12)), bgcolor="#FFFFFF", domain=dict(x=[0.18, 0.82])))
        st.plotly_chart(style_fig(fig, 380), **WIDE)

    c = st.columns(3)
    kpi(c[0], "Online shoppers", mil(r["online_shoppers_n_lower_bound"]), "lower bound")
    kpi(c[1], "Pay only cash", mil(r["cash_only_shoppers_n"]), "could switch with the right offer")
    kpi(c[2], "Connected, no account", mil(r["connected_unbanked_n"]), "reachable only through wallets or cash top-up")

    by, mix = csv(O, "step8b_types_by_MENA_economy.csv"), csv(O, "step8b_types_payment_mix.csv")
    shares = None
    if pick == "India" and mix is not None:
        shares = mix[mix["scope"] == "India"].set_index("type")["share_of_adults"].reindex([1, 2, 3, 4]).values
    elif by is not None:
        row = by[by["economy"].map(short) == pick]
        if len(row):
            shares = row[[f"Type {t}" for t in range(1, 5)]].iloc[0].values
    b6 = csv(I, "B6_option_value.csv")
    vrow = None
    if b6 is not None:
        m = b6[b6["economy"].map(short) == pick]
        vrow = m.iloc[0] if len(m) else None
    l2, r2 = st.columns(2)
    with l2:
        st.markdown("#### Who the market’s adults are")
        if shares is not None:
            fig = go.Figure(go.Pie(labels=[f"{t}. {TYPE_NAMES[t]}" for t in range(1, 5)], values=shares, hole=0.55,
                                   marker=dict(colors=[BLUE, TEAL_LIGHT, AMBER_LIGHT, INK]), sort=False, texttemplate="%{percent:.0%}"))
            st.plotly_chart(style_fig(fig, 300), **WIDE)
    with r2:
        st.markdown("#### Value of a prepaid incentive")
        if vrow is not None:
            kpi(st, "Net value per 100,000 orders", f"AED {vrow['net_value_AED_per_month']:,.0f}", "per month (15% switch, AED 3 incentive)")
            kpi(st, "Cost of cash today", f"AED {vrow['cost_of_cash_now_AED_per_month']:,.0f}", "per month per 100,000 orders")
            note("Change the assumptions in the Business case planner.")
    st.download_button("⬇️ Download market brief (Markdown)", market_brief(r, bench, bname, vrow),
                       file_name=f"market_brief_{pick.replace(' ', '_')}.md", mime="text/markdown")


# =========================================================================================== 3. COMPARE
def page_compare():
    st.title("Compare markets")
    names = fm["name"].tolist()
    pick = st.multiselect("Markets (up to 6)", names, default=[n for n in ["Saudi Arabia", "Oman", "Jordan", "Egypt", "India"] if n in names],
                          max_selections=6)
    if len(pick) < 2:
        st.info("Choose at least two markets.")
        return
    d = fm[fm["name"].isin(pick)].set_index("name").loc[pick]
    ind_cols = {"readiness_index": "Readiness (0–100)", "account_rate": "Has an account", "internet_rate": "Uses the internet",
                "online_shoppers_share_adults": "Online shoppers (of adults)", "cash_only_rate": "Shoppers paying only cash",
                "connected_unbanked_share": "Connected, no account"}
    z = d[list(ind_cols)].astype(float)
    good = np.array([1, 1, 1, 1, -1, -1])
    rng_ = (z.max() - z.min()).replace(0, 1)
    norm = ((z - z.min()) / rng_)
    norm = norm.where(np.broadcast_to(good > 0, norm.shape), 1 - norm)
    text = [[(f"{d.loc[m, k]:.0f}" if k == "readiness_index" else pct(d.loc[m, k])) for k in ind_cols] for m in pick]
    fig = go.Figure(go.Heatmap(z=norm.values, x=list(ind_cols.values()), y=pick, text=text, texttemplate="%{text}",
                               colorscale=[[0, "#F6D7BF"], [0.5, "#F7F3EA"], [1, "#BFDCE8"]], showscale=False,
                               hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top", tickangle=0)
    st.markdown("#### Scorecard heatmap")
    note("Blue = stronger for digital payment within this selection; orange = weaker.")
    st.plotly_chart(style_fig(fig, 90 + 52 * len(pick), legend=False), **WIDE)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Market sizes")
        long = d[["online_shoppers_n_lower_bound", "cash_only_shoppers_n", "connected_unbanked_n"]].div(1e6).reset_index().melt(
            id_vars="name", var_name="Group", value_name="Millions")
        long["Group"] = long["Group"].map({"online_shoppers_n_lower_bound": "Online shoppers", "cash_only_shoppers_n": "Pay only cash",
                                           "connected_unbanked_n": "Connected, no account"})
        fig = px.bar(long, x="name", y="Millions", color="Group", barmode="group", color_discrete_sequence=[BLUE, ORANGE, INK], labels={"name": ""})
        fig.update_yaxes(type="log", title="Millions of adults (log scale)", tickvals=[0.1, 0.3, 1, 3, 10, 30, 100], ticktext=["0.1", "0.3", "1", "3", "10", "30", "100"])
        st.plotly_chart(style_fig(fig, 380), **WIDE)
    with c2:
        st.markdown("#### Cash habit vs access gap")
        fig = px.scatter(d.reset_index(), x="cash_only_rate", y="connected_unbanked_share", text="name", color="lever",
                         color_discrete_map=LEVER_COL, labels={"cash_only_rate": "Shoppers paying only cash", "connected_unbanked_share": "Connected, no account"})
        fig.update_traces(marker=dict(size=16), textposition="top center")
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_yaxes(tickformat=".0%", range=[0, 0.85])
        fig.add_hline(y=0.30, line_dash="dash", line_color=MUTED)
        fig.add_vline(x=0.30, line_dash="dash", line_color=MUTED)
        st.plotly_chart(style_fig(fig, 380), **WIDE)
    out = d[list(ind_cols) + ["lever", "fin27_answers_n"]].rename(columns={**ind_cols, "lever": "Lever", "fin27_answers_n": "Payment answers"})
    st.download_button("⬇️ Download comparison (CSV)", out.to_csv().encode(), "market_comparison.csv", "text/csv")


# =========================================================================================== 4. INDIA AND MENA
def dumbbell(df, title):
    df = df.copy().iloc[::-1]
    fig = go.Figure()
    for _, r in df.iterrows():
        fig.add_trace(go.Scatter(x=[r["India"], r["MENA"]], y=[r["indicator"]] * 2, mode="lines", line=dict(color="#D9D2C3", width=4),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df["India"], y=df["indicator"], mode="markers", name="India", marker=dict(color=COL_INDIA, size=12),
                             hovertemplate="India: %{x:.0%}<extra>%{y}</extra>"))
    fig.add_trace(go.Scatter(x=df["MENA"], y=df["indicator"], mode="markers", name="MENA", marker=dict(color=COL_MENA, size=12),
                             hovertemplate="MENA: %{x:.0%}<extra>%{y}</extra>"))
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1.02])
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15)))
    return style_fig(fig, 30 * len(df) + 90)


def page_india():
    st.title("India and MENA: two different cash problems")
    note("India is analysed on its own, with its own models, and then compared with the 12 MENA economies that have payment answers.")
    b = b1.set_index("economy") if b1 is not None else None
    if b is not None and "India" in b.index:
        i, m = b.loc["India"], b.loc["MENA (12 economies)"]
        c = st.columns(4)
        kpi(c[0], "Has an account", f"{pct(i['account_rate'])} vs {pct(m['account_rate'])}", "India vs MENA")
        kpi(c[1], "Connected, no account", f"{pct(i['connected_no_account_share'])} vs {pct(m['connected_no_account_share'])}", "share of adults")
        kpi(c[2], "Shoppers paying only cash", f"{pct(i['cash_only_rate'])} vs {pct(m['cash_only_rate'])}", "similar in both")
        kpi(c[3], "Readiness", f"{i['readiness_index']:.0f} vs {m['readiness_index']:.0f}", "same score, opposite reasons")

    c7 = csv(I, "C7_people_or_market.csv")
    if c7 is not None:
        st.markdown("#### People or market? Decomposing the gap")
        note("Each market’s model is applied to the other market’s adults. The gap (MENA minus India) splits into what comes from who the people "
             "are and what comes from the market they live in.")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=c7["target"], x=c7["due_to_people_pts"], name="Due to the people", orientation="h", marker_color=TEAL_LIGHT,
                             hovertemplate="%{x:+.1f} pts<extra>people</extra>"))
        fig.add_trace(go.Bar(y=c7["target"], x=c7["due_to_market_pts"], name="Due to the market", orientation="h", marker_color=ORANGE,
                             hovertemplate="%{x:+.1f} pts<extra>market</extra>"))
        fig.add_trace(go.Scatter(y=c7["target"], x=c7["gap_MENA_minus_India_pts"], mode="markers+text", name="Total gap",
                                 marker=dict(color=INK, size=13, symbol="diamond"), text=[f"{v:+.1f}" for v in c7["gap_MENA_minus_India_pts"]],
                                 textposition="middle right"))
        fig.update_layout(barmode="relative")
        fig.update_xaxes(title="Percentage points (MENA minus India)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 300), **WIDE)
        r = c7[c7["target"].str.startswith("C")].iloc[0]
        insight(f"<b>The account gap is the market, not the people.</b> Indian adults would be {pct(r['India_people_in_MENA_market'])} unbanked under MENA "
                f"conditions; MENA adults only {pct(r['MENA_people_in_India_market'])} under India’s.", "o")

    c1, c2 = csv(I, "C1_people_compared.csv"), csv(I, "C2_attitudes_compared.csv")
    st.markdown("#### Who the adults are, and what they say")
    t1, t2 = st.tabs(["People, connectivity and payments", "Stated reasons (MENA: 7 economies)"])
    if c1 is not None:
        t1.plotly_chart(dumbbell(c1, ""), **WIDE)
    if c2 is not None:
        c2s = c2.copy()
        c2s["indicator"] = c2s["indicator"].str.replace("Why cash (could switch): ", "Why cash: ", regex=False).str.replace(
            "Why no account: ", "No account: ", regex=False)
        t2.plotly_chart(dumbbell(c2s, ""), **WIDE)

    c5 = csv(I, "C5_odds_ratios_compared.csv")
    if c5 is not None:
        st.markdown("#### Do the same factors work the same way? (odds ratios, 95% intervals)")
        tgt = st.radio("Outcome", c5["target"].unique().tolist(), horizontal=True)
        d = c5[c5["target"] == tgt].iloc[::-1].reset_index(drop=True)
        fig = go.Figure()
        for mk, col, off in [("India", COL_INDIA, 0.18), ("MENA", COL_MENA, -0.18)]:
            y = np.arange(len(d)) + off
            fig.add_trace(go.Scatter(x=d[f"{mk}_OR"], y=y, mode="markers", name=mk, marker=dict(color=col, size=10),
                                     error_x=dict(type="data", symmetric=False, array=d[f"{mk}_high"] - d[f"{mk}_OR"],
                                                  arrayminus=d[f"{mk}_OR"] - d[f"{mk}_low"], color=col, thickness=1.5),
                                     hovertemplate=mk + ": %{x:.2f}<extra></extra>"))
        fig.add_vline(x=1, line_dash="dash", line_color=MUTED)
        fig.update_xaxes(type="log", title="Odds ratio (log scale; 1 = no effect)", tickvals=[0.25, 0.5, 1, 2, 4, 8, 16], ticktext=["0.25", "0.5", "1", "2", "4", "8", "16"])
        fig.update_yaxes(tickvals=np.arange(len(d)), ticktext=[f"{t}{' ★' if p < 0.05 else ''}" for t, p in zip(d["term"], d["p_difference"])])
        st.plotly_chart(style_fig(fig, 80 + 46 * len(d)), **WIDE)
        st.caption("★ = India and MENA differ clearly (p < 0.05).")

    c9 = csv(I, "C9_business_answers_compared.csv", index_col=0)
    if c9 is not None:
        with st.expander("Business answers side by side"):
            c9.index = c9.index.str.strip()
            st.table(c9)


# =========================================================================================== 5. SEGMENTS
def page_segments():
    st.title("Customer segments")
    seg = js(M, "segments.json")
    mix = csv(O, "step8b_types_payment_mix.csv")
    if mix is None:
        st.warning("step8b_types_payment_mix.csv not found.")
        return
    scope = st.radio("Scope", ["All economies", "MENA", "India"], horizontal=True, index=1)
    m = mix[mix["scope"] == scope].sort_values("type")
    cols = st.columns(4)
    for col, (_, r) in zip(cols, m.iterrows()):
        t = int(r["type"])
        desc = seg["descriptions"].get(str(t), "") if seg else ""
        warn = "" if r["reliable"] else " · ⚠️ few shoppers"
        kpi(col, f"Type {t} · {TYPE_NAMES[t]}", pct(r["share_of_adults"]), f"of adults · {desc}{warn}")
    long = m.assign(Type=m["type"].map(lambda t: f"{t}. {TYPE_NAMES[t]}")).melt(id_vars=["Type"], value_vars=GROUPS, var_name="Group", value_name="Share")
    fig = px.bar(long, y="Type", x="Share", color="Group", orientation="h", color_discrete_sequence=GROUP_COL, category_orders={"Group": GROUPS},
                 text=long["Share"].map(lambda v: f"{v:.0%}" if v >= 0.05 else ""))
    fig.update_xaxes(tickformat=".0%", title=f"Share of adults ({scope})")
    fig.update_yaxes(title=None, autorange="reversed")
    st.markdown("#### How each type pays")
    st.plotly_chart(style_fig(fig, 320), **WIDE)

    by = csv(O, "step8b_types_by_MENA_economy.csv")
    if by is not None:
        st.markdown("#### Shopper types in each MENA market (and India)")
        h = by.set_index(by["economy"].map(short))[[f"Type {t}" for t in range(1, 5)]]
        h.columns = [f"{t}. {TYPE_NAMES[t]}" for t in range(1, 5)]
        fig = go.Figure(go.Heatmap(z=h.values, x=h.columns, y=h.index, text=[[f"{v:.0%}" for v in row] for row in h.values], texttemplate="%{text}",
                                   colorscale=[[0, "#FBF8F2"], [1, BLUE]], showscale=False, hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 460, legend=False), **WIDE)

    cv = csv(O, "step8b_company_view.csv")
    if cv is None:
        return
    st.markdown("#### Customer-base estimator")
    note("Enter your customer mix by what a firm usually knows. The tool applies the survey results for each of the 16 age × gender × area "
         "combinations and compares you with the market.")
    a, b = st.columns([1, 2])
    with a:
        sc = st.selectbox("Survey market", ["MENA", "India", "All economies"])
        fem = st.slider("Women among your customers (%)", 0, 100, 40)
        urb = st.slider("Urban customers (%)", 0, 100, 75)
    with b:
        ages = ["15-24", "25-34", "35-54", "55+"]
        mix_in = st.data_editor(pd.DataFrame({"Age group": ages, "Share of customers (%)": [30, 35, 28, 7]}), hide_index=True,
                                disabled=["Age group"], key="age_mix", **WIDE)
    tot = float(mix_in["Share of customers (%)"].sum())
    if tot <= 0:
        st.error("Age shares must add up to more than zero.")
        return
    c = cv[cv["scope"] == sc].copy()
    aw = dict(zip(mix_in["Age group"], mix_in["Share of customers (%)"] / tot))
    c["w"] = c["age_group"].map(aw) * np.where(c["gender"] == "Female", fem / 100, 1 - fem / 100) * np.where(c["area"] == "Urban", urb / 100, 1 - urb / 100)
    yours = pd.Series({g: (c["w"] * c[g]).sum() / c["w"].sum() for g in GROUPS})
    avg = pd.Series({g: (c["share_of_adults"] * c[g]).sum() / c["share_of_adults"].sum() for g in GROUPS})
    cash_y = yours[GROUPS[1]] / (yours[GROUPS[0]] + yours[GROUPS[1]])
    cash_a = avg[GROUPS[1]] / (avg[GROUPS[0]] + avg[GROUPS[1]])
    k = st.columns(2)
    kpi(k[0], "Online shoppers like yours paying only cash", pct(cash_y), "vs market average", 100 * (cash_y - cash_a), good_up=False)
    kpi(k[1], "Adults like yours with no account", pct(yours["No account"]), "vs market average", 100 * (yours["No account"] - avg["No account"]), good_up=False)
    comp = pd.DataFrame({"Your customer base": yours, "Market average": avg}).rename_axis("Group").reset_index().melt(
        id_vars="Group", var_name="Base", value_name="Share")
    fig = px.bar(comp, x="Share", y="Base", color="Group", orientation="h", color_discrete_sequence=GROUP_COL, category_orders={"Group": GROUPS},
                 text=comp["Share"].map(lambda v: f"{v:.0%}" if v >= 0.05 else ""))
    fig.update_xaxes(tickformat=".0%", title=None)
    fig.update_yaxes(title=None, categoryorder="array", categoryarray=["Market average", "Your customer base"])
    st.plotly_chart(style_fig(fig, 220), **WIDE)
    weak = c[(c["w"] > 0.02) & (~c["reliable"].astype(bool))]
    if len(weak):
        st.caption(f"⚠️ {len(weak)} of your larger customer cells rest on fewer than 100 survey shoppers.")


# =========================================================================================== 6. SIMULATOR
def page_simulator():
    st.title("Segment simulator")
    note("A profile stands for a group of similar adults. Chances are corrected to real-world rates and to each market’s observed level. "
         "Never use them to judge, refuse or price one person.")
    meta, offsets, seg = js(M, "meta.json"), js(M, "market_offsets.json"), js(M, "segments.json")
    f1, f2, f3 = st.columns(3)
    market = f1.selectbox("Market", list(MARKETS), index=1)
    age = f1.slider("Age", 15, 80, 28)
    female = f1.radio("Gender", ["Female", "Male"], horizontal=True) == "Female"
    educ = f2.selectbox("Education", ["Primary or less", "Secondary", "Tertiary"], index=1)
    inc = f2.select_slider("Income fifth within the market", options=[1, 2, 3, 4, 5], value=3)
    work = f2.toggle("In the workforce", True)
    urban = f3.toggle("Lives in an urban area", True)
    phone = f3.toggle("Owns a mobile phone", True)
    internet = f3.toggle("Uses the internet", True)
    EDU = {"Primary or less": "primary", "Secondary": "secondary", "Tertiary": "tertiary"}
    INC = ["q1_poorest", "q2", "q3", "q4", "q5_richest"]
    base = {"age": age, "female01": float(female), "employed": float(work), "urban": float(urban), "has_phone": float(phone),
            "internet": float(internet), "educ_cat": EDU[educ], "inc_cat": INC[inc - 1]}

    if seg:
        cats = {"age_group": "15-24" if age <= 24 else "25-34" if age <= 34 else "35-54" if age <= 54 else "55+",
                "gender": "Female" if female else "Male", "education": educ,
                "income": "Poorest 40%" if inc <= 2 else "Middle 40%" if inc <= 4 else "Richest 20%",
                "work": "In workforce" if work else "Out of workforce", "area": "Urban" if urban else "Rural",
                "connectivity": "Internet user" if internet else "Phone, no internet" if phone else "Not connected"}
        t, good = assign_type(seg, cats)
        insight(f"<b>Shopper type {t}: {TYPE_NAMES[t]}</b> · typical member: {seg['descriptions'].get(str(t), '')}"
                f"{'' if good else ' · far from every type centre, so the fit is loose'}", "" if good else "o")

    models, err = load_models(M)
    if meta is None or models is None:
        st.error("The saved models could not be loaded, so predictions are unavailable. The usual cause is a different scikit-learn or "
                 f"XGBoost version from Colab (see README).\n\nDetails: {err}")
        return
    p = predict(models, meta, offsets, [base], market).iloc[0]
    connected = phone or internet
    LAB = {"A": ("Shops online", "among adults with an account, card or mobile money"),
           "B": ("Pays only cash on delivery", "among online shoppers"),
           "C": ("Has no account", "among connected adults")}
    keys = [k for k in "ABC" if k != "C" or connected]
    fig = go.Figure()
    for k in keys:
        avg = meta["models"][k]["average_rate"]
        fig.add_trace(go.Bar(y=[LAB[k][0]], x=[p[k]], orientation="h", marker_color=[BLUE, ORANGE, INK]["ABC".index(k)],
                             text=[f"{p[k]:.0%}"], textposition="outside", showlegend=False, hovertemplate=f"{LAB[k][1]}: %{{x:.1%}}<extra></extra>"))
        fig.add_trace(go.Scatter(y=[LAB[k][0]], x=[avg], mode="markers", marker=dict(symbol="line-ns", size=28, line=dict(width=3, color=MUTED)),
                                 name="Average of all surveyed adults", showlegend=(k == keys[0]), hovertemplate=f"average: {avg:.0%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    st.markdown("#### Predicted chances for this segment")
    st.plotly_chart(style_fig(fig, 260), **WIDE)
    if not connected:
        st.caption("Model C covers connected adults only, so it is not shown for this profile.")

    st.markdown("#### What would move this segment?")
    note("Change one attribute at a time and see how each chance shifts, in percentage points.")
    changes = {"Starts using the internet": {"internet": 1.0, "has_phone": 1.0}, "Tertiary education": {"educ_cat": "tertiary"},
               "Richest income fifth": {"inc_cat": "q5_richest"}, "Moves to a city": {"urban": 1.0}, "Joins the workforce": {"employed": 1.0},
               "Ten years older": {"age": age + 10}}
    rows, labels = [], []
    for lab, ch in changes.items():
        new = {**base, **ch}
        if new != base:
            rows.append(new)
            labels.append(lab)
    if rows:
        alt_p = predict(models, meta, offsets, rows, market)
        eff = (alt_p - p.values) * 100
        eff.index = labels
        long = eff.rename_axis("Change").reset_index().melt(id_vars="Change", var_name="Model", value_name="pts")
        long["Outcome"] = long["Model"].map({k: LAB[k][0] for k in "ABC"})
        if not connected:
            long = long[long["Model"] != "C"]
        fig = px.bar(long, y="Change", x="pts", color="Outcome", barmode="group", orientation="h",
                     color_discrete_map={LAB["A"][0]: BLUE, LAB["B"][0]: ORANGE, LAB["C"][0]: INK})
        fig.add_vline(x=0, line_color=MUTED)
        fig.update_xaxes(title="Change in chance (percentage points)")
        fig.update_yaxes(title=None, autorange="reversed")
        st.plotly_chart(style_fig(fig, 80 + 60 * len(labels)), **WIDE)

    st.markdown("#### Same segment, different market")
    allm = pd.concat([predict(models, meta, offsets, [base], mk).assign(Market=mk) for mk in MARKETS])
    long = allm.melt(id_vars="Market", var_name="Model", value_name="Chance")
    long["Outcome"] = long["Model"].map({k: LAB[k][0] for k in "ABC"})
    fig = px.bar(long, x="Outcome", y="Chance", color="Market", barmode="group", text=long["Chance"].map(lambda v: f"{v:.0%}"),
                 color_discrete_sequence=[COL_INDIA, COL_MENA, BLUE])
    fig.update_yaxes(tickformat=".0%", range=[0, min(1, max(0.25, 1.25 * long["Chance"].max()))], title=None)
    fig.update_xaxes(title=None)
    st.plotly_chart(style_fig(fig, 340), **WIDE)
    st.caption("Model B (pays only cash) is the weakest model (AUC 0.68): use it to compare groups, and the firm’s own order data to find cash payers.")


# =========================================================================================== 7. BUSINESS CASE
def page_business_case():
    st.title("Business case planner")
    note("Plan a payment programme across markets. Only the cash-only shares come from the survey; volumes, costs, switch and uptake rates "
         "are your assumptions. Results are scenarios, not forecasts.")
    names = fm["name"].tolist()
    pick = st.multiselect("Markets in the programme", names, default=[n for n in ["Saudi Arabia", "Jordan", "Egypt"] if n in names])
    if not pick:
        st.info("Choose at least one market.")
        return
    base = fm.set_index("name").loc[pick]
    plan = pd.DataFrame({"Market": pick, "Orders per month": [100_000] * len(pick),
                         "Cash-only share (%)": (100 * base["cash_only_rate"]).round(1).values, "Lever": base["lever"].values})
    plan = st.data_editor(plan, hide_index=True, disabled=["Market", "Lever"], key="plan",
                          column_config={"Orders per month": st.column_config.NumberColumn(min_value=0, step=10_000, format="localized"),
                                         "Cash-only share (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=1.0)}, **WIDE)

    st.markdown("#### Assumptions")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Prepaid incentive**")
        switch = st.slider("Cash orders that switch (%)", 0, 60, 15) / 100
        incentive = st.number_input("Incentive per switched order (AED)", 0.0, 50.0, 3.0, 0.5)
    with b:
        st.markdown("**Cost of cash**")
        handling = st.number_input("Handling cost per cash order (AED)", 0.0, 50.0, 6.0, 0.5)
        refusal = st.slider("Cash orders refused at the door (%)", 0, 40, 10) / 100
        loss = st.number_input("Loss per refused order (AED)", 0.0, 300.0, 20.0, 1.0)
    with c:
        st.markdown("**Wallet partnership** (wallet-lever markets)")
        use_wallet = st.toggle("Include wallet onboarding", True)
        uptake = st.slider("Remaining cash orders moved via wallet (%)", 0, 30, 5) / 100
        onboard = st.number_input("Wallet cost per moved order (AED)", 0.0, 50.0, 4.0, 0.5)

    value_per = handling + refusal * loss
    p = plan.copy()
    p["Cash orders"] = p["Orders per month"] * p["Cash-only share (%)"] / 100
    p["Moved by incentive"] = p["Cash orders"] * switch
    p["Incentive value (AED)"] = p["Moved by incentive"] * (value_per - incentive)
    wallet_on = ((p["Lever"] == "Wallets") & use_wallet).values
    p["Moved by wallet"] = np.where(wallet_on, (p["Cash orders"] - p["Moved by incentive"]) * uptake, 0.0)
    p["Wallet value (AED)"] = p["Moved by wallet"] * (value_per - onboard)
    p["Net value (AED/month)"] = p["Incentive value (AED)"] + p["Wallet value (AED)"]
    p["Cost of cash today (AED/month)"] = p["Cash orders"] * value_per
    tot = float(p["Net value (AED/month)"].sum())

    k = st.columns(4)
    kpi(k[0], "Net value per month", f"AED {tot:,.0f}", f"AED {12 * tot:,.0f} a year")
    kpi(k[1], "Orders moved off cash", f"{(p['Moved by incentive'] + p['Moved by wallet']).sum():,.0f}", "per month")
    kpi(k[2], "Cost of cash today", f"AED {p['Cost of cash today (AED/month)'].sum():,.0f}", "per month, before the programme")
    kpi(k[3], "Break-even incentive", f"AED {value_per:,.2f}", "per order (handling + refusal × loss)")

    def total_value(sw=switch, inc=incentive, ha=handling, re=refusal, lo=loss, up=uptake, ob=onboard):
        vp = ha + re * lo
        cash = p["Cash orders"].values
        mi = cash * sw
        mw = np.where(wallet_on, (cash - mi) * up, 0.0)
        return float((mi * (vp - inc) + mw * (vp - ob)).sum())

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Value by market and lever")
        long = p.melt(id_vars="Market", value_vars=["Incentive value (AED)", "Wallet value (AED)"], var_name="Source", value_name="AED")
        fig = px.bar(long, x="Market", y="AED", color="Source", color_discrete_sequence=[BLUE, ORANGE])
        fig.update_layout(barmode="relative")
        fig.update_yaxes(title="AED per month", tickformat=",.0f")
        fig.update_xaxes(title=None)
        st.plotly_chart(style_fig(fig, 360), **WIDE)
    with right:
        st.markdown("#### What drives the result (tornado)")
        drivers = {"Switch rate": ("sw", switch), "Incentive": ("inc", incentive), "Handling cost": ("ha", handling),
                   "Refusal rate": ("re", refusal), "Loss per refusal": ("lo", loss)}
        if use_wallet and wallet_on.any():
            drivers.update({"Wallet uptake": ("up", uptake), "Wallet cost": ("ob", onboard)})
        rows = [(lab, total_value(**{arg: v * 0.5}) - tot, total_value(**{arg: v * 1.5}) - tot) for lab, (arg, v) in drivers.items()]
        t = pd.DataFrame(rows, columns=["Driver", "Low", "High"])
        t["span"] = (t["High"] - t["Low"]).abs()
        t = t.sort_values("span")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=t["Driver"], x=t["Low"], orientation="h", name="Driver at 50% of your value", marker_color=AMBER_LIGHT))
        fig.add_trace(go.Bar(y=t["Driver"], x=t["High"], orientation="h", name="Driver at 150% of your value", marker_color=TEAL_LIGHT))
        fig.update_layout(barmode="overlay")
        fig.add_vline(x=0, line_color=INK)
        fig.update_xaxes(title=f"Change from AED {tot:,.0f} per month", tickformat=",.0f")
        st.plotly_chart(style_fig(fig, 360), **WIDE)

    st.markdown("#### Risk range (Monte Carlo)")
    note("Each uncertain assumption is drawn from a triangular range around your value (50% to 150%), 10,000 times, to show the spread of outcomes.")
    rng = np.random.default_rng(42)
    n = 10_000

    def tri(v):
        return rng.triangular(0.5 * v, v, 1.5 * v, n) if v > 0 else np.zeros(n)
    sw, inc, ha, re, lo, up, ob = tri(switch), tri(incentive), tri(handling), np.clip(tri(refusal), 0, 1), tri(loss), tri(uptake), tri(onboard)
    vp = ha + re * lo
    cash = p["Cash orders"].values[:, None]
    mi = cash * sw
    mw = np.where(wallet_on[:, None], (cash - mi) * up, 0.0)
    sims = (mi * (vp - inc) + mw * (vp - ob)).sum(axis=0)
    p10, p50, p90 = np.percentile(sims, [10, 50, 90])
    k = st.columns(4)
    kpi(k[0], "P10 (cautious)", f"AED {p10:,.0f}", "per month")
    kpi(k[1], "P50 (median)", f"AED {p50:,.0f}", "per month")
    kpi(k[2], "P90 (optimistic)", f"AED {p90:,.0f}", "per month")
    kpi(k[3], "Chance of positive value", pct((sims > 0).mean()), "across simulations")
    fig = go.Figure(go.Histogram(x=sims, nbinsx=60, marker_color=BLUE, opacity=0.85, hovertemplate="AED %{x:,.0f}: %{y}<extra></extra>"))
    for v, lab in [(p10, "P10"), (p50, "P50"), (p90, "P90")]:
        fig.add_vline(x=v, line_dash="dash", line_color=ORANGE, annotation_text=lab, annotation_position="top")
    fig.update_xaxes(title="Net value per month (AED)", tickformat=",.0f")
    fig.update_yaxes(title="Simulations")
    st.plotly_chart(style_fig(fig, 320, legend=False), **WIDE)

    with st.expander("Detailed table"):
        show = p[["Market", "Lever", "Orders per month", "Cash orders", "Moved by incentive", "Moved by wallet", "Incentive value (AED)",
                  "Wallet value (AED)", "Net value (AED/month)", "Cost of cash today (AED/month)"]]
        st.dataframe(show.style.format({c: "{:,.0f}" for c in show.columns if c not in ("Market", "Lever")}), hide_index=True, **WIDE)
    buf = io.StringIO()
    p.to_csv(buf, index=False)
    st.download_button("⬇️ Download business case (CSV)", buf.getvalue().encode(), "business_case.csv", "text/csv")


# =========================================================================================== 8. MODELS
def page_models():
    st.title("Model insights and governance")
    res, meta = csv(O, "step4_model_results.csv"), js(M, "meta.json")
    best = {k: v["algorithm"] for k, v in (meta or {}).get("models", {}).items()}
    tabs = st.tabs(["Accuracy", "Unseen markets", "What drives the models", "Fairness", "Hypotheses", "Rules and model card"])
    with tabs[0]:
        if res is not None:
            res = res.copy()
            res["label"] = res["model"] + ". " + res["outcome"].str.replace(r" \(.*\)", "", regex=True)
            fig = go.Figure()
            for alg, col in [("Logistic regression", SAND), ("Random forest", TEAL_LIGHT), ("XGBoost", BLUE)]:
                d = res[res["algorithm"] == alg]
                fig.add_trace(go.Bar(x=d["label"], y=d["ROC_AUC"], name=alg, marker_color=col,
                                     error_y=dict(type="data", symmetric=False, array=d["AUC_CI_high"] - d["ROC_AUC"],
                                                  arrayminus=d["ROC_AUC"] - d["AUC_CI_low"], color=INK, thickness=1),
                                     text=[f"{v:.3f}{' ✓' if best.get(m) == alg else ''}" for v, m in zip(d["ROC_AUC"], d["model"])],
                                     textposition="inside", insidetextanchor="end", textfont=dict(color=INK, size=12)))
            fig.add_hline(y=0.70, line_dash="dash", line_color=ORANGE, annotation_text="0.70 target", annotation_position="top left")
            fig.update_yaxes(range=[0.5, 0.92], title="Weighted test ROC-AUC (95% bootstrap interval)")
            fig.update_layout(barmode="group")
            st.plotly_chart(style_fig(fig, 420), **WIDE)
            st.caption("✓ = algorithm used in the tool. The axis starts at 0.5 (chance). Tree models beat logistic regression by only 0.003–0.013 AUC.")
            show = res[[best.get(m) == a for m, a in zip(res["model"], res["algorithm"])]][
                ["label", "algorithm", "ROC_AUC", "PR_AUC", "Brier", "Mean_predicted", "Observed_rate"]]
            st.dataframe(show.rename(columns={"label": "Model", "algorithm": "Algorithm", "ROC_AUC": "ROC-AUC", "PR_AUC": "PR-AUC",
                                              "Mean_predicted": "Predicted rate", "Observed_rate": "Observed rate"}).style.format(
                {"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.3f}", "Predicted rate": "{:.1%}", "Observed rate": "{:.1%}"}),
                hide_index=True, **WIDE)
        cal = Path(O) / "step4_calibration.png" if O else None
        if cal and cal.exists():
            st.image(str(cal), caption="Calibration: predicted chances against observed rates (from the notebook).")
    with tabs[1]:
        tr = csv(O, "step5_transfer_and_MENA.csv")
        if tr is not None and res is not None:
            usual = {r["model"]: r["ROC_AUC"] for _, r in res.iterrows() if best.get(r["model"]) == r["algorithm"]}
            long = []
            for _, r in tr.iterrows():
                for lab, v in [("Usual test set", usual.get(r["model"])), ("Whole economies held out", r["held_out_economies_AUC_mean"]),
                               ("Trained without MENA, tested on MENA", r["train_nonMENA_test_MENA_AUC"])]:
                    long.append({"Model": f"Model {r['model']} ({r['algorithm']})", "Test": lab, "AUC": v})
            fig = px.bar(pd.DataFrame(long), x="Model", y="AUC", color="Test", barmode="group", text_auto=".3f",
                         color_discrete_sequence=[INK, BLUE, TEAL_LIGHT])
            fig.add_hline(y=0.70, line_dash="dash", line_color=ORANGE)
            fig.update_yaxes(range=[0.5, 0.9])
            st.plotly_chart(style_fig(fig, 400), **WIDE)
            st.caption("A firm entering a new market has no local data, so models were also tested on whole economies they never saw.")
    with tabs[2]:
        mk = st.radio("Model", ["A", "B", "C"], horizontal=True,
                      format_func=lambda k: f"{k}. {(meta or {}).get('models', {}).get(k, {}).get('label', k)}")
        c1, c2 = st.columns(2)
        sh = csv(O, f"step6_shap_importance_model{mk}.csv", index_col=0)
        if sh is not None:
            s = sh["mean_abs_shap"].sort_values(ascending=False).head(10).iloc[::-1]
            lab = [PRETTY.get(i, str(i).replace("regionwb_", "Region: ").replace(" (excluding high income)", "")) for i in s.index]
            fig = go.Figure(go.Bar(x=s.values, y=lab, orientation="h", marker_color=BLUE))
            fig.update_layout(title=dict(text="Top 10 inputs (mean |SHAP|)", font=dict(size=15)))
            c1.plotly_chart(style_fig(fig, 420, legend=False), **WIDE)
        orr = csv(O, f"step6_odds_ratios_model{mk}.csv", index_col=0)
        if orr is not None:
            o = orr.drop(index=[i for i in orr.index if i == "const" or str(i).startswith("region")], errors="ignore").iloc[::-1]
            lab = [PRETTY.get(i, i) for i in o.index]
            col = [BLUE if lo > 1 else ORANGE if hi < 1 else SAND for lo, hi in zip(o["CI_low"], o["CI_high"])]
            fig = go.Figure(go.Scatter(x=o["odds_ratio"], y=lab, mode="markers", marker=dict(color=col, size=11),
                                       error_x=dict(type="data", symmetric=False, array=o["CI_high"] - o["odds_ratio"],
                                                    arrayminus=o["odds_ratio"] - o["CI_low"], color=MUTED),
                                       hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            fig.add_vline(x=1, line_dash="dash", line_color=MUTED)
            fig.update_xaxes(type="log", title="Odds ratio (log scale)", tickvals=[0.25, 0.5, 1, 2, 4, 8, 16], ticktext=["0.25", "0.5", "1", "2", "4", "8", "16"])
            fig.update_layout(title=dict(text="Odds ratios, weighted logistic regression (95% CI)", font=dict(size=15)))
            c2.plotly_chart(style_fig(fig, 420, legend=False), **WIDE)
        st.caption("Blue = raises the odds, orange = lowers them, grey = interval includes 1. Errors clustered by economy.")
    with tabs[3]:
        fa = csv(O, "step7_fairness.csv")
        if fa is not None:
            fa = fa.copy()
            fa["Group"] = fa["group"].map({"female01": "Gender", "age_band": "Age band", "inc_cat": "Income fifth"}).fillna(fa["group"])
            pv = fa.pivot(index="model", columns="Group", values="gap")
            fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=[f"Model {m}" for m in pv.index],
                                       text=[[f"{v:.3f}{' ✗' if v > 0.05 else ' ✓'}" for v in row] for row in pv.values], texttemplate="%{text}",
                                       colorscale=[[0, "#DCEAF0"], [0.4, "#F5F0E6"], [1, "#F0A26B"]], zmin=0, zmax=0.13, showscale=False))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig, 260, legend=False), **WIDE)
            st.caption("Largest accuracy (AUC) gap between groups. Rule: 0.05 or less (✓). Model B fails on age and income, so it is never used to target individuals.")
    with tabs[4]:
        hy = csv(O, "step6_hypotheses.csv")
        if hy is not None:
            st.dataframe(hy.style.format({"odds_ratio": "{:.2f}", "CI_low": "{:.2f}", "CI_high": "{:.2f}"}), hide_index=True, **WIDE)
            st.caption("H1, H3 and H5 supported; H2 partly; H4 not supported (MENA splits into low-cash and high-cash markets).")
    with tabs[5]:
        st.markdown("""
**Rules for use**
- Results describe **groups of adults**, never individuals: do not use them to refuse service, set prices or judge a person.
- **Cash on delivery stays available** in every scenario; digital payment is offered, never forced.
- Payment mix by market and type comes from **weighted survey shares**, not from Model B, which is below the 0.70 target.
- Findings are **associations, not causes**, from one 2024 survey; refresh yearly and replace averages with the firm’s order data.
- Markets with fewer than 100 payment answers (Egypt, Lebanon, Morocco) are **indicative only**; shopper numbers are **lower bounds**.
""")
        card = Path(O) / "model_card.md" if O else None
        if card and card.exists():
            with st.expander("Model card"):
                st.markdown(card.read_text())


{PAGES[0]: page_overview, PAGES[1]: page_deep_dive, PAGES[2]: page_compare, PAGES[3]: page_india, PAGES[4]: page_segments,
 PAGES[5]: page_simulator, PAGES[6]: page_business_case, PAGES[7]: page_models}[page]()
