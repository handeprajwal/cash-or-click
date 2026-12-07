"""
Cash or Click? Payment Readiness Decision Tool (BUS922 Capstone)

Reads the saved outputs of the two Colab notebooks:
  BUS922_outputs/        (BUS922_Findex_Analysis.ipynb: tables, models/, model_card.md)
  india_mena_outputs/    (BUS922_India_vs_MENA.ipynb: India and MENA tables)

Run from the folder that holds those two folders:
  pip install -r requirements.txt
  streamlit run app.py

The raw Findex microdata are never needed or loaded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Streamlit 1.46+ uses width="stretch"; older versions use use_container_width
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _v = (1, 46)
WIDE = {"width": "stretch"} if _v >= (1, 46) else {"use_container_width": True}

st.set_page_config(page_title="Cash or Click? Decision Tool", page_icon="💳", layout="wide")

INK, BLUE, ORANGE, SAND, GREY = "#14252B", "#1E6A86", "#D9772B", "#CFC6B4", "#8E9A9E"
COL_INDIA, COL_MENA = "#2a78d6", "#eb6834"
GROUPS = ["Shops online, pays online", "Shops online, pays cash", "Has account, does not shop online", "No account"]
GROUP_COLOURS = [BLUE, ORANGE, SAND, INK]
TYPE_NAMES = {1: "Working and online", 2: "Young and online", 3: "Rural workers, basic phone", 4: "Offline and not working"}
LEVERS = {
    "prepaid": "Promote prepaid and pay-later: most shoppers already pay online",
    "incentive": "Break the cash habit: prepaid incentives, pay-later and card acceptance",
    "wallets": "Keep cash on delivery; partner with wallets and cash top-up to reach adults without an account",
}


# --------------------------------------------------------------------------------------------- data
def find_folder(*names: str) -> Path | None:
    here = Path(__file__).resolve().parent
    env = os.environ.get("BUS922_" + names[0].upper())
    if env and Path(env).is_dir():
        return Path(env)
    for base in (here, here.parent, Path.cwd()):
        for n in names:
            if (base / n).is_dir():
                return base / n
    return None


OUT = find_folder("BUS922_outputs", "outputs")
IMO = find_folder("india_mena_outputs", "outputs_india_mena")


@st.cache_data
def read_csv(folder: str | None, name: str, **kw) -> pd.DataFrame | None:
    if folder is None:
        return None
    p = Path(folder) / name
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data
def read_json(folder: str | None, name: str):
    if folder is None:
        return None
    p = Path(folder) / name
    return json.loads(p.read_text()) if p.exists() else None


def need(df, label: str) -> bool:
    if df is None:
        st.warning(f"{label} not found. Put the output folders next to app.py (see the sidebar).")
        return False
    return True


def lever_for(unbanked: float, cash_only: float) -> str:
    """Same rule as the India and MENA notebook (Step B7)."""
    if pd.notna(unbanked) and unbanked >= 0.30:
        return "wallets"
    if pd.notna(cash_only) and cash_only >= 0.30:
        return "incentive"
    return "prepaid"


def pct(x, d=0) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.{d}f}%"


def short_name(s: str) -> str:
    return {"Iran, Islamic Rep.": "Iran", "Egypt, Arab Rep.": "Egypt"}.get(s, s)


ind = read_csv(str(OUT) if OUT else None, "step8_economy_indicators.csv")
if ind is not None:
    ind["name"] = ind["economy"].map(short_name)
    ind["rank_of_ranked"] = ind["readiness_index"].rank(ascending=False, method="min")
    ind["lever"] = [lever_for(u, c) for u, c in zip(ind["connected_unbanked_share"], ind["cash_only_rate"])]


def focus_markets() -> pd.DataFrame | None:
    """The 12 MENA economies with payment answers, plus India."""
    if ind is None:
        return None
    m = ind[((ind["mena"] == 1) & ind["cash_only_rate"].notna()) | (ind["economycode"] == "IND")].copy()
    m["group"] = np.where(m["economycode"] == "IND", "India", "MENA")
    return m.sort_values("readiness_index", ascending=False)


# --------------------------------------------------------------------------------------------- models
@st.cache_resource
def load_models(folder: str | None):
    if folder is None:
        return None, "models folder not found"
    mdir = Path(folder) / "models"
    try:
        import joblib
        models = {k: joblib.load(mdir / f"model_{k}.joblib") for k in "ABC"}
        return models, None
    except Exception as e:  # version mismatch or missing file
        return None, f"{type(e).__name__}: {e}"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


MARKET_SETTINGS = {  # regionwb and mena flag the models were trained with, plus the notebook's market correction
    "India": ("South Asia", 0, "India"),
    "MENA outside the Gulf": ("Middle East & North Africa (excluding high income)", 1, "MENA (not Gulf)"),
    "MENA Gulf (Saudi Arabia, Oman)": ("High income", 1, "MENA Gulf"),
}


def predict_profile(models, meta, offsets, row: dict, market: str) -> dict:
    reg, mena, off_key = MARKET_SETTINGS[market]
    X = pd.DataFrame([{**row, "regionwb": reg, "mena": mena}])[meta["features"]]
    out = {}
    for k in "ABC":
        p = models[k].predict_proba(X)[:, 1]
        pw = meta["models"][k]["pos_weight"]
        pc = p / (p + (1 - p) * pw)  # undo class weights (Elkan 2001), as in the notebook
        off = (offsets or {}).get(k, {}).get(off_key, 0.0)
        out[k] = float(expit(logit(pc) + off)[0])
    return out


def assign_type(seg: dict, cats: dict) -> tuple[int, float, bool]:
    """Place a profile on the MCA dimensions (Step 8B) and return the nearest shopper type."""
    q = len(seg["profile"])
    z = np.array([1.0 if f"{g} = {cats[g]}" == c else 0.0 for c in seg["categories"] for g in [c.split(" = ")[0]]])
    cm = np.array(seg["col_mass"])
    f = ((z / q - cm) / np.sqrt(cm)) @ np.array(seg["axes"])
    d = np.sqrt(((np.array(seg["centers"]) - f) ** 2).sum(axis=1))
    t = int(np.argmin(d))
    return t + 1, float(d[t]), bool(d[t] <= seg["radius90"][t])


# --------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Cash or Click?")
    st.caption("Payment readiness decision tool for e-commerce in MENA and India. BUS922 Capstone, Prajwal Hande.")
    st.markdown("**Data:** World Bank Global Findex 2025 microdata (Gallup fieldwork 2024), survey-weighted.")
    st.markdown("**Folders found**")
    st.write("BUS922_outputs:", "✅" if OUT else "❌ missing")
    st.write("india_mena_outputs:", "✅" if IMO else "❌ missing")
    if not (OUT and IMO):
        st.info("Put app.py in the folder that holds BUS922_outputs and india_mena_outputs, or set the "
                "BUS922_BUS922_OUTPUTS and BUS922_INDIA_MENA_OUTPUTS environment variables.")
    st.divider()
    st.caption("Results describe groups of adults, not individuals. Cash on delivery stays available in every scenario.")

st.title("Cash or Click? Payment readiness decision tool")
st.caption("Where should an e-commerce firm push digital payment, and where must cash on delivery stay?")

tabs = st.tabs(["1 · Market scorecard", "2 · India and MENA", "3 · Shopper types",
                "4 · Shopper profile", "5 · What-if simulator", "6 · Responsible use"])

# ============================================================================== 1. MARKET SCORECARD
with tabs[0]:
    fm = focus_markets()
    if need(fm, "step8_economy_indicators.csv"):
        st.subheader("Which market is ready for digital payment?")
        names = fm["name"].tolist()
        default = names.index("Saudi Arabia") if "Saudi Arabia" in names else 0
        c1, c2 = st.columns([1, 2])
        with c1:
            pick = st.selectbox("Market", names, index=default)
        r = fm[fm["name"] == pick].iloc[0]
        lever = r["lever"]
        k = st.columns(5)
        k[0].metric(f"Readiness (rank {int(r['rank_of_ranked'])} of {ind['readiness_index'].notna().sum()})", f"{r['readiness_index']:.0f} / 100")
        k[1].metric("Has an account", pct(r["account_rate"]))
        k[2].metric("Uses the internet", pct(r["internet_rate"]))
        k[3].metric("Shoppers paying only cash", pct(r["cash_only_rate"]))
        k[4].metric("Connected, no account", pct(r["connected_unbanked_share"]))
        box = {"prepaid": st.success, "incentive": st.warning, "wallets": st.info}[lever]
        box(f"**Suggested lever:** {LEVERS[lever]}")
        s1, s2, s3 = st.columns(3)
        s1.metric("Online shoppers (lower bound)", f"{r['online_shoppers_n_lower_bound'] / 1e6:.1f} m")
        s2.metric("Pay only cash", f"{r['cash_only_shoppers_n'] / 1e6:.1f} m")
        s3.metric("Connected adults without an account", f"{r['connected_unbanked_n'] / 1e6:.1f} m")
        if r["fin27_answers_n"] < 100:
            st.caption(f"⚠️ Only {int(r['fin27_answers_n'])} payment answers in this market: treat the cash-only share as indicative.")

        st.markdown("#### All focus markets")
        chart = alt.Chart(fm).mark_bar().encode(
            x=alt.X("readiness_index:Q", title="Payment Readiness Index (0–100, ranked across economies)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("name:N", sort="-x", title=None),
            color=alt.Color("lever:N", title="Lever", scale=alt.Scale(domain=list(LEVERS), range=[BLUE, INK, ORANGE]),
                            legend=alt.Legend(labelExpr="datum.label == 'prepaid' ? 'Prepaid' : datum.label == 'incentive' ? 'Break habit' : 'Wallets'")),
            tooltip=["name", alt.Tooltip("readiness_index:Q", format=".0f"), alt.Tooltip("cash_only_rate:Q", format=".0%"),
                     alt.Tooltip("connected_unbanked_share:Q", format=".0%")],
        ).properties(height=380)
        st.altair_chart(chart, **WIDE)
        table = fm[["name", "readiness_index", "account_rate", "internet_rate", "cash_only_rate", "connected_unbanked_share", "fin27_answers_n", "lever"]].rename(columns={
            "name": "Market", "readiness_index": "Readiness", "account_rate": "Account", "internet_rate": "Internet",
            "cash_only_rate": "Cash-only shoppers", "connected_unbanked_share": "Connected, no account", "fin27_answers_n": "Payment answers", "lever": "Lever"})
        table["Lever"] = table["Lever"].map({"prepaid": "Prepaid", "incentive": "Break the habit", "wallets": "Wallets"})
        st.dataframe(table.style.format({"Readiness": "{:.0f}", "Account": "{:.0%}", "Internet": "{:.0%}", "Cash-only shoppers": "{:.0%}",
                                         "Connected, no account": "{:.0%}", "Payment answers": "{:.0f}"}), hide_index=True, **WIDE)
        st.caption("Lever rule (notebook Step B7): connected-unbanked ≥ 30% of adults → wallets; else cash-only ≥ 30% of shoppers → "
                   "break the habit; else prepaid. Shopper numbers are lower bounds because only account holders were asked about online shopping.")
        with st.expander("Compare with all ranked economies"):
            allr = ind[ind["readiness_index"].notna()].sort_values("readiness_index", ascending=False)
            st.dataframe(allr[["name", "region", "readiness_index", "account_rate", "internet_rate", "cash_only_rate"]].rename(
                columns={"name": "Economy", "region": "Region", "readiness_index": "Readiness", "account_rate": "Account",
                         "internet_rate": "Internet", "cash_only_rate": "Cash-only shoppers"}).style.format(
                {"Readiness": "{:.0f}", "Account": "{:.0%}", "Internet": "{:.0%}", "Cash-only shoppers": "{:.0%}"}),
                hide_index=True, **WIDE, height=360)

# ============================================================================== 2. INDIA AND MENA
with tabs[1]:
    st.subheader("India and MENA: two different cash problems")
    st.caption("India is analysed on its own with its own models, then compared with the 12 MENA economies that have payment answers.")
    c9 = read_csv(str(IMO) if IMO else None, "C9_business_answers_compared.csv", index_col=0)
    if need(c9, "C9_business_answers_compared.csv"):
        c9.index = c9.index.str.strip()
        st.table(c9)
    c1 = read_csv(str(IMO) if IMO else None, "C1_people_compared.csv")
    c2 = read_csv(str(IMO) if IMO else None, "C2_attitudes_compared.csv")
    left = right = st.container()

    def paired(df, title):
        long = df.melt(id_vars=["indicator"], value_vars=["India", "MENA"], var_name="Market", value_name="Share")
        return alt.Chart(long).mark_bar().encode(
            y=alt.Y("indicator:N", title=None, sort=list(df["indicator"]), axis=alt.Axis(labelLimit=420)),
            x=alt.X("Share:Q", axis=alt.Axis(format="%"), title="Weighted share", scale=alt.Scale(domain=[0, 1])),
            yOffset="Market:N",
            color=alt.Color("Market:N", scale=alt.Scale(domain=["India", "MENA"], range=[COL_INDIA, COL_MENA])),
            tooltip=["indicator", "Market", alt.Tooltip("Share:Q", format=".0%")],
        ).properties(title=title, height=34 * len(df) + 40)

    with left:
        if need(c1, "C1_people_compared.csv"):
            st.altair_chart(paired(c1, "People, connectivity and payments"), **WIDE)
    with right:
        if need(c2, "C2_attitudes_compared.csv"):
            st.altair_chart(paired(c2, "Stated reasons (MENA: 7 economies)"), **WIDE)

    c7 = read_csv(str(IMO) if IMO else None, "C7_people_or_market.csv")
    if need(c7, "C7_people_or_market.csv"):
        st.markdown("#### People or market?")
        st.caption("Each market’s model is applied to the other market’s adults. If the result moves a lot, the gap comes from the market, not from who the people are.")
        cols = st.columns(len(c7))
        for col, (_, r) in zip(cols, c7.iterrows()):
            col.metric(r["target"], f"{r['gap_MENA_minus_India_pts']:+.1f} pts", "MENA minus India", delta_color="off")
            col.write(f"People: **{r['due_to_people_pts']:+.1f}** pts · Market: **{r['due_to_market_pts']:+.1f}** pts")
            col.caption(f"Indian adults under MENA conditions: {pct(r['India_people_in_MENA_market'])}; "
                        f"MENA adults under India’s: {pct(r['MENA_people_in_India_market'])}")
    c8 = read_csv(str(IMO) if IMO else None, "C8_same_profile.csv")
    if c8 is not None:
        st.markdown("#### Same person, different market")
        show = c8.rename(columns={"profile": "Profile", "A_India": "Shops online · India", "A_MENA": "Shops online · MENA",
                                  "B_India": "Cash only · India", "B_MENA": "Cash only · MENA", "C_India": "No account · India", "C_MENA": "No account · MENA"})
        st.dataframe(show.style.format({c: "{:.0%}" for c in show.columns if c != "Profile"}), hide_index=True, **WIDE)

# ============================================================================== 3. SHOPPER TYPES
with tabs[2]:
    st.subheader("Four shopper types and how each pays")
    seg = read_json(str(OUT / "models") if OUT else None, "segments.json")
    mix = read_csv(str(OUT) if OUT else None, "step8b_types_payment_mix.csv")
    if need(mix, "step8b_types_payment_mix.csv"):
        scope = st.radio("Scope", ["All economies", "MENA", "India"], horizontal=True, index=1)
        m = mix[mix["scope"] == scope].copy()
        m["Type"] = m["type"].map(lambda t: f"{t}. {TYPE_NAMES.get(t, '')}")
        cols = st.columns(4)
        for col, (_, r) in zip(cols, m.iterrows()):
            col.markdown(f"**{r['Type']}**")
            col.metric("Share of adults", pct(r["share_of_adults"]))
            if seg:
                col.caption("More common than average: " + seg["descriptions"].get(str(int(r["type"])), ""))
            if not r["reliable"]:
                col.caption("⚠️ Fewer than 100 shoppers: cash share not reliable")
        long = m.melt(id_vars=["Type"], value_vars=GROUPS, var_name="Payment group", value_name="Share")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            y=alt.Y("Type:N", title=None, axis=alt.Axis(labelLimit=300)), x=alt.X("Share:Q", stack="normalize", axis=alt.Axis(format="%"), title=f"Share of adults ({scope})"),
            color=alt.Color("Payment group:N", scale=alt.Scale(domain=GROUPS, range=GROUP_COLOURS), sort=GROUPS,
                            legend=alt.Legend(orient="bottom", columns=2, labelLimit=320, title=None)),
            order=alt.Order("order:Q"), tooltip=["Type", "Payment group", alt.Tooltip("Share:Q", format=".0%")],
        ).transform_calculate(order=f"indexof({json.dumps(GROUPS)}, datum['Payment group'])").properties(height=260), **WIDE)

    by = read_csv(str(OUT) if OUT else None, "step8b_types_by_MENA_economy.csv")
    if by is not None:
        with st.expander("Types in each MENA market"):
            by["economy"] = by["economy"].map(short_name)
            st.dataframe(by.style.format({c: "{:.0%}" for c in by.columns if c != "economy"}), hide_index=True, **WIDE)

    cv = read_csv(str(OUT) if OUT else None, "step8b_company_view.csv")
    if need(cv, "step8b_company_view.csv"):
        st.markdown("#### Where do your customers fall?")
        st.caption("Enter your customer mix by what a firm usually knows: age group, gender and urban or rural. "
                   "The tool applies the survey results for each of the 16 combinations.")
        sc = st.selectbox("Market for the survey results", ["MENA", "India", "All economies"], key="cv_scope")
        a = st.columns(4)
        ages = ["15-24", "25-34", "35-54", "55+"]
        defaults = [30, 35, 28, 7]
        aw = [a[i].number_input(f"Age {g} (%)", 0, 100, defaults[i], key=f"age{i}") for i, g in enumerate(ages)]
        g1, g2 = st.columns(2)
        fem = g1.slider("Women among your customers (%)", 0, 100, 40)
        urb = g2.slider("Urban customers (%)", 0, 100, 75)
        tot = sum(aw)
        if tot == 0:
            st.error("Age shares cannot all be zero.")
        else:
            c = cv[cv["scope"] == sc].copy()
            age_w = dict(zip(ages, [x / tot for x in aw]))
            c["w"] = c["age_group"].map(age_w) * np.where(c["gender"] == "Female", fem / 100, 1 - fem / 100) * \
                np.where(c["area"] == "Urban", urb / 100, 1 - urb / 100)
            yours = {g: (c["w"] * c[g]).sum() / c["w"].sum() for g in GROUPS}
            avg = {g: (c["share_of_adults"] * c[g]).sum() / c["share_of_adults"].sum() for g in GROUPS}
            cash_y = yours[GROUPS[1]] / (yours[GROUPS[0]] + yours[GROUPS[1]])
            cash_a = avg[GROUPS[1]] / (avg[GROUPS[0]] + avg[GROUPS[1]])
            r1, r2 = st.columns(2)
            r1.metric("Online shoppers like yours who pay only cash", pct(cash_y), f"{100 * (cash_y - cash_a):+.0f} pts vs market average", delta_color="inverse")
            r2.metric("Adults like yours with no account", pct(yours["No account"]), f"{100 * (yours['No account'] - avg['No account']):+.0f} pts vs market average", delta_color="inverse")
            weak = c[(c["w"] > 0.02) & (~c["reliable"])]
            if len(weak):
                st.caption(f"⚠️ {len(weak)} of your larger customer cells have fewer than 100 shoppers in the survey; read the cash share with care.")

# ============================================================================== 4. SHOPPER PROFILE
with tabs[3]:
    st.subheader("How is a customer segment likely to behave?")
    st.caption("A profile stands for a group of similar adults. The chances are shares of that group, corrected to real-world rates "
               "and to each market’s observed level. Never use them to judge, refuse or price one person.")
    meta = read_json(str(OUT / "models") if OUT else None, "meta.json")
    offsets = read_json(str(OUT / "models") if OUT else None, "market_offsets.json")
    seg = read_json(str(OUT / "models") if OUT else None, "segments.json")
    f1, f2, f3 = st.columns(3)
    market = f1.selectbox("Market", list(MARKET_SETTINGS), index=1)
    age = f1.slider("Age", 15, 80, 28)
    female = f1.radio("Gender", ["Female", "Male"], horizontal=True) == "Female"
    educ = f2.selectbox("Education", ["Primary or less", "Secondary", "Tertiary"], index=1)
    inc = f2.selectbox("Income fifth within the market", ["1 (poorest)", "2", "3", "4", "5 (richest)"], index=2)
    work = f2.radio("In the workforce", ["Yes", "No"], horizontal=True) == "Yes"
    urban = f3.radio("Area", ["Urban", "Rural"], horizontal=True) == "Urban"
    phone = f3.checkbox("Owns a mobile phone", True)
    internet = f3.checkbox("Uses the internet", True)
    row = {"age": age, "female01": float(female), "employed": float(work), "urban": float(urban), "has_phone": float(phone),
           "internet": float(internet), "educ_cat": {"Primary or less": "primary", "Secondary": "secondary", "Tertiary": "tertiary"}[educ],
           "inc_cat": ["q1_poorest", "q2", "q3", "q4", "q5_richest"][int(inc[0]) - 1]}
    connected = phone or internet

    if seg:
        cats = {"age_group": "15-24" if age <= 24 else "25-34" if age <= 34 else "35-54" if age <= 54 else "55+",
                "gender": "Female" if female else "Male", "education": educ,
                "income": {"1": "Poorest 40%", "2": "Poorest 40%", "3": "Middle 40%", "4": "Middle 40%", "5": "Richest 20%"}[inc[0]],
                "work": "In workforce" if work else "Out of workforce", "area": "Urban" if urban else "Rural",
                "connectivity": "Internet user" if internet else "Phone, no internet" if phone else "Not connected"}
        t, dist, good = assign_type(seg, cats)
        msg = f"**Shopper type {t}: {TYPE_NAMES.get(t, '')}** ({seg['descriptions'].get(str(t), '')})"
        (st.success if good else st.warning)(msg + ("" if good else " · This profile is far from every type centre, so the type fits it only loosely."))

    models, err = load_models(str(OUT) if OUT else None)
    if meta is None:
        st.warning("models/meta.json not found.")
    elif models is None:
        st.error("The saved models could not be loaded, so the chances below are unavailable. The usual cause is a different "
                 "scikit-learn or XGBoost version from the one in Colab. Install the Colab versions (see README).\n\n" f"Details: {err}")
    else:
        p = predict_profile(models, meta, offsets, row, market)
        k = st.columns(3)
        labels = {"A": ("Shops online", "adults with an account, card or mobile money"),
                  "B": ("Pays only cash on delivery", "online shoppers"),
                  "C": ("Has no account", "adults with a phone or internet")}
        for col, key in zip(k, "ABC"):
            name, base = labels[key]
            if key == "C" and not connected:
                col.metric(name, "n/a")
                col.caption("Model C covers connected adults only.")
                continue
            avg = meta["models"][key]["average_rate"]
            col.metric(name, pct(p[key]), f"{100 * (p[key] - avg):+.0f} pts vs all surveyed", delta_color="off")
            col.caption(f"Among {base}. Model {key}: {meta['models'][key]['algorithm']}.")
        st.caption("Model B (pays only cash) is the weakest model (AUC 0.68): use it to compare groups, and a firm’s own order data to find cash payers.")

# ============================================================================== 5. WHAT-IF SIMULATOR
with tabs[4]:
    st.subheader("Is a prepaid incentive worth it?")
    fm = focus_markets()
    if need(fm, "step8_economy_indicators.csv"):
        a, b = st.columns([1, 1])
        with a:
            mk = st.selectbox("Market (sets the cash-only share from the survey)", fm["name"].tolist(),
                              index=fm["name"].tolist().index("Jordan") if "Jordan" in fm["name"].tolist() else 0)
            cash_share = float(fm.loc[fm["name"] == mk, "cash_only_rate"].iloc[0])
            override = st.checkbox("Use my own cash-on-delivery share instead")
            if override:
                cash_share = st.slider("Share of orders paid only in cash (%)", 0, 100, int(round(100 * cash_share))) / 100
            orders = st.number_input("Orders per month", 1_000, 10_000_000, 100_000, step=10_000)
            switch = st.slider("Share of cash orders that switch for the incentive (%)", 0, 60, 15) / 100
            incentive = st.number_input("Incentive per switched order (AED)", 0.0, 100.0, 3.0, step=0.5)
        with b:
            handling = st.number_input("Cash handling cost per cash order (AED)", 0.0, 100.0, 6.0, step=0.5)
            refusal = st.slider("Cash orders refused at the door (%)", 0, 40, 10) / 100
            loss = st.number_input("Loss per refused order: delivery and margin (AED)", 0.0, 500.0, 20.0, step=1.0)
        cash_orders = orders * cash_share
        moved = cash_orders * switch
        value_per = handling + refusal * loss
        net = moved * (value_per - incentive)
        cost_now = cash_orders * value_per
        k = st.columns(4)
        k[0].metric("Cash orders per month", f"{cash_orders:,.0f}", f"{pct(cash_share)} of orders", delta_color="off")
        k[1].metric("Orders moved to prepaid", f"{moved:,.0f}")
        k[2].metric("Value per order moved", f"AED {value_per:,.2f}")
        k[3].metric("Net value per month", f"AED {net:,.0f}", "pays off" if net > 0 else "costs more than it saves", delta_color="normal" if net > 0 else "inverse")
        st.write(f"Cash on delivery costs about **AED {cost_now:,.0f} a month** today. The incentive pays off while it stays below "
                 f"**AED {value_per:,.2f}** per order (handling cost + refusal rate × loss).")
        grid = pd.DataFrame({"switch": np.arange(0, 0.61, 0.01)})
        grid["net"] = cash_orders * grid["switch"] * (value_per - incentive)
        st.altair_chart(alt.Chart(grid).mark_line(color=BLUE, strokeWidth=3).encode(
            x=alt.X("switch:Q", axis=alt.Axis(format="%"), title="Share of cash orders that switch"),
            y=alt.Y("net:Q", title="Net value per month (AED)"),
            tooltip=[alt.Tooltip("switch:Q", format=".0%"), alt.Tooltip("net:Q", format=",.0f")]).properties(height=260)
            + alt.Chart(pd.DataFrame({"switch": [switch]})).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(x="switch:Q"),
            **WIDE)
        r = fm[fm["name"] == mk].iloc[0]
        if r["lever"] == "wallets":
            st.info(f"In {mk}, {pct(r['connected_unbanked_share'])} of adults are connected but have no account "
                    f"({r['connected_unbanked_n'] / 1e6:.1f} m people). A discount cannot reach them: a wallet or cash top-up partner can.")
        st.caption("Only the cash-only share comes from the survey. Order volume, costs, switch rate and incentive are the firm’s own "
                   "assumptions; the defaults match the example in the report (15% switch, AED 3, AED 6, 10% × AED 20). "
                   "The result is a scenario, not a forecast.")

# ============================================================================== 6. RESPONSIBLE USE
with tabs[5]:
    st.subheader("Can the results be trusted, and how should they be used?")
    res = read_csv(str(OUT) if OUT else None, "step4_model_results.csv")
    meta = read_json(str(OUT / "models") if OUT else None, "meta.json")
    if need(res, "step4_model_results.csv"):
        best = {k: v["algorithm"] for k, v in (meta or {}).get("models", {}).items()}
        res["best"] = [best.get(m) == a for m, a in zip(res["model"], res["algorithm"])]
        show = res[["model", "outcome", "algorithm", "ROC_AUC", "AUC_CI_low", "AUC_CI_high", "PR_AUC", "Brier", "Mean_predicted", "Observed_rate", "best"]]
        st.markdown("**Model accuracy on the test data** (weighted; 95% bootstrap intervals; target AUC 0.70)")
        st.dataframe(show.rename(columns={"model": "Model", "outcome": "Outcome", "algorithm": "Algorithm", "ROC_AUC": "ROC-AUC", "AUC_CI_low": "CI low",
                                          "AUC_CI_high": "CI high", "PR_AUC": "PR-AUC", "Mean_predicted": "Predicted rate", "Observed_rate": "Observed rate", "best": "Used in tool"}).style.format(
            {"ROC-AUC": "{:.3f}", "CI low": "{:.3f}", "CI high": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.3f}", "Predicted rate": "{:.1%}", "Observed rate": "{:.1%}"}),
            hide_index=True, **WIDE)
    tr = read_csv(str(OUT) if OUT else None, "step5_transfer_and_MENA.csv")
    if tr is not None:
        st.markdown("**Markets the model never saw**")
        st.dataframe(tr[["model", "algorithm", "held_out_economies_AUC_mean", "train_nonMENA_test_MENA_AUC", "MENA_in_test_AUC"]].rename(columns={
            "model": "Model", "algorithm": "Algorithm", "held_out_economies_AUC_mean": "Whole economies held out (mean AUC)",
            "train_nonMENA_test_MENA_AUC": "Trained without MENA, tested on MENA", "MENA_in_test_AUC": "MENA cases in test set"}).style.format(
            {c: "{:.3f}" for c in ["Whole economies held out (mean AUC)", "Trained without MENA, tested on MENA", "MENA cases in test set"]}),
            hide_index=True, **WIDE)
    fa = read_csv(str(OUT) if OUT else None, "step7_fairness.csv")
    if fa is not None:
        st.markdown("**Fairness: accuracy gap between groups** (rule: gap of 0.05 AUC or less)")
        fa["Group"] = fa["group"].map({"female01": "Gender", "age_band": "Age band", "inc_cat": "Income fifth"}).fillna(fa["group"])
        st.dataframe(fa[["model", "Group", "gap", "meets_0.05_rule", "AUC_by_group"]].rename(columns={
            "model": "Model", "gap": "Largest gap", "meets_0.05_rule": "Meets rule", "AUC_by_group": "AUC by group"}).style.format({"Largest gap": "{:.3f}"}),
            hide_index=True, **WIDE)
    hy = read_csv(str(OUT) if OUT else None, "step6_hypotheses.csv")
    if hy is not None:
        with st.expander("Hypothesis tests (weighted logistic regression, errors clustered by economy)"):
            st.dataframe(hy.style.format({"odds_ratio": "{:.2f}", "CI_low": "{:.2f}", "CI_high": "{:.2f}"}), hide_index=True, **WIDE)
    st.markdown("""
**Rules for use**
- Results describe **groups of adults**, never individuals. Do not use them to refuse service, set prices or judge a person.
- **Cash on delivery stays available** in every scenario; onboarding to digital payment is offered, never forced.
- Model B (pays only cash) is below the 0.70 target: payment mix in this tool comes from **weighted survey shares**, not from Model B.
- Findings are **associations, not causes**, from one 2024 survey. Refresh yearly and replace survey averages with the firm’s own order data.
- Markets with fewer than 100 payment answers (Egypt, Lebanon, Morocco) are **indicative only**.
""")
    card = Path(OUT) / "model_card.md" if OUT else None
    if card and card.exists():
        with st.expander("Model card"):
            st.markdown(card.read_text())
