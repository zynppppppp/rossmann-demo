from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rossmann Sales Forecast", page_icon="📈", layout="wide")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rossmann_outputs"
TEAL, AMBER, NAVY = "#1b8f8f", "#e0952f", "#6c7a96"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1150px;}
      h1 {font-size: 2rem !important; margin-bottom: 0;}
      [data-testid="stMetric"] {background: rgba(128,140,170,.10); border: 1px solid rgba(128,140,170,.25);
                                border-radius: 12px; padding: 14px 18px;}
      [data-testid="stMetricLabel"] p {font-size: .82rem; opacity: .75;}
      [data-testid="stMetricValue"] {font-size: 1.7rem;}
      .note {font-size: .85rem; opacity: .7;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- data and model ----------
@st.cache_resource
def load_model():
    return joblib.load(OUT / "final_model.joblib")


@st.cache_data
def load_data():
    test = pd.read_csv(ROOT / "test.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
    stores = pd.read_csv(ROOT / "store.csv")
    forecast = pd.read_csv(OUT / "17_test_forecast_details.csv", parse_dates=["Date"])
    return test, stores, forecast


try:
    saved = load_model()
    test, stores, forecast = load_data()
except Exception as exc:
    st.error(f"Could not load project files: {exc}")
    st.stop()

bundle = saved["bundle"]


def predict(rows):
    prep = bundle["prep"]
    x = pd.DataFrame(index=rows.index)
    for c in prep["cols"]:
        if c in prep["maps"]:
            s = rows[c].astype("string").fillna("Unknown").astype(str)
            x[c] = s if bundle["name"] == "CatBoost" else s.map(prep["maps"][c]).fillna(-1).astype(np.int32)
        else:
            x[c] = (pd.to_numeric(rows[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                    .fillna(prep["medians"][c]).astype(np.float32))
    p = np.maximum(bundle["model"].predict(x), 0)
    p[rows.Open.to_numpy() == 0] = 0
    return p


def scenario_row(store_id, date):
    row = test.loc[test.Store.eq(store_id) & test.Date.eq(date)].merge(stores, on="Store", validate="many_to_one")
    d = row.Date.dt
    row["Year"], row["Month"], row["Day"] = d.year, d.month, d.day
    row["WeekOfYear"] = d.isocalendar().week.astype(int)
    row["Quarter"] = d.quarter
    row["IsWeekend"] = d.dayofweek.ge(5).astype(int)
    row["Open"] = row.Open.fillna(1).astype(int)
    hist = saved["history"]
    actual = hist.loc[hist.Store.eq(store_id) & hist.Date.lt(date), ["Date", "Sales"]]
    prev = (forecast.loc[forecast.Store.eq(store_id) & forecast.Date.lt(date), ["Date", "PredictedSales"]]
            .rename(columns={"PredictedSales": "Sales"}))
    h = pd.concat([actual, prev]).set_index("Date").Sales
    h = h.reindex(pd.date_range(date - pd.Timedelta(days=28), date - pd.Timedelta(days=1)))
    for k in [1, 7, 14]:
        row[f"Sales_Lag_{k}"] = h.iloc[-k]
    for k in [7, 14, 28]:
        row[f"Sales_Rolling_{k}"] = h.iloc[-k:].mean()
    return row


@st.cache_data(show_spinner="Running promotion scenarios...")
def promo_scenarios(store_id):
    """With and without promotion predictions for every open day of one store."""
    dates = forecast.loc[forecast.Store.eq(store_id) & forecast.Open.eq(1), "Date"].sort_values()
    if dates.empty:
        return pd.DataFrame()
    rows = pd.concat([scenario_row(store_id, d) for d in dates], ignore_index=True)
    out = pd.DataFrame({
        "Date": rows.Date,
        "Without promotion": predict(rows.assign(Promo=0)),
        "With promotion": predict(rows.assign(Promo=1)),
    })
    out["Weekday"] = out.Date.dt.day_name()
    out["Mon-Fri"] = out.Date.dt.dayofweek.lt(5)
    return out


def fmt(x):
    return f"{x:,.0f}"


# ---------- header and navigation ----------
st.title("Rossmann Sales Forecast")
st.caption("48-day daily sales forecast per store and a promotion what-if tool")

page = st.sidebar.radio("Page", ["Forecast", "Promotion what-if", "Model performance", "Business insights"], label_visibility="collapsed")
store_ids = sorted(forecast.Store.unique())
if page in ["Forecast", "Promotion what-if"]:
    sid = st.sidebar.selectbox("Store", store_ids, index=0)
    stype = stores.loc[stores.Store.eq(sid), "StoreType"].iloc[0]
    st.sidebar.markdown(f"<span class='note'>Store type {stype} · {len(store_ids)} stores in the test period</span>",
                        unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown(f"<span class='note'>Model: {saved['winner']}</span>", unsafe_allow_html=True)

# ---------- page 1: forecast ----------
if page == "Forecast":
    sf = forecast.loc[forecast.Store.eq(sid)].sort_values("Date").copy()
    op = sf[sf.Open.eq(1)]
    if op.empty:
        st.warning("This store has no open days in the test period.")
        st.stop()
    peak = op.loc[op.PredictedSales.idxmax()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast total", fmt(sf.PredictedSales.sum()))
    c2.metric("Average per open day", fmt(op.PredictedSales.mean()))
    c3.metric("Open days", f"{len(op)} of {len(sf)}")
    c4.metric("Best day", f"{peak.Date:%a %b %d}", f"{fmt(peak.PredictedSales)}", delta_color="off")

    sf["Day"] = sf.Date.dt.strftime("%a %b %d")
    base = alt.Chart(sf).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=8)),
        y=alt.Y("PredictedSales:Q", title="Predicted sales", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("Day:N", title="Date"), alt.Tooltip("PredictedSales:Q", title="Sales", format=",.0f")],
    )
    chart = (base.mark_area(color=TEAL, opacity=0.15, line={"color": TEAL, "strokeWidth": 2.4}, interpolate="monotone")
             + base.mark_circle(color=TEAL, size=38)).properties(height=360)
    st.altair_chart(chart, use_container_width=True)
    st.markdown("<span class='note'>Closed days are forecast at 0. Forecast is recursive: each day uses the earlier "
                "forecasts as history. Actual sales for this period are not public.</span>", unsafe_allow_html=True)

    with st.expander("Daily numbers"):
        table = sf.assign(Weekday=sf.Date.dt.day_name(), Status=np.where(sf.Open.eq(1), "Open", "Closed"))
        st.dataframe(
            table[["Date", "Weekday", "Status", "PredictedSales"]].rename(columns={"PredictedSales": "Predicted sales"}),
            hide_index=True, use_container_width=True,
            column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                           "Predicted sales": st.column_config.NumberColumn(format="%d")},
        )

# ---------- page 2: promotion what-if ----------
elif page == "Promotion what-if":
    if bundle is None:
        st.error("No trained ML model in the saved bundle.")
        st.stop()
    sc = promo_scenarios(sid)
    if sc.empty:
        st.warning("This store has no open days in the test period.")
        st.stop()
    sc["Weekday"] = pd.Categorical(sc.Weekday)

    wk = sc[sc["Mon-Fri"]]
    options = (wk if len(wk) else sc).Date.dt.strftime("%Y-%m-%d (%a)").tolist()
    choice = st.selectbox("Pick a day", options)
    r = sc.loc[sc.Date.eq(pd.Timestamp(choice[:10]))].iloc[0]
    a, b = float(r["Without promotion"]), float(r["With promotion"])
    lift = (b / a - 1) * 100 if a > 0 else np.nan

    m1, m2, m3 = st.columns(3)
    m1.metric("Without promotion", fmt(a))
    m2.metric("With promotion", fmt(b))
    m3.metric("Difference", f"{lift:+.1f}%", f"{b - a:+,.0f} sales")

    left, right = st.columns([1, 2])
    with left:
        bars = pd.DataFrame({"Scenario": ["Without promotion", "With promotion"], "Sales": [a, b]})
        bchart = alt.Chart(bars).encode(
            x=alt.X("Scenario:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Sales:Q", title=None),
            color=alt.Color("Scenario:N", legend=None, scale=alt.Scale(domain=["Without promotion", "With promotion"], range=[NAVY, TEAL])),
        )
        st.altair_chart((bchart.mark_bar(size=54, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                         + bchart.mark_text(dy=-8, fontWeight="bold").encode(text=alt.Text("Sales:Q", format=",.0f"))
                         ).properties(height=320), use_container_width=True)
    with right:
        long = sc.melt(["Date"], ["Without promotion", "With promotion"], "Scenario", "Sales")
        lchart = alt.Chart(long).mark_line(strokeWidth=2.2, point=True).encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %d")),
            y=alt.Y("Sales:Q", title=None),
            color=alt.Color("Scenario:N", scale=alt.Scale(domain=["Without promotion", "With promotion"], range=[NAVY, TEAL]), legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T", format="%a %b %d"), "Scenario:N", alt.Tooltip("Sales:Q", format=",.0f")],
        ).properties(height=320)
        st.altair_chart(lchart, use_container_width=True)

    if len(wk):
        avg = (wk["With promotion"].sum() / wk["Without promotion"].sum() - 1) * 100
        st.info(f"Across all {len(wk)} open Mon-Fri days of this store the model predicts about {avg:+.0f}% sales with a promotion.")
    st.markdown(
        "<span class='note'>Each day is a single-day scenario: only the promotion flag changes, while earlier sales "
        "and forecasts stay fixed. Earlier values may already reflect previous promotions. This is a model scenario, not a "
        "causal estimate.</span>", unsafe_allow_html=True)

# ---------- page 3: model performance ----------
elif page == "Model performance":
    m = pd.read_csv(OUT / "06_model_metrics.csv")
    m["Model"] = m.Model.replace({"CatBoost baseline": "CatBoost (no history)", "Seasonal Naive": "Seasonal naive"})
    rec = m[m.Mode.eq("Recursive")].set_index("Model")
    one = m[m.Mode.eq("One-step")].set_index("Model")
    order = rec.sort_values("RMSE").index.tolist()
    best = order[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best model", best)
    k2.metric("RMSE", fmt(rec.loc[best, "RMSE"]))
    k3.metric("R²", f"{rec.loc[best, 'R2']:.3f}")
    k4.metric("RMSPE", f"{rec.loc[best, 'RMSPE'] * 100:.1f}%")
    st.markdown("<span class='note'>Scores use the 42-day validation window (Jun 20 to Jul 31, 2015) with recursive "
                "forecasting, so no actual sales are fed in during the 42 days.</span>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Model comparison", "What drives sales", "Validation forecast"])
    with tab1:
        table = pd.DataFrame({
            "MAE": rec.MAE, "RMSE": rec.RMSE, "R²": rec.R2, "RMSPE %": rec.RMSPE * 100,
        }).loc[order].reset_index()
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "MAE": st.column_config.NumberColumn(format="%.0f"),
            "RMSE": st.column_config.NumberColumn(format="%.0f"),
            "R²": st.column_config.NumberColumn(format="%.3f"),
            "RMSPE %": st.column_config.NumberColumn(format="%.1f"),
        })
        cmp = pd.concat([
            pd.DataFrame({"Model": order, "RMSE": one.loc[order, "RMSE"].to_numpy(), "Mode": "One-step"}),
            pd.DataFrame({"Model": order, "RMSE": rec.loc[order, "RMSE"].to_numpy(), "Mode": "Recursive"}),
        ])
        st.altair_chart(alt.Chart(cmp).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Model:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Mode:N",
            y=alt.Y("RMSE:Q", title="RMSE (lower is better)"),
            color=alt.Color("Mode:N", scale=alt.Scale(range=[NAVY, TEAL]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Model:N", "Mode:N", alt.Tooltip("RMSE:Q", format=",.0f")],
        ).properties(height=320), use_container_width=True)
        st.markdown("<span class='note'>One-step uses observed previous sales. Recursive uses earlier predictions during the "
                    "42-day validation window and better represents multi-day forecasting. Its error may differ by model.</span>", unsafe_allow_html=True)
    with tab2:
        if (OUT / "16_shap_one_step.png").exists():
            st.image(str(OUT / "16_shap_one_step.png"), caption="SHAP feature impact (one-step model)")
        else:
            st.info("16_shap_one_step.png was not found in rossmann_outputs.")
    with tab3:
        if (OUT / "13_daily_forecast.png").exists():
            st.image(str(OUT / "13_daily_forecast.png"), caption="Total daily sales: actual vs forecast")
        else:
            st.info("13_daily_forecast.png was not found in rossmann_outputs.")


# ---------- page 4: business insights ----------
else:
    st.subheader("Business Insights")
    st.caption("Promotion and customer behavior | Historical analysis and validation scenarios")
    required = ["21_matched_promotion_summary.csv", "20_sales_decomposition.csv",
                "22_promotion_scenario_weekday.csv", "23_promotion_scenario_store_type.csv",
                "24_final_promotion_findings.csv"]
    missing = [name for name in required if not (OUT / name).exists()]
    if missing:
        st.warning("Missing analysis files: " + ", ".join(missing))
        st.stop()
    matched, decomposition, weekday, types, findings = [pd.read_csv(OUT / name) for name in required]
    lookup = matched.set_index("Metric")
    cols = st.columns(3)
    for col, key, label in zip(cols, ["Sales", "Customers", "SalesPerCustomer"],
                               ["Matched sales difference", "Matched customer difference", "Matched sales per customer"]):
        r = lookup.loc[key]
        col.metric(label, f"{r['StoreMedianChange_%']:+.2f}%")
        col.caption(f"95% CI: {r.CI95_low:.2f}% to {r.CI95_high:.2f}%")
    st.caption(f"{int(lookup.loc['Sales', 'Stores']):,} stores · {int(lookup.loc['Sales', 'MatchedGroups']):,} matched groups · Store-level bootstrap intervals")
    st.caption("Matched by store, year, month and weekday. Open weekdays only. Observational associations, not causal effects.")
    t1, t2, t3 = st.tabs(["Customer behavior", "Promotion scenarios", "Summary"])
    with t1:
        st.subheader("What accounts for the observed sales difference?")
        chart = alt.Chart(decomposition).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Component:N", title=None, sort=None),
            x=alt.X("ShareOfIncrease_%:Q", title="Share of log sales difference (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Component:N", legend=None, scale=alt.Scale(range=[TEAL, NAVY])),
            tooltip=["Component:N", alt.Tooltip("ShareOfIncrease_%:Q", format=".2f")])
        st.altair_chart(chart.properties(height=150), use_container_width=True)
        st.caption("Logarithmic decomposition using total sales divided by total customers; not a causal attribution.")
        st.dataframe(decomposition[["Component", "ShareOfIncrease_%"]].round(2), hide_index=True, use_container_width=True)
    with t2:
        def scenario_chart(data, category, order):
            long = data.melt(id_vars=[category, "Observations"], value_vars=["With lags (%)", "Without lags (%)"], var_name="Model", value_name="Difference")
            return alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X(f"{category}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N", y=alt.Y("Difference:Q", title="Predicted sales difference (%)"),
                color=alt.Color("Model:N", scale=alt.Scale(domain=["With lags (%)", "Without lags (%)"], range=[TEAL, NAVY]), legend=alt.Legend(title=None, orient="top")),
                tooltip=[f"{category}:N", "Model:N", alt.Tooltip("Difference:Q", format=".2f"), "Observations:Q"]).properties(height=260)
        st.subheader("By weekday")
        st.altair_chart(scenario_chart(weekday, "DayOfWeek", ["Mon", "Tue", "Wed", "Thu", "Fri"]), use_container_width=True)
        st.subheader("By store type")
        types["StoreType"] = types.StoreType.str.upper()
        st.altair_chart(scenario_chart(types, "StoreType", ["A", "B", "C", "D"]), use_container_width=True)
        st.caption("Validation-period model scenarios. Store types are anonymized categories; their commercial definitions are unknown. Type B has relatively few observations.")
    with t3:
        st.subheader("Promotion findings across methods")
        st.dataframe(findings.round(2), hide_index=True, use_container_width=True)
        st.caption("Observed averages, matched store medians and model-based scenario differences are distinct quantities and should not be interpreted as causal estimates.")
