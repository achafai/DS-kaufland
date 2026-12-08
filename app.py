"""
Kaufland CZ – dashboard

Views
  1. Cluster explorer      (Week 2) – reads ./cluster_outputs  written by week_2.ipynb
  2. Forecast performance  (Week 3) – reads ./forecast_outputs written by week_3.ipynb
  3. Store-article forecasts (Week 4) – reads ./forecast_outputs written by week_4.ipynb
  4. Live forecast          (Week 5) – loads the saved models from ./deploy and predicts on demand
  5. Drift & retraining     (Week 5) – drift alerts, retraining recommendation, crisis mitigation

Run with:  streamlit run app.py
"""
import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / "cluster_outputs"
PALETTE = px.colors.qualitative.D3          # one fixed colour per cluster id
ALL = "All clusters"

LEVELS = {"Article": "article", "Store": "store"}
ALGOS = {"K-Means": ("kmeans_cluster", "kmeans_label", "kmeans"),
         "Hierarchical": ("hier_cluster", "hier_label", "hierarchical")}
FEATURE_NAMES = {
    "log_avg_sales": "Sales level (log)", "cv_daily": "Demand volatility (CV)",
    "seasonality_strength": "Seasonality strength", "summer_winter_ratio": "Summer vs. winter (log ratio)",
    "weekend_ratio": "Weekend / weekday ratio", "promo_share": "Share of promo days",
    "promo_uplift": "Promo uplift (log)", "trend_growth": "Yearly trend", "log_avg_price": "Price level (log)",
    "store_coverage": "Store coverage", "price_index": "Price index", "assortment_share": "Assortment breadth",
    "log_sales_area": "Sales area (log)", "log_residents": "Residents (log)",
}

st.set_page_config(page_title="Kaufland CZ – Demand Analytics", page_icon="🥬", layout="wide")


# ---------------------------------------------------------------- data loading (cached)
@st.cache_data
def load_level(level_key):
    return pd.read_parquet(DATA_DIR / f"clusters_{level_key}.parquet")


@st.cache_data
def load_seasonality(level_key):
    return pd.read_parquet(DATA_DIR / f"seasonality_{level_key}.parquet")


@st.cache_data
def load_store_article():
    return pd.read_parquet(DATA_DIR / "store_article_summary.parquet")


@st.cache_data
def load_metrics():
    return json.loads((DATA_DIR / "cluster_metrics.json").read_text())


def color_for(cluster_id):
    return PALETTE[int(cluster_id) % len(PALETTE)]



def render_clusters():
    if not (DATA_DIR / "cluster_metrics.json").exists():
        st.error(f"No clustered data found in `{DATA_DIR}`. Run `week_2.ipynb` first (Part 4 exports the files).")
        st.stop()

    metrics = load_metrics()

    # ---------------------------------------------------------------- sidebar controls
    level_name = st.sidebar.radio("Aggregation level", list(LEVELS), horizontal=True,
                                  help="Article: 1 point per article. Store: 1 point per store.")
    algo_name = st.sidebar.radio("Clustering algorithm", list(ALGOS), horizontal=True,
                                 help="K-Means (baseline) or hierarchical clustering.")
    level_key = LEVELS[level_name]
    cluster_col, label_col, algo_key = ALGOS[algo_name]

    df = load_level(level_key)
    features = metrics[level_key]["features"]
    cluster_names = df.drop_duplicates(cluster_col).set_index(cluster_col)[label_col].to_dict()
    all_clusters = sorted(cluster_names)

    st.sidebar.markdown("---")
    shown = st.sidebar.multiselect("Clusters to display (hide the others)", all_clusters, default=all_clusters,
                                   format_func=lambda c: cluster_names[c])
    if not shown:
        st.warning("Select at least one cluster in the sidebar.")
        st.stop()
    focus = st.sidebar.selectbox("Highlight / inspect one cluster", [ALL] + shown,
                                 format_func=lambda c: c if c == ALL else cluster_names[c],
                                 help="Greys out the other clusters and shows this cluster's profile below.")
    show_names = st.sidebar.checkbox(f"Show {level_name.lower()} names on the plot", value=(level_key == "article"))

    # ---------------------------------------------------------------- header + model info
    st.title(f"{level_name} clusters – {algo_name}")
    st.caption("Kaufland Czech Republic · fruit & vegetable demand · clusters are built from sales dynamics "
               "(volatility, seasonality, weekend effect, promotions, trend, …), not from volume alone.")

    m = metrics[level_key][algo_key]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters (k)", m["k"])
    c2.metric("Silhouette score", f"{m['silhouette']:.2f}", help="Cluster quality, -1 to 1 (higher is better).")
    c3.metric(f"{level_name}s clustered", len(df))
    c4.metric("Agreement K-Means vs. hierarchical (ARI)", f"{metrics[level_key]['ari']:.2f}",
              help="1 = both algorithms found the same groups.")
    if algo_key == "hierarchical":
        st.caption(f"Hierarchical clustering with **{m['linkage']}** linkage (cophenetic correlation {m['cophenetic']:.2f}).")

    # ---------------------------------------------------------------- interactive cluster map
    def make_scatter():
        var = metrics[level_key]["pca_explained"]
        fig = go.Figure()
        for c in shown:
            sub = df[df[cluster_col] == c]
            dim = focus != ALL and c != focus
            fig.add_trace(go.Scatter(
                x=sub["PC1"], y=sub["PC2"], name=cluster_names[c],
                mode="markers+text" if show_names else "markers",
                text=sub["NAME"] if show_names else None, textposition="top center", textfont=dict(size=10),
                marker=dict(size=9 if dim else 15, color="lightgrey" if dim else color_for(c),
                            opacity=0.4 if dim else 0.95, line=dict(width=1, color="white")),
                customdata=list(zip(sub["NAME"], sub[label_col], sub["avg_daily_sales"].round(1))),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Avg daily sales: %{customdata[2]}<extra></extra>"))
        fig.update_layout(template="plotly_white", height=560, margin=dict(t=30, b=10),
                          xaxis_title=f"PC1 ({var[0]:.0%} of variance)", yaxis_title=f"PC2 ({var[1]:.0%} of variance)",
                          legend=dict(orientation="h", y=-0.18, title_text=""))
        return fig


    st.subheader("Cluster map")
    st.caption("2D projection (PCA) of the clustering features. Closer points behave more alike. "
               "Click a legend entry to hide a cluster, hover for details.")
    st.plotly_chart(make_scatter())

    # ---------------------------------------------------------------- profile data
    view = df[df[cluster_col].isin(shown)]
    scale = df[features].std(ddof=0).replace(0, 1)
    z = (df[features] - df[features].mean()) / scale            # z-score of every feature over ALL entities
    z_view = z.loc[view.index]
    season = load_seasonality(level_key).merge(df[["ID", cluster_col]], on="ID")
    month_labels = {i: calendar.month_abbr[i] for i in range(1, 13)}

    st.subheader("Cluster profile")

    if focus == ALL:
        # ---- overview of all displayed clusters
        summary = (view.groupby(cluster_col).agg(Members=("ID", "size"), **{"Avg daily sales": ("avg_daily_sales", "mean")})
                   .reset_index())
        summary.insert(1, "Description", summary[cluster_col].map(cluster_names))
        summary = summary.drop(columns=cluster_col)

        left, right = st.columns([3, 2])
        with left:
            heat = z_view.groupby(view[cluster_col]).mean()
            heat.index = [cluster_names[i] for i in heat.index]
            heat.columns = [FEATURE_NAMES.get(f, f) for f in heat.columns]
            fig = px.imshow(heat, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto", text_auto=".1f")
            fig.update_layout(template="plotly_white", height=380, margin=dict(t=30, b=10),
                              coloraxis_colorbar_title="z-score", title="How each cluster differs from the average (std. deviations)")
            st.plotly_chart(fig)
        with right:
            s = season[season[cluster_col].isin(shown)].groupby([cluster_col, "MONTH"])["SEASONAL_INDEX"].mean().reset_index()
            fig = go.Figure()
            for c in shown:
                d = s[s[cluster_col] == c]
                fig.add_trace(go.Scatter(x=[month_labels[i] for i in d["MONTH"]], y=d["SEASONAL_INDEX"], name=cluster_names[c],
                                         mode="lines+markers", line=dict(color=color_for(c))))
            fig.update_layout(template="plotly_white", height=380, margin=dict(t=30, b=10), showlegend=False,
                              title="Seasonal index (1 = average month)", yaxis_title="Seasonal index")
            st.plotly_chart(fig)
        st.markdown("**Cluster summary** (avg daily sales = units per selling day, in each article's own unit: pieces or kg)")
        st.dataframe(summary.round(2), hide_index=True)
        export = view
    else:
        # ---- detailed profile of one cluster
        members = df[df[cluster_col] == focus]
        st.markdown(f"#### {cluster_names[focus]}")
        k1, k2, k3 = st.columns(3)
        k1.metric(f"{level_name}s in cluster", len(members), help=f"{len(members) / len(df):.0%} of all {level_name.lower()}s")
        k2.metric("Avg daily sales (units / selling day)", f"{members['avg_daily_sales'].mean():.1f}",
                  help="Average over the members; units are pieces or kg depending on the article.")
        k3.metric("Overall average", f"{df['avg_daily_sales'].mean():.1f}")

        left, right = st.columns(2)
        with left:
            zc = z.loc[members.index].mean().sort_values()
            fig = px.bar(x=zc.values, y=[FEATURE_NAMES.get(f, f) for f in zc.index], orientation="h",
                         color=zc.values, color_continuous_scale="RdBu_r", range_color=[-2, 2])
            fig.update_layout(template="plotly_white", height=380, margin=dict(t=40, b=10), coloraxis_showscale=False,
                              title="What makes this cluster different (std. deviations vs. average)",
                              xaxis_title="z-score", yaxis_title="")
            st.plotly_chart(fig)
        with right:
            s_c = season[season[cluster_col] == focus].groupby("MONTH")["SEASONAL_INDEX"].mean()
            s_all = season.groupby("MONTH")["SEASONAL_INDEX"].mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[month_labels[i] for i in s_all.index], y=s_all.values, name="All",
                                     line=dict(color="grey", dash="dash")))
            fig.add_trace(go.Scatter(x=[month_labels[i] for i in s_c.index], y=s_c.values, name="This cluster",
                                     mode="lines+markers", line=dict(color=color_for(focus), width=3)))
            fig.update_layout(template="plotly_white", height=380, margin=dict(t=40, b=10),
                              title="Seasonal index (1 = average month)", yaxis_title="Seasonal index")
            st.plotly_chart(fig)

        if level_key == "article":
            st.markdown("**Top articles in this cluster** (by total quantity, each in its own unit)")
            top = members.sort_values("total_qty", ascending=False)[["NAME", "CATEGORY", "UNIT", "avg_daily_sales", "total_qty"]]
        else:
            st.markdown("**Top articles sold in the stores of this cluster** (by total quantity, each in its own unit)")
            sa = load_store_article()
            top = (sa[sa["STORE_ID"].isin(members["ID"])]
                   .groupby(["NAME", "CATEGORY", "UNIT"], as_index=False)
                   .agg(avg_daily_sales=("avg_daily_sales", "mean"), total_qty=("total_qty", "sum"))
                   .sort_values("total_qty", ascending=False))
        st.dataframe(top.head(10).rename(columns={"NAME": "Article", "CATEGORY": "Category", "UNIT": "Unit",
                                                  "avg_daily_sales": "Avg daily sales", "total_qty": "Total quantity"}).round(1),
                     hide_index=True)
        export = members

    # ---------------------------------------------------------------- members table + download
    with st.expander(f"Show {level_name.lower()}s in the current selection ({len(export)})"):
        cols = ["ID", "NAME", label_col, "avg_daily_sales"] + features
        st.dataframe(export[cols].round(2), hide_index=True)

    st.sidebar.markdown("---")
    st.sidebar.download_button(
        "⬇️ Download selection (CSV)", data=export.to_csv(index=False).encode("utf-8"),
        file_name=f"{level_key}_{algo_key}_clusters.csv", mime="text/csv",
        help="Exports the clusters currently displayed, or only the highlighted cluster.")
    st.sidebar.caption(f"{len(export)} {level_name.lower()}s in the export")


# ================================================================ Week 3: forecast view
FORECAST_DIR = Path(__file__).parent / "forecast_outputs"
HORIZONS = (2, 7)
HORIZON_COLORS = {2: "#1f77b4", 7: "#ff7f0e"}


def wmape(y_true, y_pred):
    # Weighted MAPE = sum|A - F| / sum A
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else np.nan


def bias(y_true, y_pred):
    # BIAS = sum(F - A) / sum A; > 0 over-forecast (write-offs), < 0 under-forecast (lost sales)
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(y_pred - y_true) / denom) if denom > 0 else np.nan


@st.cache_data
def load_forecasts():
    return pd.read_parquet(FORECAST_DIR / "test_forecasts.parquet")


@st.cache_data
def load_forecast_meta():
    return json.loads((FORECAST_DIR / "forecast_meta.json").read_text())


def bias_text(b):
    if np.isnan(b):
        return "n/a"
    if abs(b) < 0.02:
        return "balanced (no systematic lean)"
    return f"over-forecast: risk of write-offs ({b:+.1%})" if b > 0 else f"under-forecast: risk of lost sales ({b:+.1%})"


def render_forecasts():
    if not (FORECAST_DIR / "test_forecasts.parquet").exists():
        st.error(f"No forecasts found in `{FORECAST_DIR}`. Run `week_3.ipynb` first (Part 5 exports the files).")
        st.stop()

    fc, meta = load_forecasts(), load_forecast_meta()
    models = meta["models"]                                   # key -> display name
    best = meta["best_model"]

    # ---------------- sidebar controls
    articles = meta["articles"]
    info = fc.drop_duplicates("LABEL").set_index("LABEL")
    article = st.sidebar.selectbox("Article", articles,
                                   format_func=lambda a: f"{a} – {info.loc[a, 'ARTICLE_NAME']}" if info.loc[a, "ARTICLE_NAME"] != a else a)
    model_keys = list(models)
    model = st.sidebar.selectbox("Forecast model", model_keys, index=model_keys.index(best), format_func=lambda k: models[k] + (" ★ best" if k == best else ""),
                                 help="Default: the best advanced model. Switch to compare with baselines or the other models.")
    dmin, dmax = pd.Timestamp(meta["test_start"]).date(), pd.Timestamp(meta["test_end"]).date()
    period = st.sidebar.date_input("Period", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                                   help="WMAPE and BIAS are recalculated for the selected period.")
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Select a start and an end date in the sidebar.")
        st.stop()
    granularity = st.sidebar.radio("Chart granularity", ["Daily", "Weekly"], horizontal=True,
                                   help="Weekly sums are easier to read for a full year.")

    sub = fc[(fc["LABEL"] == article) & (fc["DATE"] >= pd.Timestamp(period[0])) & (fc["DATE"] <= pd.Timestamp(period[1]))].sort_values("DATE")
    if sub.empty:
        st.warning("No data in the selected period.")
        st.stop()
    unit = sub["UNIT"].iloc[0]

    # ---------------- header + KPIs
    st.title(f"Forecast performance – {article}")
    st.caption(f"{info.loc[article, 'ARTICLE_NAME']} · unit: {unit} · cluster: {info.loc[article, 'CLUSTER']} · "
               f"business year 2025 (test period, never seen by the models) · model: **{models[model]}**")

    naive = "naive_last_value"
    cols = st.columns(4)
    for i, h in enumerate(HORIZONS):
        w, b = wmape(sub["actual"], sub[f"{model}_t{h}"]), bias(sub["actual"], sub[f"{model}_t{h}"])
        w_ref = wmape(sub["actual"], sub[f"{naive}_t{h}"])
        cols[2 * i].metric(f"WMAPE T+{h}", f"{w:.1%}", delta=None if model == naive else f"{(w - w_ref) * 100:+.1f} pp vs. naive",
                           delta_color="inverse", help="Average forecast error as a share of actual sales. Lower is better.")
        cols[2 * i + 1].metric(f"BIAS T+{h}", f"{b:+.1%}", help="Positive = over-forecast (write-offs), negative = under-forecast (lost sales).")
    b2, b7 = (bias(sub["actual"], sub[f"{model}_t{h}"]) for h in HORIZONS)
    st.caption(f"T+2: {bias_text(b2)}  ·  T+7: {bias_text(b7)}")

    with st.expander("How to read WMAPE and BIAS"):
        st.markdown(
            "**WMAPE – how far off are we?** For every 100 units sold, how many units were we off by (too high or too low)? Lower is better.  \n"
            "**BIAS – do we lean in one direction?** Positive: we planned more than we sold (write-offs). Negative: we planned less (empty shelves, lost sales).  \n"
            "**T+2 / T+7:** forecast made 2 / 7 days before the day it is about (store order vs. longer DC lead time). Longer horizons are harder.")

    tab1, tab2, tab3, tab4 = st.tabs(["Actual vs. forecast", "Model comparison", "Default vs. tuned model", "Errors over time"])

    # ---------------- helpers
    def agg(df, columns):
        d = df.set_index("DATE")[columns]
        return d.resample("W").sum() if granularity == "Weekly" else d

    # ---------------- tab 1: actual vs T+2 / T+7
    with tab1:
        d = agg(sub, ["actual", f"{model}_t2", f"{model}_t7"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["actual"], name="Actual", line=dict(color="black", width=2.5)))
        for h in HORIZONS:
            fig.add_trace(go.Scatter(x=d.index, y=d[f"{model}_t{h}"], name=f"Forecast T+{h}", line=dict(color=HORIZON_COLORS[h], width=1.6, dash="dot" if h == 7 else "solid")))
        fig.update_layout(template="plotly_white", height=480, margin=dict(t=20, b=10), hovermode="x unified",
                          yaxis_title=f"Sales ({unit}) per {'week' if granularity == 'Weekly' else 'day'}",
                          legend=dict(orientation="h", y=1.08))
        fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig)
        st.caption("Actual sales (black) vs. the forecasts made 2 and 7 days ahead. Drag the slider below the chart to zoom.")

        export = sub[["DATE", "LABEL", "ARTICLE_NAME", "UNIT", "actual", f"{model}_t2", f"{model}_t7"]].rename(
            columns={f"{model}_t2": "forecast_t2", f"{model}_t7": "forecast_t7", "LABEL": "article", "ARTICLE_NAME": "article_name"})
        export["model"] = models[model]
        export["error_t2"] = export["forecast_t2"] - export["actual"]
        export["error_t7"] = export["forecast_t7"] - export["actual"]
        st.download_button("⬇️ Download forecast data (CSV)", data=export.to_csv(index=False, float_format="%.3f").encode("utf-8"),
                           file_name=f"forecast_{article.replace(' ', '_')}_{period[0]}_{period[1]}.csv", mime="text/csv",
                           help="Actuals and forecasts of the selected article, model and period.")

    # ---------------- tab 2: all models
    with tab2:
        rows = []
        for k, name in models.items():
            row = {"Model": name + (" ★" if k == best else "")}
            for h in HORIZONS:
                row[f"WMAPE T+{h}"] = wmape(sub["actual"], sub[f"{k}_t{h}"])
                row[f"BIAS T+{h}"] = bias(sub["actual"], sub[f"{k}_t{h}"])
            rows.append(row)
        comp = pd.DataFrame(rows)
        fig = go.Figure()
        for h in HORIZONS:
            fig.add_trace(go.Bar(x=comp["Model"], y=comp[f"WMAPE T+{h}"] * 100, name=f"T+{h}", marker_color=HORIZON_COLORS[h]))
        fig.update_layout(template="plotly_white", height=380, barmode="group", margin=dict(t=20, b=10), yaxis_title="WMAPE (%) – lower is better")
        st.plotly_chart(fig)
        show = comp.copy()
        for c in show.columns[1:]:
            show[c] = (show[c] * 100).round(1).astype(str) + " %"
        st.dataframe(show, hide_index=True)

    # ---------------- tab 3: default vs tuned
    with tab3:
        if "nn_mlp" in models and "nn_mlp_tuned" in models:
            h = st.radio("Horizon", HORIZONS, horizontal=True, format_func=lambda x: f"T+{x}", key="tuned_h")
            d = agg(sub, ["actual", f"nn_mlp_t{h}", f"nn_mlp_tuned_t{h}"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d.index, y=d["actual"], name="Actual", line=dict(color="black", width=2.5)))
            fig.add_trace(go.Scatter(x=d.index, y=d[f"nn_mlp_t{h}"], name=models["nn_mlp"], line=dict(color="#7f7f7f", width=1.6)))
            fig.add_trace(go.Scatter(x=d.index, y=d[f"nn_mlp_tuned_t{h}"], name=models["nn_mlp_tuned"], line=dict(color="#2ca02c", width=1.8)))
            fig.update_layout(template="plotly_white", height=430, margin=dict(t=20, b=10), hovermode="x unified",
                              yaxis_title=f"Sales ({unit})", legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig)
            c1, c2 = st.columns(2)
            for col, k in zip((c1, c2), ("nn_mlp", "nn_mlp_tuned")):
                w, b = wmape(sub["actual"], sub[f"{k}_t{h}"]), bias(sub["actual"], sub[f"{k}_t{h}"])
                col.metric(f"{models[k]} – WMAPE T+{h}", f"{w:.1%}", help=f"BIAS {b:+.1%}")
            st.caption("Hyperparameters of the tuned network were selected with time-series cross-validation on the training period only.")
        else:
            st.info("The tuned model is not part of the exported forecasts.")

    # ---------------- tab 4: error by month
    with tab4:
        m = sub.assign(MONTH=sub["DATE"].dt.to_period("M").astype(str))
        out = []
        for mon, g in m.groupby("MONTH"):
            for h in HORIZONS:
                out.append({"Month": mon, "Horizon": f"T+{h}", "WMAPE (%)": wmape(g["actual"], g[f"{model}_t{h}"]) * 100,
                            "BIAS (%)": bias(g["actual"], g[f"{model}_t{h}"]) * 100})
        err = pd.DataFrame(out)
        left, right = st.columns(2)
        with left:
            fig = px.bar(err, x="Month", y="WMAPE (%)", color="Horizon", barmode="group",
                         color_discrete_map={"T+2": HORIZON_COLORS[2], "T+7": HORIZON_COLORS[7]}, title="WMAPE by month")
            fig.update_layout(template="plotly_white", height=360, margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        with right:
            fig = px.bar(err, x="Month", y="BIAS (%)", color="Horizon", barmode="group",
                         color_discrete_map={"T+2": HORIZON_COLORS[2], "T+7": HORIZON_COLORS[7]}, title="BIAS by month (above 0 = over-forecast)")
            fig.add_hline(y=0, line_color="black", line_width=1)
            fig.update_layout(template="plotly_white", height=360, margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        st.caption("Months with large errors typically contain public holidays, store closures or promotions, which a univariate model cannot anticipate.")



# ================================================================ Week 4: store-article view
SA_HORIZON = 3
DIRECTION_LABELS = {"up": "higher value → more sales", "down": "higher value → fewer sales", "mixed": "mixed / non-monotonic effect"}
DIRECTION_COLORS = {"higher value → more sales": "#2ca02c", "higher value → fewer sales": "#d62728", "mixed / non-monotonic effect": "#7f7f7f"}


@st.cache_data
def load_sa_forecasts():
    return pd.read_parquet(FORECAST_DIR / "store_article_forecasts.parquet")


@st.cache_data
def load_sa_importance():
    return pd.read_parquet(FORECAST_DIR / "store_article_importance.parquet")


@st.cache_data
def load_sa_meta():
    return json.loads((FORECAST_DIR / "store_article_meta.json").read_text())


def render_store_forecasts():
    needed = ["store_article_forecasts.parquet", "store_article_importance.parquet", "store_article_meta.json"]
    if not all((FORECAST_DIR / n).exists() for n in needed):
        st.error(f"No store-article forecasts found in `{FORECAST_DIR}`. Run `week_4.ipynb` first (Part 4 exports the files).")
        st.stop()

    fc, imp, meta = load_sa_forecasts(), load_sa_importance(), load_sa_meta()
    models, final, baselines = meta["models"], meta["final_model"], meta["baselines"]
    col = lambda m: f"{m}_t{SA_HORIZON}"

    # ---------------- sidebar controls
    article = st.sidebar.selectbox("Article", meta["articles"])
    store = st.sidebar.selectbox("Store", meta["stores"], format_func=lambda s: f"Store {s}")
    model_keys = list(models)
    model = st.sidebar.selectbox("Forecast model", model_keys, index=model_keys.index(final),
                                 format_func=lambda k: models[k] + (" ★ final" if k == final else ""),
                                 help="Default: the final model (neural network on RFECV-selected features).")
    dmin, dmax = pd.Timestamp(meta["test_start"]).date(), pd.Timestamp(meta["test_end"]).date()
    period = st.sidebar.date_input("Period", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="sa_period",
                                   help="WMAPE and BIAS are recalculated for the selected period.")
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Select a start and an end date in the sidebar.")
        st.stop()
    granularity = st.sidebar.radio("Chart granularity", ["Daily", "Weekly"], horizontal=True, key="sa_gran")

    sel_all = fc[(fc["LABEL"] == article) & (fc["STORE_ID"] == store)].sort_values("DATE")
    sub = sel_all[(sel_all["DATE"] >= pd.Timestamp(period[0])) & (sel_all["DATE"] <= pd.Timestamp(period[1]))]
    if sub.empty:
        st.warning("No data in the selected period.")
        st.stop()
    unit = sub["UNIT"].iloc[0]

    # ---------------- header + KPIs
    st.title(f"{article} · Store {store} – T+{SA_HORIZON} forecast")
    st.caption(f"{sub['ARTICLE_NAME'].iloc[0]} · unit: {unit} · daily forecast made 3 days ahead (store ordering horizon) · "
               f"business year 2025 (test period, never seen by the models) · model: **{models[model]}**")

    w = wmape(sub["actual"], sub[col(model)])
    b = bias(sub["actual"], sub[col(model)])
    base_w = {m: wmape(sub["actual"], sub[col(m)]) for m in baselines}
    best_base = min(base_w, key=base_w.get)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("WMAPE", f"{w:.1%}", delta=None if model in baselines else f"{(w - base_w[best_base]) * 100:+.1f} pp vs. best baseline",
              delta_color="inverse", help="Average forecast error as a share of actual sales. Lower is better.")
    k2.metric("BIAS", f"{b:+.1%}", help="Positive = over-forecast (write-offs), negative = under-forecast (lost sales).")
    k3.metric("Best baseline WMAPE", f"{base_w[best_base]:.1%}", help=models[best_base])
    k4.metric("Sales in period", f"{sub['actual'].sum():,.0f} {unit}")
    st.caption(bias_text(b))

    tab1, tab2, tab3, tab4 = st.tabs(["Actual vs. forecast", "Why this forecast? (feature importance)", "Model comparison", "Errors by weekday / month"])

    # ---------------- tab 1: actual vs T+3
    with tab1:
        cols = ["actual", col(model), "is_promo", "closed_by_law"]
        d = sub.set_index("DATE")[cols]
        if granularity == "Weekly":
            d = d.resample("W").agg({"actual": "sum", col(model): "sum", "is_promo": "max", "closed_by_law": "max"})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["actual"], name="Actual", line=dict(color="black", width=2.4)))
        fig.add_trace(go.Scatter(x=d.index, y=d[col(model)], name=f"Forecast T+{SA_HORIZON}", line=dict(color="#1f77b4", width=1.8)))
        promo = d[d["is_promo"] > 0]
        if not promo.empty:
            fig.add_trace(go.Scatter(x=promo.index, y=promo["actual"], mode="markers", name="Promotion day",
                                     marker=dict(color="#ff7f0e", size=7, symbol="diamond")))
        closed = d[d["closed_by_law"] > 0]
        if not closed.empty:
            fig.add_trace(go.Scatter(x=closed.index, y=closed["actual"], mode="markers", name="Legal store closure",
                                     marker=dict(color="#d62728", size=9, symbol="x")))
        fig.update_layout(template="plotly_white", height=470, margin=dict(t=20, b=10), hovermode="x unified",
                          yaxis_title=f"Sales ({unit}) per {'week' if granularity == 'Weekly' else 'day'}", legend=dict(orientation="h", y=1.1))
        fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig)
        st.caption("Actual sales (black) vs. the forecast made 3 days earlier. Orange diamonds mark promotion days, red crosses legal closure days.")

        export = sub[["DATE", "STORE_ID", "LABEL", "ARTICLE_NAME", "UNIT", "actual", col(model), "is_promo", "closed_by_law"]].rename(
            columns={col(model): f"forecast_t{SA_HORIZON}", "LABEL": "article", "ARTICLE_NAME": "article_name", "STORE_ID": "store"})
        export["model"] = models[model]
        export["error"] = export[f"forecast_t{SA_HORIZON}"] - export["actual"]
        st.download_button("⬇️ Download forecast data (CSV)", data=export.to_csv(index=False, float_format="%.3f").encode("utf-8"),
                           file_name=f"forecast_{article}_store{store}_{period[0]}_{period[1]}.csv", mime="text/csv",
                           help="Actuals and forecasts of the selected article, store, model and period.")

    # ---------------- tab 2: SHAP feature importance
    with tab2:
        fi = imp[(imp["LABEL"] == article) & (imp["STORE_ID"] == store)].sort_values("mean_abs_shap", ascending=False)
        if fi.empty:
            st.info("No feature importance available for this combination.")
        else:
            top_n = st.slider("Number of features", 3, len(fi), min(10, len(fi)), key="sa_topn")
            top = fi.head(top_n).copy()
            top["Effect"] = np.where(top["direction"] > 0.2, DIRECTION_LABELS["up"],
                                     np.where(top["direction"] < -0.2, DIRECTION_LABELS["down"], DIRECTION_LABELS["mixed"]))
            top["share"] = top["mean_abs_shap"] / fi["mean_abs_shap"].sum()
            fig = px.bar(top.iloc[::-1], x="mean_abs_shap", y="description", orientation="h", color="Effect",
                         color_discrete_map=DIRECTION_COLORS, hover_data={"feature": True, "share": ":.0%", "mean_abs_shap": ":.2f", "description": False})
            fig.update_layout(template="plotly_white", height=max(320, 36 * top_n + 120), margin=dict(t=30, b=10),
                              xaxis_title=f"Average impact on the daily forecast ({unit}) – mean |SHAP|", yaxis_title="",
                              legend=dict(orientation="h", y=-0.2, title_text=""))
            st.plotly_chart(fig)
            lead = top.iloc[0]
            st.markdown(f"**Biggest driver:** {lead['description']} (about {lead['share']:.0%} of the total impact).")
            st.caption("SHAP shows what the *model* relies on, not what causes sales. Correlated features (e.g. several rolling averages) "
                       "share their importance, and the effect colour only reflects the overall tendency. Rare events such as Christmas or "
                       "Easter have a small average impact but decide those days.")
            feats = meta["features"][f"{article}|{store}"]
            with st.expander(f"Feature selection (RFECV): {len(feats['retained'])} retained, {len(feats['dropped'])} dropped"):
                st.markdown("**Retained:** " + ", ".join(f"`{f}`" for f in feats["retained"]))
                st.markdown("**Dropped:** " + ", ".join(f"`{f}`" for f in feats["dropped"]))

    # ---------------- tab 3: model comparison
    with tab3:
        rows = []
        for m, name in models.items():
            rows.append({"Model": name + (" ★" if m == final else ""), "WMAPE": wmape(sub["actual"], sub[col(m)]),
                         "BIAS": bias(sub["actual"], sub[col(m)])})
        comp = pd.DataFrame(rows)
        fig = px.bar(comp, x="Model", y=comp["WMAPE"] * 100, labels={"y": "WMAPE (%) – lower is better"})
        fig.update_traces(marker_color=["#1f77b4" if "★" in m else "#9ecae1" if "Neural" in m else "#bdbdbd" for m in comp["Model"]])
        fig.update_layout(template="plotly_white", height=360, margin=dict(t=20, b=10), yaxis_title="WMAPE (%) – lower is better")
        st.plotly_chart(fig)
        show = comp.copy()
        show["WMAPE"] = (show["WMAPE"] * 100).round(1).astype(str) + " %"
        show["BIAS"] = (show["BIAS"] * 100).round(1).astype(str) + " %"
        st.dataframe(show, hide_index=True)

    # ---------------- tab 4: errors by weekday / month
    with tab4:
        m_df = sub.assign(Weekday=sub["DATE"].dt.day_name(), Month=sub["DATE"].dt.to_period("M").astype(str))
        wd_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_wd = pd.DataFrame([{"Weekday": k, "WMAPE (%)": wmape(g["actual"], g[col(model)]) * 100} for k, g in m_df.groupby("Weekday")])
        by_mo = pd.DataFrame([{"Month": k, "WMAPE (%)": wmape(g["actual"], g[col(model)]) * 100} for k, g in m_df.groupby("Month")])
        left, right = st.columns(2)
        with left:
            fig = px.bar(by_wd, x="Weekday", y="WMAPE (%)", category_orders={"Weekday": wd_order}, title="WMAPE by weekday")
            fig.update_layout(template="plotly_white", height=340, margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        with right:
            fig = px.bar(by_mo, x="Month", y="WMAPE (%)", title="WMAPE by month")
            fig.update_layout(template="plotly_white", height=340, margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        st.caption("Months or weekdays with high errors usually contain promotions, holidays or closures.")


# ================================================================ Week 5: live forecast, drift monitoring
import sys
sys.path.insert(0, str(Path(__file__).parent))
try:
    import joblib
    import forecast_core as core
except Exception as exc:                                   # keeps the earlier views usable if the module is missing
    core, _import_error = None, exc

DEPLOY_DIR = Path(__file__).parent / "deploy"
SCENARIO_NAMES = {"normal": "Normal operations", "crisis": "Market shift (crisis scenario)"}
SEVERITY_STYLE = {"none": ("🟢", "No relevant drift"), "moderate": ("🟠", "Moderate drift"), "major": ("🔴", "Major drift"), "unknown": ("⚪", "Unknown")}
STATUS_ICON = {"stable": "🟢 stable", "moderate": "🟠 moderate", "major": "🔴 major"}


def week5_ready():
    if core is None:
        st.error(f"`forecast_core.py` could not be imported ({_import_error}). Keep it next to app.py and install scikit-learn, scipy and joblib.")
        return False
    needed = ["meta.json", "frames.parquet"]
    if not all((DEPLOY_DIR / n).exists() for n in needed) or not any((DEPLOY_DIR / "models").glob("*.joblib")):
        st.error(f"No deployment files found in `{DEPLOY_DIR}`. Run `week_5.ipynb` first (section 0.1 saves the models, the export cell the data).")
        return False
    return True


@st.cache_data
def load_deploy_meta():
    return json.loads((DEPLOY_DIR / "meta.json").read_text())


@st.cache_data
def available_scenarios():
    return [k for k, fn in [("normal", "frames.parquet"), ("crisis", "frames_crisis.parquet")] if (DEPLOY_DIR / fn).exists()]


@st.cache_data
def load_frames(scenario):
    df = pd.read_parquet(DEPLOY_DIR / ("frames.parquet" if scenario == "normal" else "frames_crisis.parquet"))
    return {(lab, str(s)): g.drop(columns=["LABEL", "STORE_ID"]).set_index("DATE").sort_index() for (lab, s), g in df.groupby(["LABEL", "STORE_ID"])}


@st.cache_resource
def load_bundle(label, store):
    return joblib.load(DEPLOY_DIR / "models" / f"{label}__{store}.joblib")


@st.cache_data
def features_for(scenario, label, store):
    return core.make_features(load_frames(scenario)[(label, store)])


@st.cache_data
def live_predictions(scenario, label, store, start, end, include_next, whatif):
    """On-the-fly prediction: features are built from the daily data and the saved model predicts."""
    f = load_frames(scenario)[(label, store)]
    bundle = load_bundle(label, store)
    data_end = f.index[-1]
    fx = core.extend_frame(f, core.H) if include_next else f
    pred_end = data_end + pd.Timedelta(days=core.H) if include_next else pd.Timestamp(end)
    pre = pd.Timestamp(start) - pd.Timedelta(days=35)                     # warm-up for the 28-day bias correction
    base = core.predict_range(bundle, fx, pre, pred_end)
    out = {"base": base, "factor": core.bias_correction_factor(base, f["y"].reindex(base.index))}
    if whatif:
        out["whatif"] = core.predict_range(bundle, core.apply_promotion(fx, *whatif), pre, pred_end)
    return out


def drift_windows(scenario, label, store, cur_start, cur_end, ref_mode):
    """Reference and current windows (features + sales) for the drift check."""
    cs, ce = pd.Timestamp(cur_start), pd.Timestamp(cur_end)
    X, f = features_for(scenario, label, store), load_frames(scenario)[(label, store)]
    if ref_mode == "year":                                              # same weekdays one year earlier (seasonal reference)
        rs, re_, Xr, fr = cs - pd.Timedelta(days=364), ce - pd.Timedelta(days=364), X, f
    elif ref_mode == "train":                                           # last 12 months of the training period
        rs, re_, Xr, fr = pd.Timestamp(core.TEST_START) - pd.Timedelta(days=365), pd.Timestamp(core.TEST_START) - pd.Timedelta(days=1), X, f
    else:                                                               # original environment, same dates (crisis comparison)
        rs, re_, Xr, fr = cs, ce, features_for("normal", label, store), load_frames("normal")[(label, store)]
    return Xr.loc[rs:re_], fr["y"].loc[rs:re_], X.loc[cs:ce], f["y"].loc[cs:ce], (rs, re_)


@st.cache_data
def run_drift_check(scenario, label, store, cur_start, cur_end, ref_mode):
    Xr, yr, Xc, yc, _ = drift_windows(scenario, label, store, cur_start, cur_end, ref_mode)
    return core.drift_check(Xr, Xc, yr, yc, load_bundle(label, store)["features"])


def drift_banner(summ, where=""):
    icon, text = SEVERITY_STYLE[summ["severity"]]
    msg = (f"{icon} **{text}** {where}– severity score {summ['severity_score']:.2f}, {summ['n_drifted']} of {summ['n_features']} monitored "
           f"inputs drifted, domain-classifier AUC {summ['domain_auc']:.2f}.")
    {"none": st.success, "moderate": st.warning, "major": st.error}.get(summ["severity"], st.info)(msg)


def render_live():
    if not week5_ready():
        st.stop()
    meta = load_deploy_meta()
    scenarios = available_scenarios()

    # ---------------- sidebar controls
    scenario = st.sidebar.radio("Data scenario", scenarios, format_func=lambda k: SCENARIO_NAMES[k], key="live_sc",
                                help="Crisis scenario = the new market-shift dataset; shows how the deployed model behaves under drift.") if len(scenarios) > 1 else "normal"
    article = st.sidebar.selectbox("Article", meta["articles"], key="live_art")
    store = st.sidebar.selectbox("Store", meta["stores"], format_func=lambda s: f"Store {s}", key="live_store")
    f = load_frames(scenario)[(article, store)]
    data_end = f.index[-1]
    t0, t1 = pd.Timestamp(meta["test_start"]).date(), data_end.date()
    period = st.sidebar.date_input("Forecast days to show", value=(max(t0, (data_end - pd.Timedelta(days=55)).date()), t1), min_value=t0, max_value=t1, key="live_period")
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Select a start and an end date in the sidebar.")
        st.stop()
    include_next = st.sidebar.checkbox(f"Also forecast the next {core.H} days (no actuals yet)", value=True, key="live_next")
    correction = st.sidebar.checkbox("Apply adaptive bias correction", value=False, key="live_corr",
                                     help="Drift mitigation: scales the forecast by the recent actual/forecast ratio (only data known 3 days earlier).")
    st.sidebar.markdown("**What-if: promotion**")
    whatif_on = st.sidebar.checkbox("Simulate a promotion", value=False, key="live_wi")
    whatif = None
    if whatif_on:
        wd = st.sidebar.slider("Discount", 5, 50, 20, step=5, format="%d%%", key="live_disc") / 100
        w_start = st.sidebar.date_input("Promotion starts", value=(data_end - pd.Timedelta(days=2)).date(), key="live_wstart")
        w_days = st.sidebar.number_input("Duration (days)", 1, 14, 3, key="live_wdays")
        whatif = (str(w_start), str(pd.Timestamp(w_start) + pd.Timedelta(days=int(w_days) - 1)), float(wd))

    # ---------------- live prediction
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    res = live_predictions(scenario, article, store, str(start.date()), str(end.date()), include_next, whatif)
    factor = res["factor"] if correction else 1.0
    pred = (res["base"] * factor).loc[start:]
    pred_w = (res["whatif"] * factor).loc[start:] if "whatif" in res else None
    y = f["y"].reindex(pred.index)
    sma = sum(f["y"].shift(7 * m) for m in (1, 2, 3, 4)).div(4).reindex(pred.index)
    unit = load_deploy_meta()["units"].get(article, "")
    known = (pred.index <= min(end, data_end)) & y.notna() & pred.notna()

    # ---------------- header, drift alert, KPIs
    st.title(f"Live forecast – {article} · Store {store}")
    st.caption(f"{load_deploy_meta()['article_names'].get(article, article)} · unit: {unit} · saved neural network (trained until "
               f"{load_bundle(article, store)['trained_until']}) predicts **{core.H} days ahead** · scenario: {SCENARIO_NAMES[scenario]}")
    cur_end = min(end, data_end)
    rep, summ = run_drift_check(scenario, article, store, str((cur_end - pd.Timedelta(days=55)).date()), str(cur_end.date()), "year")
    drift_banner(summ, "in the last 8 weeks before the selected end date ")

    w, b = wmape(y[known], pred[known]), bias(y[known], pred[known])
    w_ref = wmape(y[known], sma[known].fillna(0))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("WMAPE (selected days)", f"{w:.1%}", delta=f"{(w - w_ref) * 100:+.1f} pp vs. 4-week baseline", delta_color="inverse",
              help="Average forecast error as a share of actual sales. Lower is better.")
    k2.metric("BIAS (selected days)", f"{b:+.1%}", help="Positive = over-forecast (write-offs), negative = under-forecast (lost sales).")
    k3.metric("Days with actuals", int(known.sum()))
    k4.metric("Sales in selection", f"{y[known].sum():,.0f} {unit}")
    st.caption(bias_text(b) + (" · adaptive bias correction ON" if correction else ""))

    # ---------------- chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y.values, name="Actual", line=dict(color="black", width=2.4)))
    fig.add_trace(go.Scatter(x=pred.index, y=pred.values, name="Predicted (live)", line=dict(color="#1f77b4", width=2)))
    if pred_w is not None:
        fig.add_trace(go.Scatter(x=pred_w.index, y=pred_w.values, name=f"What-if promotion ({int(whatif[2] * 100)}% off)", line=dict(color="#ff7f0e", width=2, dash="dash")))
    if include_next:
        fig.add_vrect(x0=data_end, x1=data_end + pd.Timedelta(days=core.H), fillcolor="lightblue", opacity=0.25, line_width=0, annotation_text="next days", annotation_position="top left")
    fig.update_layout(template="plotly_white", height=470, margin=dict(t=20, b=10), hovermode="x unified", yaxis_title=f"Sales ({unit}) per day", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig)
    st.caption("Predictions are generated on demand from the saved model; changing the controls recomputes them. The what-if forecast re-runs the model with the planned promotion.")

    nxt = pred[pred.index > data_end]
    if include_next and len(nxt):
        st.markdown(f"**Forecast for the next {core.H} days** (made on {data_end.date()})")
        tbl = pd.DataFrame({"Date": nxt.index.date, "Weekday": nxt.index.day_name(), f"Forecast ({unit})": nxt.values.round(1)})
        if pred_w is not None:
            tbl[f"With promotion ({unit})"] = pred_w.reindex(nxt.index).values.round(1)
        st.dataframe(tbl, hide_index=True)

    export = pd.DataFrame({"date": pred.index, "article": article, "store": store, "scenario": SCENARIO_NAMES[scenario], "actual": y.values,
                           "forecast": pred.values, "baseline_4w_avg": sma.values})
    if pred_w is not None:
        export["forecast_whatif_promo"] = pred_w.values
    st.download_button("⬇️ Download selected data (CSV)", data=export.to_csv(index=False, float_format="%.3f").encode("utf-8"),
                       file_name=f"live_forecast_{article}_store{store}_{scenario}.csv", mime="text/csv")


def render_drift():
    if not week5_ready():
        st.stop()
    meta = load_deploy_meta()
    scenarios = available_scenarios()
    scenario = st.sidebar.radio("Data scenario", scenarios, format_func=lambda k: SCENARIO_NAMES[k], key="dr_sc") if len(scenarios) > 1 else "normal"
    article = st.sidebar.selectbox("Article", meta["articles"], key="dr_art")
    store = st.sidebar.selectbox("Store", meta["stores"], format_func=lambda s: f"Store {s}", key="dr_store")
    f = load_frames(scenario)[(article, store)]
    data_end = f.index[-1]
    weeks = st.sidebar.select_slider("Current window (weeks)", [4, 8, 12, 26], value=8, key="dr_weeks")
    end = st.sidebar.date_input("Window ends", value=data_end.date(), min_value=(pd.Timestamp(meta["test_start"]) + pd.Timedelta(days=7 * weeks)).date(), max_value=data_end.date(), key="dr_end")
    modes = {"year": "Same weeks one year earlier (seasonal)", "train": "Last 12 months of training"}
    if scenario == "crisis" and "normal" in scenarios:
        modes["orig"] = "Original environment, same dates"
    ref_mode = st.sidebar.radio("Reference", list(modes), format_func=lambda k: modes[k], index=len(modes) - 1 if scenario == "crisis" else 0, key="dr_ref")
    cs, ce = pd.Timestamp(end) - pd.Timedelta(days=7 * weeks - 1), pd.Timestamp(end)

    st.title(f"Drift monitoring – {article} · Store {store}")
    st.caption(f"Current window {cs.date()} → {ce.date()} vs. reference: {modes[ref_mode].lower()} · scenario: {SCENARIO_NAMES[scenario]}")
    rep, summ = run_drift_check(scenario, article, store, str(cs.date()), str(ce.date()), ref_mode)
    drift_banner(summ)

    tabs = st.tabs(["Drift alerts", "Feature distribution", "Drift over time", "Retraining strategy", "Crisis mitigation"])

    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Severity score (0–1)", f"{summ['severity_score']:.2f}", help="0.4·mean PSI/0.25 + 0.3·share of drifted inputs + 0.3·rescaled domain AUC. <0.15 none, <0.40 moderate, else major.")
        c2.metric("Drifted inputs", f"{summ['n_drifted']} / {summ['n_features']}")
        c3.metric("Max PSI", f"{summ['max_psi']:.2f}", help="Population Stability Index: <0.10 stable, 0.10–0.25 moderate, ≥0.25 major shift.")
        c4.metric("Domain-classifier AUC", f"{summ['domain_auc']:.2f}", help="Can a model tell the two periods apart? 0.5 = no, 1.0 = completely.")
        if summ["severity"] == "major":
            st.error("Recommended action: **trigger an out-of-cycle retraining** (see the *Retraining strategy* tab) and review the planned prices / promotions. "
                     "Until then, the adaptive bias correction in the *Live forecast* view limits the damage.")
        elif summ["severity"] == "moderate":
            st.warning("Recommended action: watch the next weekly check; bring the next scheduled retraining forward if it persists.")
        colors = rep["psi"].apply(lambda p: "#d62728" if p >= core.PSI_MAJOR else "#ff7f0e" if p >= core.PSI_MODERATE else "#2ca02c")
        fig = go.Figure(go.Bar(x=rep["psi"][::-1], y=rep["feature"][::-1], orientation="h", marker_color=list(colors[::-1])))
        fig.add_vline(x=core.PSI_MODERATE, line_dash="dash", line_color="orange"); fig.add_vline(x=core.PSI_MAJOR, line_dash="dash", line_color="red")
        fig.update_layout(template="plotly_white", height=max(300, 28 * len(rep) + 100), margin=dict(t=30, b=10), xaxis_title="PSI (orange = 0.10 moderate, red = 0.25 major)")
        st.plotly_chart(fig)
        show = rep.assign(status=rep["status"].map(STATUS_ICON))[["feature", "status", "psi", "ks_stat", "ks_pvalue", "mean_shift_sd", "ref_mean", "cur_mean"]]
        show.columns = ["Input", "Status", "PSI", "KS statistic", "KS p-value", "Mean shift (std. dev.)", "Reference mean", "Current mean"]
        st.dataframe(show.round(3), hide_index=True)
        st.caption("A drift is flagged when PSI ≥ 0.10 and the KS test is significant (p < 0.01). Calendar and holiday features are not monitored (they change by design). Slow price changes (inflation) show up as drift on the price inputs; check the WMAPE before acting.")
        st.download_button("⬇️ Download drift report (CSV)", data=rep.to_csv(index=False, float_format="%.4f").encode("utf-8"),
                           file_name=f"drift_{article}_store{store}_{scenario}.csv", mime="text/csv")

    with tabs[1]:
        Xr, yr, Xc, yc, (rs, re_) = drift_windows(scenario, article, store, str(cs.date()), str(ce.date()), ref_mode)
        feat = st.selectbox("Input", list(rep["feature"]), key="dr_feat")
        a, b = (yr.values, yc.values) if feat == "sales" else (Xr[feat].dropna().values, Xc[feat].dropna().values)
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=a, name=f"Reference ({rs.date()} → {re_.date()})", opacity=0.55, histnorm="probability", marker_color="#7f7f7f"))
        fig.add_trace(go.Histogram(x=b, name=f"Current ({cs.date()} → {ce.date()})", opacity=0.55, histnorm="probability", marker_color="#d62728"))
        fig.update_layout(barmode="overlay", template="plotly_white", height=380, margin=dict(t=20, b=10), xaxis_title=feat, yaxis_title="share of days", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig)
        r = rep[rep["feature"] == feat].iloc[0]
        st.caption(f"PSI {r['psi']:.2f} ({r['status']}) · mean moved from {r['ref_mean']:.2f} to {r['cur_mean']:.2f} ({r['mean_shift_sd']:+.1f} std. deviations of the reference).")

    with tabs[2]:
        feat_t = st.selectbox("Input", list(rep["feature"]), key="dr_feat_t")
        X = features_for(scenario, article, store)
        series = f["y"] if feat_t == "sales" else X[feat_t]
        months = pd.period_range(pd.Timestamp(meta["test_start"]), data_end, freq="M")
        vals = []
        for m in months:
            c = series.loc[m.start_time:m.end_time].dropna()
            if ref_mode == "year":
                r_ = series.loc[m.start_time - pd.Timedelta(days=364):m.end_time - pd.Timedelta(days=364)].dropna()
            elif ref_mode == "train":
                r_ = series.loc[pd.Timestamp(core.TEST_START) - pd.Timedelta(days=365):pd.Timestamp(core.TEST_START) - pd.Timedelta(days=1)].dropna()
            else:
                s0 = load_frames("normal")[(article, store)]["y"] if feat_t == "sales" else features_for("normal", article, store)[feat_t]
                r_ = s0.loc[m.start_time:m.end_time].dropna()
            vals.append(core.psi(r_.values, c.values) if len(c) >= 10 and len(r_) >= 10 else np.nan)
        tl = pd.DataFrame({"Month": [str(m) for m in months], "PSI": vals})
        fig = px.bar(tl, x="Month", y="PSI")
        fig.add_hline(y=core.PSI_MODERATE, line_dash="dash", line_color="orange"); fig.add_hline(y=core.PSI_MAJOR, line_dash="dash", line_color="red")
        fig.update_layout(template="plotly_white", height=360, margin=dict(t=20, b=10), yaxis_title="PSI vs. reference (monthly)")
        st.plotly_chart(fig)
        st.caption("Monthly PSI (about 30 days per month, noise-corrected; single bars are noisy, look for persistent bars above the red line).")

    with tabs[3]:
        p_sum, p_rec = DEPLOY_DIR / "backtest_summary.csv", DEPLOY_DIR / "recommendation.json"
        if not (p_sum.exists() and p_rec.exists()):
            st.info("Run the backtesting section of `week_5.ipynb` to see the retraining analysis.")
        else:
            summ_bt, rec = pd.read_csv(p_sum), json.loads(p_rec.read_text())
            st.success(f"**Recommended retraining strategy: {rec['config']}** – WMAPE {rec['wmape']:.1%} (static model {rec['static_wmape']:.1%}, most accurate "
                       f"{rec['best_config']} {rec['best_wmape']:.1%}) with about {rec['n_retrains_per_year']:.0f} model training(s) per year. "
                       f"Rule: {rec['rule']} (tolerance {rec['tolerance_rel']:.0%}). Additionally retrain out of cycle when the drift severity is **major**.")
            fig = px.scatter(summ_bt, x="n_retrains", y=summ_bt["wmape"] * 100, text="config", labels={"y": "mean WMAPE (%)", "n_retrains": "model trainings per year (incl. initial)"})
            fig.update_traces(textposition="top center", marker=dict(size=11))
            fig.update_xaxes(type="log")
            fig.update_layout(template="plotly_white", height=420, margin=dict(t=20, b=10), title="Accuracy vs. operational overhead (backtest, business year 2025)")
            st.plotly_chart(fig)
            t = summ_bt.copy(); t["wmape"] *= 100; t["bias"] *= 100
            t = t[["config", "wmape", "bias", "n_retrains", "train_seconds", "gain_vs_static_pp"]]
            t.columns = ["Strategy", "WMAPE (%)", "BIAS (%)", "Trainings / year", "Training time (s)", "Gain vs. static (pp)"]
            st.dataframe(t.round(2), hide_index=True)

    with tabs[4]:
        p_cr = DEPLOY_DIR / "crisis_results.csv"
        if not p_cr.exists():
            st.info("Run the crisis simulation of `week_5.ipynb` to see the mitigation results.")
        else:
            cr = pd.read_csv(p_cr)
            cr["store"] = cr["store"].astype(str)
            sel_only = st.checkbox("Only the selected article and store", value=False, key="dr_cr_sel")
            d = cr[(cr["article"] == article) & (cr["store"] == store)] if sel_only else cr
            agg_cr = d.groupby("strategy", sort=False).agg(wmape=("wmape", "mean"), bias=("bias", "mean")).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Bar(x=agg_cr["strategy"], y=agg_cr["wmape"] * 100, name="WMAPE (%)"))
            fig.add_trace(go.Bar(x=agg_cr["strategy"], y=agg_cr["bias"] * 100, name="BIAS (%)"))
            fig.update_layout(template="plotly_white", barmode="group", height=400, margin=dict(t=20, b=10))
            st.plotly_chart(fig)
            t = agg_cr.copy(); t["wmape"] *= 100; t["bias"] *= 100
            t.columns = ["Strategy", "WMAPE (%)", "BIAS (%)"]
            st.dataframe(t.round(2), hide_index=True)
            st.caption("Crisis dataset, same period: unadjusted model vs. adaptive bias correction and retraining on a short rolling window.")


# ================================================================ navigation
st.sidebar.title("🥬 Kaufland CZ")
view = st.sidebar.radio("View", ["Cluster explorer", "Forecast performance", "Store-article forecasts", "Live forecast", "Drift & retraining"],
                        help="Week 2: article & store clusters. Week 3: aggregated demand forecasts. Week 4: store-article forecasts. Week 5: live predictions, drift monitoring and retraining.")
st.sidebar.markdown("---")
if view == "Cluster explorer":
    render_clusters()
elif view == "Forecast performance":
    render_forecasts()
elif view == "Store-article forecasts":
    render_store_forecasts()
elif view == "Live forecast":
    render_live()
else:
    render_drift()
