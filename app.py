from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "best_forecaster.pkl"
DAILY_MODEL_COLUMNS = ["SARIMA", "Prophet", "RandomForest", "GradientBoosting"]
REQUIRED_METRICS = [
    "Model",
    "MAE",
    "RMSE",
    "WAPE (%)",
    "Open-Day MAPE (%)",
    "R² Score",
]


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _segment_lift(cleaned: pd.DataFrame, segment: str) -> pd.DataFrame:
    promo_means = cleaned.groupby([segment, "Promo"], observed=True)["Sales"].mean().unstack()
    holiday_means = (
        cleaned.groupby([segment, "IsStateHoliday"], observed=True)["Sales"]
        .mean()
        .unstack()
    )
    for label, grouped in (("Promo", promo_means), ("IsStateHoliday", holiday_means)):
        if not {0, 1}.issubset(grouped.columns):
            raise ValueError(f"{segment} has incomplete {label} comparison groups")

    lift = pd.DataFrame(
        {
            segment: promo_means.index,
            "Promo lift (%)": (promo_means[1] / promo_means[0] - 1).to_numpy() * 100,
            "Holiday lift (%)": (
                holiday_means[1] / holiday_means[0] - 1
            ).reindex(promo_means.index).to_numpy()
            * 100,
        }
    )
    return lift


@st.cache_data(show_spinner=False)
def load_dashboard_data(
    project_root: str, file_signature: tuple[int, ...]
) -> dict[str, Any]:
    del file_signature
    root = Path(project_root)
    daily = pd.read_csv(root / "data" / "daily_agg_sales.csv", parse_dates=["Date"])
    cleaned = pd.read_parquet(root / "data" / "cleaned_store_sales.parquet")
    forecasts = pd.read_csv(root / "data" / "test_forecasts.csv", parse_dates=["Date"])
    evaluation = pd.read_csv(root / "data" / "model_evaluation_summary.csv")
    if "R² Score" not in evaluation.columns:
        for alias in ("R2 Score", "R? Score", "R\ufffd Score"):
            if alias in evaluation.columns:
                evaluation = evaluation.rename(columns={alias: "R² Score"})
                break

    _require_columns(
        daily,
        {"Date", "Sales", "ActiveStoreCount", "Promo", "IsStateHoliday", "SchoolHoliday"},
        "Daily aggregate",
    )
    _require_columns(
        cleaned,
        {
            "Store",
            "Date",
            "Sales",
            "Promo",
            "IsStateHoliday",
            "SchoolHoliday",
            "StoreType",
            "Assortment",
            "CompetitionDistance",
            "CompetitionDistanceMissing",
            "Promo2",
        },
        "Cleaned store data",
    )
    _require_columns(forecasts, {"Date", "Actual", *DAILY_MODEL_COLUMNS}, "Test forecasts")
    _require_columns(evaluation, set(REQUIRED_METRICS), "Model evaluation summary")

    if daily.empty or cleaned.empty or forecasts.empty:
        raise ValueError("Dashboard data files must not be empty")
    if daily["Date"].isna().any() or cleaned["Date"].isna().any():
        raise ValueError("Dashboard data contains invalid dates")
    if forecasts["Date"].isna().any() or forecasts["Date"].duplicated().any():
        raise ValueError("Test forecasts must have unique, valid dates")
    forecasts = forecasts.sort_values("Date", ignore_index=True)
    if len(forecasts) != 42 or not forecasts["Date"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Expected forecasts for 42 consecutive days")
    if not np.isfinite(forecasts[["Actual", *DAILY_MODEL_COLUMNS]].to_numpy()).all():
        raise ValueError("Test forecasts contain non-finite values")
    if set(evaluation["Model"]) != set(DAILY_MODEL_COLUMNS):
        raise ValueError("Evaluation table does not contain all four daily models")
    if cleaned["CompetitionDistance"].isna().any():
        raise ValueError("CompetitionDistance must be imputed before dashboard use")

    metadata = (
        cleaned.sort_values(["Store", "Date"])
        .drop_duplicates("Store")
        .set_index("Store")[
            [
                "StoreType",
                "Assortment",
                "CompetitionDistance",
                "CompetitionDistanceMissing",
                "Promo2",
            ]
        ]
        .sort_index()
    )
    return {
        "daily": daily.sort_values("Date", ignore_index=True),
        "cleaned": cleaned,
        "forecasts": forecasts,
        "evaluation": evaluation.sort_values(
            ["WAPE (%)", "MAE"], ignore_index=True
        ),
        "metadata": metadata,
        "store_type_lift": _segment_lift(cleaned, "StoreType"),
        "assortment_lift": _segment_lift(cleaned, "Assortment"),
    }


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    bundle = joblib.load(model_path)
    required_keys = {
        "best_daily_model_name",
        "best_daily_model_mae",
        "store_level_model",
        "store_level_feature_columns",
    }
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError("The saved model bundle is missing required model metadata")

    store_model = bundle["store_level_model"]
    store_features = list(bundle["store_level_feature_columns"])
    if not hasattr(store_model, "predict"):
        raise ValueError("The saved store-level model does not provide predict()")
    if getattr(store_model, "n_features_in_", None) != len(store_features):
        raise ValueError("Store-level model feature schema does not match the artifact")
    if {"Customers", "customers_lag_7", "ActiveStoreCount"} & set(store_features):
        raise ValueError("Store-level model includes a disallowed or unavailable feature")
    return bundle


def forecast_store_scenario(
    cleaned: pd.DataFrame,
    model_bundle: dict[str, Any],
    store_id: int,
    horizon: int,
    promo: bool,
    is_state_holiday: bool,
    school_holiday: bool,
) -> tuple[pd.DataFrame, list[str], pd.Timestamp]:
    if not 7 <= horizon <= 28:
        raise ValueError("Forecast horizon must be between 7 and 28 days")
    store_history = cleaned.loc[cleaned["Store"] == store_id].sort_values("Date")
    if store_history.empty:
        raise ValueError(f"Store {store_id} has no historical operating-day data")

    feature_columns = list(model_bundle["store_level_feature_columns"])
    history = store_history["Sales"].astype(float).tolist()
    if len(history) < 28:
        raise ValueError(f"Store {store_id} needs at least 28 active-day observations")
    metadata = store_history.iloc[-1]
    last_date = pd.Timestamp(store_history["Date"].max())

    recent_start = last_date - pd.Timedelta(days=55)
    recent_history = store_history.loc[store_history["Date"] >= recent_start]
    recent_calendar = pd.date_range(recent_start, last_date, freq="D")
    expected_weekdays = pd.Series(recent_calendar.dayofweek).value_counts()
    active_weekdays = recent_history["Date"].dt.dayofweek.value_counts()
    open_weekday_numbers = [
        weekday
        for weekday in range(7)
        if active_weekdays.get(weekday, 0) / expected_weekdays.get(weekday, 1) >= 0.5
    ]
    if not open_weekday_numbers:
        open_weekday_numbers = sorted(recent_history["Date"].dt.dayofweek.unique().tolist())
    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    open_weekdays = [weekday_labels[weekday] for weekday in open_weekday_numbers]

    model = model_bundle["store_level_model"]
    predictions: list[dict[str, Any]] = []
    for future_date in pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon):
        weekday = future_date.weekday()
        is_open = weekday in open_weekday_numbers
        if not is_open:
            predictions.append(
                {"Date": future_date, "Forecast": 0.0, "Operating Day": False}
            )
            continue

        day_of_year = future_date.dayofyear
        week_of_year = int(future_date.isocalendar().week)
        features: dict[str, float | int] = {
            "sales_lag_1": history[-1],
            "sales_lag_7": history[-7],
            "sales_lag_14": history[-14],
            "rolling_mean_7": float(np.mean(history[-7:])),
            "rolling_std_7": float(np.std(history[-7:], ddof=1)),
            "rolling_mean_14": float(np.mean(history[-14:])),
            "rolling_mean_28": float(np.mean(history[-28:])),
            "Year": future_date.year,
            "Month": future_date.month,
            "Day": future_date.day,
            "DayOfYear": day_of_year,
            "WeekOfYear": week_of_year,
            "DayOfWeek": weekday + 1,
            "IsWeekend": int(weekday >= 5),
            "DayOfWeek_sin": math.sin(2 * math.pi * weekday / 7),
            "DayOfWeek_cos": math.cos(2 * math.pi * weekday / 7),
            "Month_sin": math.sin(2 * math.pi * (future_date.month - 1) / 12),
            "Month_cos": math.cos(2 * math.pi * (future_date.month - 1) / 12),
            "Promo": int(promo),
            "IsStateHoliday": int(is_state_holiday),
            "SchoolHoliday": int(school_holiday),
            "CompetitionDistance": float(metadata["CompetitionDistance"]),
            "CompetitionDistanceMissing": int(metadata["CompetitionDistanceMissing"]),
            "Promo2": int(metadata["Promo2"]),
        }
        for category in ("a", "b", "c", "d"):
            features[f"StoreType_{category}"] = int(metadata["StoreType"] == category)
        for category in ("a", "b", "c"):
            features[f"Assortment_{category}"] = int(metadata["Assortment"] == category)

        missing_features = set(feature_columns) - set(features)
        if missing_features:
            raise ValueError(f"Simulator cannot build model features: {sorted(missing_features)}")
        model_input = pd.DataFrame(
            [[features[column] for column in feature_columns]],
            columns=feature_columns,
        )
        prediction = max(0.0, float(model.predict(model_input)[0]))
        history.append(prediction)
        predictions.append(
            {"Date": future_date, "Forecast": prediction, "Operating Day": True}
        )

    return pd.DataFrame(predictions), open_weekdays, last_date


def _inject_spatial_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --canvas: #070B14;
            --canvas-raised: #0D1526;
            --glass: rgba(17, 25, 40, 0.72);
            --glass-border: rgba(255, 255, 255, 0.09);
            --text: #E8EEF8;
            --muted: #91A0B7;
            --cyan: #62D8F2;
            --emerald: #64E6B1;
            --violet: #A99BFF;
        }
        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stApp {
            color: var(--text);
            background:
                radial-gradient(ellipse at 12% 4%, rgba(56, 106, 170, 0.22), transparent 34%),
                radial-gradient(ellipse at 88% 18%, rgba(99, 73, 176, 0.13), transparent 32%),
                radial-gradient(ellipse at 48% 100%, rgba(38, 128, 132, 0.10), transparent 42%),
                linear-gradient(145deg, var(--canvas), var(--canvas-raised));
            background-attachment: fixed;
        }
        [data-testid="stHeader"] { background: rgba(7, 11, 20, 0.35); }
        [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; height: 0; }
        .block-container { max-width: 1580px; padding-top: 2rem; padding-bottom: 3rem; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(13, 21, 38, .96), rgba(7, 11, 20, .96));
            border-right: 1px solid rgba(255,255,255,.07);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
        .brand-header {
            display: flex; align-items: center; gap: 1.1rem; margin: .25rem 0 1.8rem;
        }
        .brand-mark {
            width: 76px; height: 76px; flex: 0 0 76px;
            filter: drop-shadow(0 0 22px rgba(98,216,242,.23));
        }
        .brand-title {
            color: #F3F7FF; font-size: clamp(1.65rem, 3vw, 2.45rem);
            font-weight: 800; letter-spacing: -.055em; line-height: 1.06;
        }
        .brand-subtitle {
            margin-top: .42rem; color: #9BAAC0; font-size: .92rem;
            letter-spacing: .015em;
        }
        .brand-kicker {
            color: var(--cyan); font-size: .68rem; letter-spacing: .18em;
            text-transform: uppercase; font-weight: 700; margin-bottom: .35rem;
        }
        .kpi-card {
            min-height: 128px; padding: 1.05rem 1.1rem;
            background: var(--glass); backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--glass-border); border-radius: 18px;
            box-shadow: 0 16px 38px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.035);
            transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
        }
        .kpi-card:hover {
            transform: translateY(-3px); border-color: rgba(98,216,242,.34);
            box-shadow: 0 22px 44px rgba(0,0,0,.32), 0 0 24px rgba(98,216,242,.08);
        }
        .kpi-label { color: #9AAAC0; font-size: .76rem; font-weight: 600; letter-spacing: .055em; text-transform: uppercase; }
        .kpi-value { color: #F4F7FC; font-size: 1.55rem; font-weight: 750; margin-top: .48rem; letter-spacing: -.04em; font-variant-numeric: tabular-nums; }
        .kpi-detail { color: #8292AA; font-size: .76rem; margin-top: .22rem; }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--glass); backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px); border: 1px solid var(--glass-border);
            border-radius: 18px; box-shadow: 0 16px 38px rgba(0,0,0,.20);
        }
        div[data-testid="stMetric"] {
            background: rgba(17,25,40,.56); border: 1px solid rgba(255,255,255,.075);
            padding: .8rem 1rem; border-radius: 14px;
        }
        [data-baseweb="tab-list"] { gap: .55rem; border-bottom: 1px solid rgba(255,255,255,.08); }
        [data-baseweb="tab"] {
            height: 48px; color: #A8B5C9; background: rgba(17,25,40,.40);
            border: 1px solid rgba(255,255,255,.06); border-radius: 13px 13px 0 0;
            padding: 0 1.1rem; font-weight: 600;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            color: #F2F7FC; background: rgba(47,76,102,.46);
            border-color: rgba(98,216,242,.32);
        }
        [data-testid="stWidgetLabel"] p, label { color: #C8D2E0 !important; }
        .stButton > button {
            border: 1px solid rgba(98,216,242,.34); border-radius: 11px;
            background: linear-gradient(110deg, rgba(34,139,157,.9), rgba(42,112,142,.9));
            color: #F7FCFF; font-weight: 700; transition: transform .2s ease, filter .2s ease;
        }
        .stButton > button:hover { transform: translateY(-1px); filter: brightness(1.12); }
        [data-testid="stDataFrame"] { border: 1px solid rgba(255,255,255,.08); border-radius: 14px; }
        h1, h2, h3 { letter-spacing: -.035em; }
        p, .stCaption { color: #A6B3C6; }
        .section-eyebrow { color: var(--emerald); font-size: .7rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
        .muted-note { color: #8493AA; font-size: .82rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_brand_header() -> None:
    logo = "\n".join(
        line.lstrip()
        for line in """
    <svg class="brand-mark" viewBox="0 0 100 100" role="img" aria-label="RetailPulse orbital retail logo">
      <defs>
        <linearGradient id="orb" x1="10%" y1="0%" x2="95%" y2="100%">
          <stop offset="0%" stop-color="#62D8F2"/><stop offset="52%" stop-color="#64E6B1"/>
          <stop offset="100%" stop-color="#A99BFF"/>
        </linearGradient>
        <linearGradient id="signal" x1="0%" y1="100%" x2="0%" y2="0%">
          <stop offset="0%" stop-color="#62D8F2"/><stop offset="100%" stop-color="#A99BFF"/>
        </linearGradient>
        <filter id="softglow"><feGaussianBlur stdDeviation="2.4" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <circle cx="50" cy="50" r="34" fill="rgba(18,30,49,.55)" stroke="url(#orb)" stroke-width="1.5"/>
      <path d="M17 53 C28 44 39 40 51 41 C64 42 74 47 84 54" fill="none" stroke="url(#orb)" stroke-width="1.5" opacity=".8"/>
      <path d="M22 64 C34 58 45 56 56 57 C66 58 74 61 80 65" fill="none" stroke="#62D8F2" stroke-width="1" opacity=".52"/>
      <ellipse cx="50" cy="50" rx="43" ry="15" fill="none" stroke="#A99BFF" stroke-width="1.2"
        transform="rotate(-24 50 50)" opacity=".8"/>
      <g filter="url(#softglow)">
        <rect x="34" y="52" width="6" height="13" rx="2" fill="#62D8F2"/>
        <rect x="45" y="45" width="6" height="20" rx="2" fill="#64E6B1"/>
        <rect x="56" y="37" width="6" height="28" rx="2" fill="url(#signal)"/>
        <rect x="67" y="30" width="6" height="35" rx="2" fill="#A99BFF"/>
      </g>
      <path d="M29 70 C42 72 56 69 70 61" fill="none" stroke="#64E6B1" stroke-width="1.6" stroke-linecap="round"/>
      <circle cx="78" cy="31" r="3" fill="#64E6B1"/>
    </svg>
    """.splitlines()
    ).strip()
    st.markdown(
        f"""<div class="brand-header">
{logo}
<div>
<div class="brand-kicker">Retail intelligence / spatial command</div>
<div class="brand-title">RetailPulse Spatial</div>
<div class="brand-subtitle">Rossmann Multi-Horizon Demand &amp; Seasonal Intelligence</div>
</div>
</div>""",
        unsafe_allow_html=True,
    )


def _style_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,16,30,.36)",
        font={"family": "Inter, system-ui, sans-serif", "color": "#DCE6F3"},
        margin={"l": 18, "r": 18, "t": 68, "b": 22},
        hoverlabel={"bgcolor": "#111928", "bordercolor": "#35506A"},
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,.12)")
    figure.update_yaxes(gridcolor="rgba(255,255,255,.075)", zeroline=False)
    return figure


def _kpi_card(label: str, value: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(value)}</div>
          <div class="kpi-detail">{html.escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_seasonal_tab(data: dict[str, Any]) -> None:
    st.markdown('<div class="section-eyebrow">01 / Seasonal & segment intelligence</div>', unsafe_allow_html=True)
    daily = data["daily"]
    lower = daily["Date"].min().date()
    upper = daily["Date"].max().date()
    selected_range = st.slider(
        "Explore daily sales window",
        min_value=lower,
        max_value=upper,
        value=(lower, upper),
        format="YYYY-MM-DD",
        key="seasonal_date_range",
    )
    filtered_daily = daily.loc[
        daily["Date"].dt.date.between(selected_range[0], selected_range[1])
    ]
    if filtered_daily.empty:
        st.info("Choose a date range containing available daily observations.")
    else:
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=filtered_daily["Date"],
                y=filtered_daily["Sales"],
                name="Network sales",
                mode="lines",
                line={"color": "#62D8F2", "width": 2.5},
                fill="tozeroy",
                fillcolor="rgba(98,216,242,.09)",
                hovertemplate="%{x|%b %d, %Y}<br>Sales: %{y:,.0f}<extra></extra>",
            )
        )
        promo_days = filtered_daily.loc[filtered_daily["Promo"] > 0]
        holiday_days = filtered_daily.loc[filtered_daily["IsStateHoliday"] > 0]
        figure.add_trace(
            go.Scatter(
                x=promo_days["Date"],
                y=promo_days["Sales"],
                name="Promo active",
                mode="markers",
                marker={"color": "#A99BFF", "size": 6, "symbol": "circle"},
                customdata=promo_days["Promo"],
                hovertemplate="%{x|%b %d, %Y}<br>Sales: %{y:,.0f}<br>Promo share: %{customdata:.0%}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=holiday_days["Date"],
                y=holiday_days["Sales"],
                name="State holiday",
                mode="markers",
                marker={"color": "#64E6B1", "size": 9, "symbol": "diamond"},
                hovertemplate="%{x|%b %d, %Y}<br>Sales: %{y:,.0f}<extra></extra>",
            )
        )
        figure.update_layout(title="Daily network sales with promotion and holiday signals")
        figure.update_yaxes(title="Sales")
        st.plotly_chart(_style_figure(figure), width="stretch", theme=None)

    st.markdown("#### Promotion and holiday demand lift")
    store_types = data["store_type_lift"]["StoreType"].astype(str).tolist()
    assortments = data["assortment_lift"]["Assortment"].astype(str).tolist()
    store_col, assortment_col = st.columns(2)
    with store_col:
        selected_store_types = st.multiselect(
            "StoreType segments",
            options=store_types,
            default=store_types,
            key="store_type_segments",
        )
        segment_data = data["store_type_lift"].loc[
            data["store_type_lift"]["StoreType"].astype(str).isin(selected_store_types)
        ]
        if segment_data.empty:
            st.info("Select one or more store types to compare.")
        else:
            melted = segment_data.melt(
                id_vars="StoreType",
                value_vars=["Promo lift (%)", "Holiday lift (%)"],
                var_name="Driver",
                value_name="Sales lift (%)",
            )
            figure = px.bar(
                melted,
                x="StoreType",
                y="Sales lift (%)",
                color="Driver",
                barmode="group",
                color_discrete_map={"Promo lift (%)": "#A99BFF", "Holiday lift (%)": "#64E6B1"},
                title="Demand lift by StoreType",
            )
            figure.add_hline(y=0, line_color="rgba(255,255,255,.45)", line_width=1)
            st.plotly_chart(_style_figure(figure), width="stretch", theme=None)
    with assortment_col:
        selected_assortments = st.multiselect(
            "Assortment segments",
            options=assortments,
            default=assortments,
            key="assortment_segments",
        )
        segment_data = data["assortment_lift"].loc[
            data["assortment_lift"]["Assortment"].astype(str).isin(selected_assortments)
        ]
        if segment_data.empty:
            st.info("Select one or more assortment segments to compare.")
        else:
            melted = segment_data.melt(
                id_vars="Assortment",
                value_vars=["Promo lift (%)", "Holiday lift (%)"],
                var_name="Driver",
                value_name="Sales lift (%)",
            )
            figure = px.bar(
                melted,
                x="Assortment",
                y="Sales lift (%)",
                color="Driver",
                barmode="group",
                color_discrete_map={"Promo lift (%)": "#A99BFF", "Holiday lift (%)": "#64E6B1"},
                title="Demand lift by Assortment",
            )
            figure.add_hline(y=0, line_color="rgba(255,255,255,.45)", line_width=1)
            st.plotly_chart(_style_figure(figure), width="stretch", theme=None)


def _render_benchmark_tab(data: dict[str, Any], bundle: dict[str, Any]) -> None:
    st.markdown('<div class="section-eyebrow">02 / 42-day model benchmark</div>', unsafe_allow_html=True)
    forecasts = data["forecasts"]
    selected_models = st.multiselect(
        "Forecast models",
        options=DAILY_MODEL_COLUMNS,
        default=DAILY_MODEL_COLUMNS,
        key="benchmark_models",
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=forecasts["Date"],
            y=forecasts["Actual"],
            name="Actual",
            mode="lines+markers",
            line={"color": "#F4F7FC", "width": 2.8},
            marker={"size": 5},
        )
    )
    palette = {
        "SARIMA": "#62D8F2",
        "Prophet": "#A99BFF",
        "RandomForest": "#64E6B1",
        "GradientBoosting": "#FFB86B",
    }
    for model_name in selected_models:
        figure.add_trace(
            go.Scatter(
                x=forecasts["Date"],
                y=forecasts[model_name],
                name=model_name,
                mode="lines",
                line={"color": palette[model_name], "width": 1.8},
            )
        )
    figure.update_layout(title="42-Day Actual vs. Forecast")
    figure.update_yaxes(title="Daily sales")
    st.plotly_chart(_style_figure(figure), width="stretch", theme=None)

    st.markdown("#### Evaluation leaderboard")
    metric_config = {
        "MAE": st.column_config.NumberColumn("MAE", format="%,.0f"),
        "RMSE": st.column_config.NumberColumn("RMSE", format="%,.0f"),
        "WAPE (%)": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
        "Open-Day MAPE (%)": st.column_config.NumberColumn(
            "Open-Day MAPE (%)", format="%.2f%%"
        ),
        "R² Score": st.column_config.NumberColumn("R²", format="%.4f"),
    }
    st.dataframe(
        data["evaluation"][REQUIRED_METRICS],
        column_config=metric_config,
        hide_index=True,
        width="stretch",
    )

    winning_model = str(bundle["best_daily_model_name"])
    if winning_model not in forecasts.columns:
        raise ValueError(f"Winning model {winning_model} is not present in the forecast file")
    residuals = forecasts["Actual"] - forecasts[winning_model]
    residual_col, distribution_col = st.columns([1.35, 1])
    with residual_col:
        residual_figure = go.Figure(
            go.Scatter(
                x=forecasts["Date"],
                y=residuals,
                mode="lines+markers",
                marker={"color": "#FFB86B", "size": 5},
                line={"color": "#FFB86B", "width": 1.8},
                name="Actual - forecast",
            )
        )
        residual_figure.add_hline(y=0, line_color="rgba(255,255,255,.5)", line_dash="dash")
        residual_figure.update_layout(title=f"{winning_model} residuals over time")
        residual_figure.update_yaxes(title="Residual (sales units)")
        st.plotly_chart(
            _style_figure(residual_figure), width="stretch", theme=None
        )
    with distribution_col:
        distribution_figure = go.Figure(
            go.Histogram(
                x=residuals,
                nbinsx=16,
                marker_color="#A99BFF",
                marker_line_color="rgba(255,255,255,.35)",
                name="Residual distribution",
            )
        )
        distribution_figure.add_vline(
            x=float(residuals.mean()),
            line_color="#64E6B1",
            line_dash="dash",
            annotation_text=f"Mean {residuals.mean():,.0f}",
        )
        distribution_figure.update_layout(title=f"{winning_model} residual distribution")
        distribution_figure.update_xaxes(title="Actual - forecast")
        distribution_figure.update_yaxes(title="Days")
        st.plotly_chart(
            _style_figure(distribution_figure), width="stretch", theme=None
        )


def _render_simulator_tab(data: dict[str, Any], bundle: dict[str, Any]) -> None:
    st.markdown('<div class="section-eyebrow">03 / Store-level what-if simulator</div>', unsafe_allow_html=True)
    metadata = data["metadata"]
    store_ids = metadata.index.astype(int).tolist()
    controls, visualization = st.columns([0.85, 1.6], gap="large")
    with controls:
        st.markdown("#### Scenario controls")
        store_id = int(st.selectbox("Store ID", options=store_ids, index=0))
        promo = st.toggle("Promo active", value=False)
        state_holiday = st.toggle("State holiday", value=False)
        school_holiday = st.toggle("School holiday", value=False)
        horizon = st.slider("Forecast horizon (days)", 7, 28, 14, step=1)
        selected_metadata = metadata.loc[store_id]
        meta_columns = st.columns(2)
        meta_columns[0].metric("Store type", str(selected_metadata["StoreType"]))
        meta_columns[1].metric("Assortment", str(selected_metadata["Assortment"]))
        meta_columns[0].metric(
            "Competition distance",
            f"{selected_metadata['CompetitionDistance']:,.0f}",
        )
        meta_columns[1].metric("Promo2", "Active" if selected_metadata["Promo2"] else "Inactive")
        st.caption(
            "Operating weekdays are inferred from this store's recent active-day history; "
            "inferred closed dates receive zero sales."
        )
        run_forecast = st.button(
            "Run scenario forecast",
            type="primary",
            use_container_width=True,
        )

    scenario_signature = (
        store_id,
        bool(promo),
        bool(state_holiday),
        bool(school_holiday),
        int(horizon),
    )
    if run_forecast:
        try:
            scenario_result = forecast_store_scenario(
                data["cleaned"],
                bundle,
                store_id,
                horizon,
                promo,
                state_holiday,
                school_holiday,
            )
        except (KeyError, ValueError) as error:
            st.error(f"Unable to generate this scenario: {error}")
        else:
            st.session_state["retailpulse_scenario_signature"] = scenario_signature
            st.session_state["retailpulse_scenario_result"] = scenario_result

    with visualization:
        st.markdown("#### Historical trajectory and scenario")
        saved_signature = st.session_state.get("retailpulse_scenario_signature")
        saved_result = st.session_state.get("retailpulse_scenario_result")
        if saved_signature != scenario_signature or saved_result is None:
            st.info("Adjust the scenario controls, then run a forecast to see the projection.")
        else:
            forecast, open_weekdays, last_date = saved_result
            history = (
                data["cleaned"]
                .loc[data["cleaned"]["Store"] == store_id]
                .sort_values("Date")
                .tail(120)
            )
            first_forecast_trace = pd.DataFrame(
                {
                    "Date": [last_date],
                    "Sales": [float(history.iloc[-1]["Sales"])],
                }
            )
            forecast_line = pd.concat(
                [
                    first_forecast_trace,
                    forecast[["Date", "Forecast"]].rename(columns={"Forecast": "Sales"}),
                ],
                ignore_index=True,
            )
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=history["Date"],
                    y=history["Sales"],
                    mode="lines",
                    name="Historical open-day sales",
                    line={"color": "#62D8F2", "width": 2.2},
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=forecast_line["Date"],
                    y=forecast_line["Sales"],
                    mode="lines+markers",
                    name="Recursive scenario forecast",
                    line={"color": "#64E6B1", "width": 2.2, "dash": "dash"},
                    marker={"size": 5},
                )
            )
            figure.update_layout(title=f"Store {store_id} · {horizon}-day scenario")
            figure.update_yaxes(title="Sales")
            st.plotly_chart(_style_figure(figure), width="stretch", theme=None)
            st.caption(f"Inferred operating weekdays: {', '.join(open_weekdays)}")
            st.dataframe(
                forecast.rename(
                    columns={"Forecast": "Predicted sales", "Operating Day": "Operating day"}
                ),
                hide_index=True,
                width="stretch",
            )


def main() -> None:
    st.set_page_config(
        page_title="RetailPulse Spatial | Seasonal Demand Forecasting",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_spatial_css()

    required_files = [
        DATA_DIR / "daily_agg_sales.csv",
        DATA_DIR / "cleaned_store_sales.parquet",
        DATA_DIR / "test_forecasts.csv",
        DATA_DIR / "model_evaluation_summary.csv",
        MODEL_PATH,
    ]
    missing_files = [str(path.relative_to(ROOT)) for path in required_files if not path.is_file()]
    if missing_files:
        st.error(f"Required dashboard artifacts are missing: {', '.join(missing_files)}")
        st.info("Run notebook Modules 1–5 in order to generate the required data and model artifacts.")
        st.stop()

    try:
        file_signature = tuple(path.stat().st_mtime_ns for path in required_files)
        data = load_dashboard_data(str(ROOT), file_signature[:-1])
        bundle = load_model_bundle(str(MODEL_PATH), file_signature[-1])
    except (FileNotFoundError, ImportError, OSError, ValueError) as error:
        st.error(f"Dashboard data/model validation failed: {error}")
        st.stop()

    _render_brand_header()
    daily = data["daily"]
    evaluation = data["evaluation"]
    champion_name = str(bundle["best_daily_model_name"])
    champion_rows = evaluation.loc[evaluation["Model"] == champion_name]
    if champion_rows.empty:
        st.error(f"No evaluation metrics are available for champion model {champion_name}.")
        st.stop()
    champion_wape = float(champion_rows.iloc[0]["WAPE (%)"])
    promo_means = data["cleaned"].groupby("Promo", observed=True)["Sales"].mean()
    promo_lift = (promo_means.loc[1] / promo_means.loc[0] - 1) * 100
    active_context = float(daily["ActiveStoreCount"].mean())

    kpi_columns = st.columns(4, gap="medium")
    kpis = [
        ("Avg Network Daily Sales", f"{daily['Sales'].mean() / 1_000_000:.2f}M", f"{active_context:,.0f} active stores/day"),
        ("Champion Model", champion_name, "multi-step recursive"),
        ("Holdout WAPE", f"{champion_wape:.2f}%", "42-day chronological holdout"),
        ("Promo Demand Lift", f"{promo_lift:+.1f}%", "active-store sales uplift"),
    ]
    for column, (label, value, detail) in zip(kpi_columns, kpis):
        with column:
            _kpi_card(label, value, detail)

    st.markdown("<div style='height:1.35rem'></div>", unsafe_allow_html=True)
    seasonal_tab, benchmark_tab, simulator_tab = st.tabs(
        [
            "Seasonal & Segment Intelligence",
            "42-Day Model Benchmark & Residuals",
            "Store-Level What-If Simulator",
        ]
    )
    with seasonal_tab:
        _render_seasonal_tab(data)
    with benchmark_tab:
        _render_benchmark_tab(data, bundle)
    with simulator_tab:
        _render_simulator_tab(data, bundle)

    st.sidebar.markdown("### RetailPulse Spatial")
    st.sidebar.caption(
        "Rossmann historical data · 2013–2015\n\n"
        "42-day holdout · recursive store scenarios"
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Scenario estimates are exploratory projections, not live sales guidance.")


if __name__ == "__main__":
    main()
