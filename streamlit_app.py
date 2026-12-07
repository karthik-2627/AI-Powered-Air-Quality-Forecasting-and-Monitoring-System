"""Interactive air-quality analysis and forecasting dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from air_quality import ai_guidance, correlation_insights, forecast_ahead, normalize_data, train_models

ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "sample_air_quality.csv"
CHART_HEIGHT = 370

st.set_page_config(
    page_title="Air quality forecast lab",
    page_icon=":material/air:",
    layout="wide",
)


@st.cache_data(ttl="1h", show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    return normalize_data(pd.read_csv(SAMPLE_PATH))


@st.cache_data(ttl="6h", max_entries=4, show_spinner="Training and evaluating the models…")
def cached_training(data: pd.DataFrame):
    return train_models(data)


def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    recent = history.tail(24 * 7)[["timestamp", "aqi_proxy"]].rename(columns={"aqi_proxy": "Observed"})
    recent["Forecast"] = None
    projected = forecast.rename(columns={"aqi_forecast": "Forecast"}).copy()
    projected["Observed"] = None
    chart_data = pd.concat(
        [recent, projected[["timestamp", "Observed", "Forecast"]]], ignore_index=True
    )
    return {
        "dataset": {"source": chart_data},
        "tooltip": {"trigger": "axis"},
        "legend": {"data": ["Observed", "Forecast"]},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "name": "AQI / proxy points", "min": 0},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {
                "type": "line",
                "name": "Observed",
                "showSymbol": False,
                "encode": {"x": "timestamp", "y": "Observed"},
            },
            {
                "type": "line",
                "name": "Forecast",
                "showSymbol": True,
                "symbolSize": 5,
                "lineStyle": {"type": "dashed", "width": 2},
                "encode": {"x": "timestamp", "y": "Forecast"},
            },
        ],
    }


def correlation_chart(insights: pd.DataFrame) -> dict:
    return {
        "dataset": {"source": insights},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "value", "min": -1, "max": 1},
        "yAxis": {"type": "category", "inverse": True},
        "series": [
            {
                "type": "bar",
                "encode": {"x": "Correlation with AQI", "y": "Feature"},
                "barMaxWidth": 24,
            }
        ],
    }


with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Air quality forecast lab", icon=":material/air:", anchor=False)
        st.caption("Explore pollution patterns, compare forecast models, and review an explainable monitoring summary.")

with st.sidebar:
    st.subheader("Project controls")
    source = st.segmented_control(
        "Data source",
        ["Sample data", "Upload CSV"],
        default="Sample data",
        required=True,
        key="data_source",
    )
    uploaded_file = None
    if source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload hourly air-quality readings", type=["csv"])
        st.caption("Required columns: timestamp and aqi (or aqi_proxy). Optional pollutant/weather columns power the data insights.")

    model_name = st.segmented_control(
        "Forecast model",
        ["Random forest", "Deep learning (MLP)"],
        default="Random forest",
        required=True,
        key="forecast_model",
    )
    horizon = st.slider("Forecast horizon (hours)", min_value=6, max_value=72, value=24, step=6)

try:
    if source == "Upload CSV":
        if uploaded_file is None:
            st.info("Upload a CSV to begin, or switch to sample data for a guided demo.", title="Choose a data source")
            st.stop()
        source_data = pd.read_csv(uploaded_file)
        data = normalize_data(source_data)
        is_sample = False
    else:
        data = load_sample_data()
        is_sample = True
except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
    st.error(str(error), title="Could not load the selected data")
    st.stop()

st.caption(
    f"{len(data):,} hourly records · {data['timestamp'].min():%Y-%m-%d %H:%M} to "
    f"{data['timestamp'].max():%Y-%m-%d %H:%M} UTC · "
    + ("synthetic AQI proxy demo data" if is_sample else "uploaded AQI readings")
)

with st.container(border=True):
    st.markdown("**Data science snapshot**")
    st.caption("Use the charts and correlations to understand what the selected dataset contains before interpreting its forecast.")

try:
    training = cached_training(data)
    selected_model = training["models"][model_name]
    forecast = forecast_ahead(selected_model, data, training["feature_columns"], horizon)
except ValueError as error:
    st.error(str(error), title="The selected dataset is too short to train")
    st.stop()

guidance = ai_guidance(data, forecast)
latest = float(data["aqi_proxy"].iloc[-1])
next_value = float(forecast["aqi_forecast"].iloc[0])
selected_mae = float(training["metrics"].set_index("Model").loc[model_name, "MAE (points)"])

st.subheader("Forecast overview")
with st.container(horizontal=True):
    st.metric("Latest AQI / proxy", f"{latest:.1f}", border=True)
    st.metric("Next-hour forecast", f"{next_value:.1f}", f"{next_value - latest:+.1f} points", border=True)
    st.metric("Peak in selected horizon", f"{guidance['peak']:.1f}", str(guidance["peak_time"]), border=True)
    st.metric("Holdout MAE", f"{selected_mae:.2f} points", model_name, border=True)

forecast_col, guide_col = st.columns([3, 2])
with forecast_col.container(border=True, height="stretch"):
    st.markdown("**Recent readings and forecast**")
    st.caption(f"The model projects {horizon} hours recursively from the latest reading.")
    st.echarts_chart(
        forecast_chart(data, forecast),
        height=CHART_HEIGHT,
        key="aqi_forecast_chart",
        alt="Observed air quality readings for the latest week followed by the selected model forecast",
    )
with guide_col.container(border=True, height="stretch"):
    st.markdown("**AI decision-support summary**")
    st.metric("Forecast direction", str(guidance["trend"]), f"{float(guidance['change']):+.1f} points over horizon", border=True)
    st.info(str(guidance["prompt"]), title="Monitoring prompt")
    st.caption("The summary uses explicit trend rules; it does not diagnose health risk or replace local agency guidance.")

left_col, right_col = st.columns(2)
with left_col.container(border=True, height="stretch"):
    st.markdown("**Model comparison**")
    st.caption("Chronological holdout evaluation; lower MAE and RMSE are better.")
    st.dataframe(
        training["metrics"],
        hide_index=True,
        alt="Holdout error comparison for the persistence, random forest, and deep neural network forecasts",
        column_config={
            "MAE (points)": st.column_config.NumberColumn(format="%.2f"),
            "RMSE (points)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(f"Training rows: {training['train_rows']:,} · Holdout rows: {training['test_rows']:,}")
with right_col.container(border=True, height="stretch"):
    st.markdown("**Pollutant and weather relationships**")
    insights = correlation_insights(data)
    if insights.empty:
        st.info("Upload optional numeric pollutant or weather columns to see correlations.")
    else:
        st.echarts_chart(
            correlation_chart(insights.head(8)),
            height=CHART_HEIGHT,
            alt="Correlation of available pollutant and weather features with the AQI target; correlation does not imply causation",
        )
        st.caption("Correlations describe this dataset and do not show cause and effect.")

with st.container(horizontal=True, vertical_alignment="center"):
    st.download_button(
        "Download forecast CSV",
        data=forecast.to_csv(index=False).encode("utf-8"),
        file_name="air_quality_forecast.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.caption("Educational prototype. The bundled sample uses a synthetic AQI proxy, not an official AQI calculation.")

with st.expander("Project method and limitations"):
    st.markdown(
        """
        - **Data science:** hourly cleaning, time-series exploration, and pollutant/weather correlations.
        - **Machine learning:** a random-forest regression model forecasts one hour ahead from recent AQI lags and calendar cycles.
        - **Deep learning:** a three-hidden-layer multilayer perceptron learns the same forecasting task; the chart lets you compare its holdout error with the forest and a persistence baseline.
        - **AI application:** a transparent rule layer summarizes the projected trend and provides a monitoring prompt.

        The multi-hour forecast is recursive, so uncertainty grows with the horizon. Weather is used for exploration when supplied, but this starter model does not rely on future weather forecasts. For operational or public-health use, validate with local monitoring data, local AQI definitions, domain review, and an appropriate uncertainty method.
        """
    )
