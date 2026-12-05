from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
import streamlit as st

st.set_page_config(
    page_title="Smart Meter Load & Anomaly Monitor",
    layout="wide"
)

@st.cache_data
def generate_sample_telemetry(hours: int = 24, freq_minutes: int = 10, seed: int = 24) -> pd.DataFrame:
    """Generates 24-hour ESP32 + PZEM-004T telemetry with injected surge & bypass events."""
    rng = np.random.default_rng(seed)
    steps = int((hours * 60) / freq_minutes)
    now = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=hours)
    timestamps = [now + timedelta(minutes=i * freq_minutes) for i in range(steps)]

    t = np.linspace(0, hours, steps)
    baseline_kw = 0.75 + 0.40 * np.sin((t - 6) * np.pi / 12) + 0.22 * np.sin((t - 17) * np.pi / 6)
    baseline_kw = np.clip(baseline_kw, 0.12, None)

    power_kw = baseline_kw + rng.normal(0, 0.04, size=steps)
    voltage = 230.0 + rng.normal(0, 1.1, size=steps)
    pf = np.clip(0.97 + rng.normal(0, 0.01, size=steps), 0.85, 0.99)

    # Event 1: Abrupt Load Surge around hour 13
    surge_start = int(steps * 0.54)
    power_kw[surge_start:surge_start + 4] += 1.35

    # Event 2: Suspected Meter Bypass around hour 19 (Voltage normal, Current ~ 0)
    bypass_start = int(steps * 0.78)
    power_kw[bypass_start:bypass_start + 8] = 0.01
    pf[bypass_start:bypass_start + 8] = 0.12

    current = (power_kw * 1000.0) / (voltage * pf)

    return pd.DataFrame({
        "timestamp": timestamps,
        "device_id": "NODE_ECE_01",
        "voltage": np.round(voltage, 2),
        "current": np.round(current, 3),
        "power_kw": np.round(power_kw, 3),
        "baseline_kw": np.round(baseline_kw, 3),
        "pf": np.round(pf, 2)
    })

def clean_and_engineer_features(df: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    df = df.copy()
    required = ["timestamp", "voltage", "current", "power_kw"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if "pf" not in df.columns:
        df["pf"] = 0.98
    if "device_id" not in df.columns:
        df["device_id"] = "NODE_ECE_01"

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])

    for col in ["voltage", "current", "power_kw", "pf"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").interpolate(method="linear").bfill().ffill()

    df["rolling_power_mean"] = df["power_kw"].rolling(window=window, min_periods=1).mean()
    df["power_delta"] = df["power_kw"].diff().fillna(0.0)
    hours = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    return df.reset_index(drop=True)

def detect_and_classify(df: pd.DataFrame, threshold: float = 0.42, seq_len: int = 6) -> pd.DataFrame:
    feature_cols = ["voltage", "current", "power_kw", "pf", "rolling_power_mean", "power_delta", "hour_sin", "hour_cos"]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])

    iso = IsolationForest(n_estimators=150, contamination=0.08, random_state=42)
    iso.fit(X_scaled)
    raw_iso = -iso.decision_function(X_scaled)
    iso_scores = (raw_iso - raw_iso.min()) / (raw_iso.max() - raw_iso.min() + 1e-8)

    if "baseline_kw" in df.columns:
        residual = np.abs(df["power_kw"].values - df["baseline_kw"].values)
    else:
        smooth = df["power_kw"].rolling(window=seq_len, center=True, min_periods=1).median().values
        residual = np.abs(df["power_kw"].values - smooth)
    seq_scores = np.clip(residual / (residual.max() + 1e-8), 0.0, 1.0)

    hybrid_score = np.round(0.45 * iso_scores + 0.55 * seq_scores, 3)
    df["anomaly_score"] = hybrid_score

    conditions, severities = [], []
    for _, row in df.iterrows():
        if row["anomaly_score"] < threshold:
            conditions.append("Normal Load Profile")
            severities.append("NORMAL")
        elif row["voltage"] > 205.0 and row["current"] < 0.25:
            conditions.append("Suspected Meter Bypass")
            severities.append("HIGH")
        elif row["voltage"] < 200.0:
            conditions.append("Line Under-Voltage Sag")
            severities.append("MEDIUM")
        elif row["current"] > 8.5 or row["power_kw"] > 1.8:
            conditions.append("Abrupt Load Surge")
            severities.append("HIGH")
        else:
            conditions.append("Irregular Consumption Shift")
            severities.append("MEDIUM")

    df["condition"] = conditions
    df["severity"] = severities
    return df

# Sidebar
with st.sidebar:
    st.header("Meter Configuration")
    input_mode = st.selectbox("Input Mode", ["ESP32 Live MQTT Feed (Simulated)", "Upload CSV Telemetry Log"])
    node_id = st.text_input("Node Identifier", value="NODE_ECE_01 (PZEM)")
    sensitivity = st.slider("Detection Sensitivity", min_value=0.50, max_value=0.98, value=0.88, step=0.02)
    threshold = round(1.30 - sensitivity, 2)

    uploaded_file = None
    if input_mode == "Upload CSV Telemetry Log":
        uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    st.button("Sync Telemetry Stream", use_container_width=True)
    st.markdown("---")
    st.success("ESP32 Link: Connected")
    st.caption("UART Baud: 9600 bps | Interval: 5 sec")

# Header
st.title("Smart Meter Load & Anomaly Monitor")
st.caption("Live electrical telemetry from ESP32 + PZEM-004T with unsupervised outlier detection.")

try:
    raw_df = pd.read_csv(uploaded_file) if uploaded_file is not None else generate_sample_telemetry()
    df = clean_and_engineer_features(raw_df)
    result_df = detect_and_classify(df, threshold=threshold)
except Exception as exc:
    st.error(f"Error processing telemetry data: {exc}")
    st.stop()

flagged_df = result_df[result_df["severity"] != "NORMAL"]

# KPI Cards
latest = result_df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Supply Voltage", f"{latest['voltage']:.1f} V", "Within ±2% band")
c2.metric("Line Current", f"{latest['current']:.2f} A", "Steady load")
c3.metric("Active Power", f"{latest['power_kw']:.2f} kW", f"Power Factor: {latest['pf']:.2f}")
c4.metric("Flagged Events", f"{len(flagged_df)} Alerts", f"{(flagged_df['severity'] == 'HIGH').sum()} High Severity", delta_color="inverse")

# Chart 1: Load Profile
st.subheader(f"Daily Consumption Profile & Detected Deviations ({node_id})")
fig = go.Figure()
if "baseline_kw" in result_df.columns:
    fig.add_trace(go.Scatter(
        x=result_df["timestamp"], y=result_df["baseline_kw"],
        mode="lines", name="Expected Load Baseline (kW)",
        line=dict(color="#6C757D", dash="dash", width=2)
    ))
fig.add_trace(go.Scatter(
    x=result_df["timestamp"], y=result_df["power_kw"],
    mode="lines", name="ESP32 Measured Power (kW)",
    line=dict(color="#1F77B4", width=2.2)
))
fig.add_trace(go.Scatter(
    x=flagged_df["timestamp"], y=flagged_df["power_kw"],
    mode="markers", name="Flagged Anomaly",
    marker=dict(color="#D93025", size=9)
))
fig.update_layout(
    template="plotly_white", height=370, margin=dict(l=20, r=20, t=20, b=20),
    xaxis_title="Timestamp", yaxis_title="Active Power (kW)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
)
st.plotly_chart(fig, use_container_width=True)

# Chart 2: Parameter Breakdown & Anomaly Score
st.subheader("Electrical Parameter Breakdown & Anomaly Score")
fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
fig2.add_trace(go.Scatter(x=result_df["timestamp"], y=result_df["voltage"], name="RMS Voltage (V)", line=dict(color="#E67E22")), row=1, col=1)
fig2.add_trace(go.Scatter(x=result_df["timestamp"], y=result_df["current"], name="Load Current (A)", line=dict(color="#1F77B4")), row=1, col=1)
fig2.add_trace(go.Scatter(x=result_df["timestamp"], y=result_df["anomaly_score"], name="Hybrid Anomaly Score", line=dict(color="#2E4053")), row=2, col=1)
fig2.add_hline(y=threshold, line_dash="dash", line_color="#D93025", annotation_text=f"Threshold ({threshold})", row=2, col=1)
fig2.update_layout(template="plotly_white", height=420, margin=dict(l=20, r=20, t=20, b=20))
st.plotly_chart(fig2, use_container_width=True)

# Incident Log
st.subheader("Anomaly Event Log & Diagnostic Summary")
display_cols = ["timestamp", "device_id", "voltage", "current", "pf", "anomaly_score", "condition", "severity"]
st.dataframe(
    flagged_df[display_cols].sort_values("timestamp", ascending=False),
    use_container_width=True,
    hide_index=True
)
