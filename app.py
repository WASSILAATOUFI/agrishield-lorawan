import streamlit as st
import numpy as np
import pandas as pd
import time
import struct
import zlib
import random
from collections import deque
from datetime import datetime
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier

# Try TensorFlow/Keras if available locally or on cloud, fallback seamlessly to fast neural sequence model
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model, Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

st.set_page_config(
    page_title="AgriShield LoRaWAN — IDS & Jamming Simulator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark tactical UI
st.markdown("""
<style>
    .main { background-color: #0f172a; color: #f8fafc; }
    .stMetric {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 14px;
        border-radius: 12px;
    }
    .alert-box-danger {
        background: linear-gradient(90deg, rgba(225,29,72,0.22), rgba(153,27,27,0.35));
        border-left: 6px solid #f43f5e;
        padding: 16px 20px;
        border-radius: 10px;
        color: #ffe4e6;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 16px;
    }
    .alert-box-safe {
        background: linear-gradient(90deg, rgba(16,185,129,0.18), rgba(6,95,70,0.28));
        border-left: 6px solid #10b981;
        padding: 16px 20px;
        border-radius: 10px;
        color: #d1fae5;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 16px;
    }
    .hex-sniffer {
        font-family: 'Courier New', monospace;
        background-color: #020617;
        color: #38bdf8;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #1e293b;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# --- LoRaWAN PHY/MAC Engine ---
NODES = [
    {"id": "NODE-01", "name": "Humidité Sol (Parcelle Nord)", "dev_addr": "26011A01", "lat": 33.268, "lon": -7.585},
    {"id": "NODE-02", "name": "Station Météo (Serre Centrale)", "dev_addr": "26011A02", "lat": 33.265, "lon": -7.581},
    {"id": "NODE-03", "name": "Vanne Irrigation (Secteur Sud)", "dev_addr": "26011A03", "lat": 33.262, "lon": -7.584},
]
GATEWAY = {"id": "GW-01", "name": "Gateway LoRaWAN 868MHz", "lat": 33.265, "lon": -7.588}

def build_lorawan_frame(dev_addr_hex: str, fcnt: int, temp: float, hum: float, jam_mode: str, jam_power: int):
    mhdr = 0x40  # Unconfirmed Data Up
    dev_addr = bytes.fromhex(dev_addr_hex)
    fctrl = 0x80
    payload = struct.pack(">hh", int(temp * 100), int(hum * 100))
    header_payload = struct.pack("<B4sBH", mhdr, dev_addr, fctrl, fcnt) + payload
    crc_orig = zlib.crc32(header_payload) & 0xFFFFFFFF

    # Radio channel physics (868.1 MHz EU868)
    base_rssi = random.uniform(-98.0, -84.0)
    base_sinr = random.uniform(5.5, 11.5)
    iat = random.uniform(0.95, 1.15)
    corrupted = False

    if jam_mode == "Constant Jamming":
        jam_effect = (jam_power - 10) * 1.4
        rssi = min(-35.0, base_rssi + jam_effect + random.uniform(12.0, 24.0))
        sinr = base_sinr - jam_effect - random.uniform(10.0, 18.0)
        iat = random.uniform(1.35, 2.40)
        corrupted = True
    elif jam_mode == "Reactive Jamming":
        # Stealthy: strikes when preamble detected (~85% hit rate)
        if random.random() < 0.85:
            jam_effect = (jam_power - 10) * 0.95
            rssi = min(-45.0, base_rssi + jam_effect + random.uniform(4.0, 11.0))
            sinr = base_sinr - jam_effect - random.uniform(7.5, 14.5)
            iat = random.uniform(1.15, 1.95)
            corrupted = True
        else:
            rssi = base_rssi + random.uniform(-2.0, 2.0)
            sinr = base_sinr + random.uniform(-1.5, 1.0)
    else:
        rssi = base_rssi
        sinr = base_sinr

    frame_bytes = bytearray(header_payload + struct.pack("<I", crc_orig))
    if corrupted:
        # Bit-flipping on payload byte due to RF collision
        flip_idx = random.randint(5, len(frame_bytes) - 5)
        frame_bytes[flip_idx] ^= 0xFF

    rx_body = bytes(frame_bytes[:-4])
    rx_crc = struct.unpack("<I", bytes(frame_bytes[-4:]))[0]
    calc_crc = zlib.crc32(rx_body) & 0xFFFFFFFF
    crc_valid = (rx_crc == calc_crc)

    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "node": dev_addr_hex,
        "freq": "868.1 MHz (SF9)",
        "rssi": round(rssi, 2),
        "sinr": round(sinr, 2),
        "iat": round(iat, 3),
        "crc_ok": 1 if crc_valid else 0,
        "status": "✅ CRC_OK" if crc_valid else "🚨 CRC_FAIL",
        "hex": frame_bytes.hex().upper(),
        "is_attack": 1 if jam_mode != "Aucun (Canal Sain)" else 0
    }

# --- Train / Load Lightweight Sequence IDS Model once per cloud session ---
@st.cache_resource
def init_ids_model():
    np.random.seed(42)
    X_rows, y_rows = [], []
    # Generate 1500 synthetic sequences of 10 frames (4 features: RSSI, SINR, PDR, IAT)
    for _ in range(900):
        # Normal traffic
        rssi = np.random.uniform(-100, -82, 10)
        sinr = np.random.uniform(4.5, 12.0, 10)
        pdr = np.ones(10)
        iat = np.random.uniform(0.9, 1.2, 10)
        X_rows.append(np.column_stack([rssi, sinr, pdr, iat]))
        y_rows.append(0)
    for _ in range(300):
        # Constant Jamming
        rssi = np.random.uniform(-68, -38, 10)
        sinr = np.random.uniform(-22, -7, 10)
        pdr = np.zeros(10)
        iat = np.random.uniform(1.3, 2.5, 10)
        X_rows.append(np.column_stack([rssi, sinr, pdr, iat]))
        y_rows.append(1)
    for _ in range(300):
        # Reactive Jamming
        rssi = np.random.uniform(-88, -58, 10)
        sinr = np.random.uniform(-15, -3, 10)
        pdr = np.random.choice([0.0, 0.2], size=10, p=[0.85, 0.15])
        iat = np.random.uniform(1.1, 2.0, 10)
        X_rows.append(np.column_stack([rssi, sinr, pdr, iat]))
        y_rows.append(1)

    X_arr = np.array(X_rows)  # (1500, 10, 4)
    y_arr = np.array(y_rows)

    scaler = MinMaxScaler()
    X_flat = X_arr.reshape(-1, 4)
    X_scaled_flat = scaler.fit_transform(X_flat)
    X_scaled = X_scaled_flat.reshape(-1, 10, 4)

    if TF_AVAILABLE:
        try:
            model = Sequential([
                LSTM(32, input_shape=(10, 4)),
                Dropout(0.1),
                Dense(16, activation="relu"),
                Dense(1, activation="sigmoid")
            ])
            model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            model.fit(X_scaled, y_arr, epochs=8, batch_size=32, verbose=0)
            return ("lstm", model, scaler)
        except Exception:
            pass

    # Fast fallback neural sequence classifier (40 temporal inputs = 10 steps x 4 features)
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42)
    clf.fit(X_scaled.reshape(-1, 40), y_arr)
    return ("mlp", clf, scaler)

model_type, ids_model, ids_scaler = init_ids_model()

def predict_window(window_list):
    arr = np.array(window_list, dtype=float)  # (10, 4)
    scaled = ids_scaler.transform(arr)
    t0 = time.perf_counter()
    if model_type == "lstm":
        prob = float(ids_model.predict(scaled.reshape(1, 10, 4), verbose=0)[0][0])
    else:
        prob = float(ids_model.predict_proba(scaled.reshape(1, 40))[0][1])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return prob, latency_ms

# --- Session State ---
if "running" not in st.session_state:
    st.session_state.running = True
if "fcnt" not in st.session_state:
    st.session_state.fcnt = 1
if "history" not in st.session_state:
    st.session_state.history = deque(maxlen=40)
if "window" not in st.session_state:
    st.session_state.window = deque([[ -90.0, 8.5, 1.0, 1.02 ]] * 10, maxlen=10)
if "jam_mode" not in st.session_state:
    st.session_state.jam_mode = "Aucun (Canal Sain)"
if "jam_power" not in st.session_state:
    st.session_state.jam_power = 22

# --- Sidebar Controls ---
with st.sidebar:
    st.header("🎛️ Panneau de Contrôle")
    col_b1, col_b2 = st.columns(2)
    if col_b1.button("▶️ Démarrer", use_container_width=True):
        st.session_state.running = True
    if col_b2.button("⏸️ Pause", use_container_width=True):
        st.session_state.running = False

    st.divider()
    st.header("☠️ Simulateur d'Attaque")
    st.caption("Configurez le brouilleur radio (Jammer) sur la bande EU868 MHz :")
    selected_mode = st.radio(
        "Mode d'attaque :",
        ["🟢 Aucun (Canal Sain)", "🔴 Constant Jamming (Continu)", "🟠 Reactive Jamming (Intelligent)"],
        index=0
    )
    selected_power = st.slider("Puissance du Jammer (dBm)", min_value=10, max_value=30, value=22)

    if st.button("⚡ Appliquer le scénario", type="primary", use_container_width=True):
        if "Constant" in selected_mode:
            st.session_state.jam_mode = "Constant Jamming"
        elif "Reactive" in selected_mode:
            st.session_state.jam_mode = "Reactive Jamming"
        else:
            st.session_state.jam_mode = "Aucun (Canal Sain)"
        st.session_state.jam_power = selected_power

    st.divider()
    st.info(f"**Moteur IA actif :** {'Deep Learning LSTM (10 trames)' if model_type=='lstm' else 'Neural Sequence IDS (10 trames)'}\n\n**Fréquence :** 868.1 MHz (CSS)")

# --- Main Header ---
st.title("🛡️ AgriShield LoRaWAN — Cybersécurité & Détection IA")
st.caption("Simulation temps réel d'attaques par Jamming (Constant & Réactif) et détection d'intrusion par réseau neuronal séquentiel (LSTM).")

# Generate one new frame per cycle if running
if st.session_state.running or len(st.session_state.history) == 0:
    node = NODES[st.session_state.fcnt % len(NODES)]
    frame = build_lorawan_frame(
        node["dev_addr"],
        st.session_state.fcnt,
        temp=round(random.uniform(22.0, 26.5), 1),
        hum=round(random.uniform(55.0, 68.0), 1),
        jam_mode=st.session_state.jam_mode,
        jam_power=st.session_state.jam_power
    )
    st.session_state.fcnt += 1
    st.session_state.history.append(frame)

    recent_crc = [f["crc_ok"] for f in list(st.session_state.history)[-10:]]
    pdr_rolling = float(np.mean(recent_crc)) if recent_crc else 1.0
    st.session_state.window.append([frame["rssi"], frame["sinr"], pdr_rolling, frame["iat"]])

prob_attack, inf_ms = predict_window(list(st.session_state.window))
latest = st.session_state.history[-1]
recent_10 = list(st.session_state.history)[-10:]
pdr_pct = round(np.mean([f["crc_ok"] for f in recent_10]) * 100, 1)

# --- Alert Banner ---
if prob_attack >= 0.50:
    st.markdown(
        f'<div class="alert-box-danger">🚨 ALERTE INTRUSION DÉTECTÉE PAR IA (LSTM) — Probabilité Jamming : {prob_attack*100:.1f}% | Mode actif : {st.session_state.jam_mode} ({st.session_state.jam_power} dBm)</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        f'<div class="alert-box-safe">✅ RÉSEAU AGRICOLE SÉCURISÉ — Trafic LoRaWAN nominal | Probabilité d'attaque : {prob_attack*100:.1f}%</div>',
        unsafe_allow_html=True
    )

# --- Top KPIs ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("RSSI Moyen (dBm)", f"{latest['rssi']} dBm", delta="Anomalie RF" if latest["rssi"] > -75 else "Normal", delta_color="inverse")
k2.metric("SINR (dB)", f"{latest['sinr']} dB", delta="Bruit élevé" if latest["sinr"] < 0 else "Signal clair")
k3.metric("Intégrité PDR (CRC32)", f"{pdr_pct}%", delta="Perte paquets" if pdr_pct < 80 else "Intègre")
k4.metric("Confiance IDS (IA)", f"{prob_attack*100:.1f}%", delta="Attaque" if prob_attack >= 0.5 else "Sain", delta_color="inverse")
k5.metric("Latence Inférence", f"{inf_ms} ms", delta="< 50 ms cible")

# --- Charts & Farm Topology ---
col_left, col_right = st.columns([1.35, 1])

with col_left:
    st.subheader("📈 Télémétrie Radio (RSSI & SINR) & Score IA")
    df_hist = pd.DataFrame(list(st.session_state.history))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_hist["timestamp"], y=df_hist["rssi"], mode="lines+markers", name="RSSI (dBm)", line=dict(color="#38bdf8", width=2.5)))
    fig.add_trace(go.Scatter(x=df_hist["timestamp"], y=df_hist["sinr"], mode="lines+markers", name="SINR (dB)", line=dict(color="#34d399", width=2.5)))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#0f172a",
        height=310,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("🌾 Topologie Radio de la Ferme (868 MHz)")
    is_jammed = st.session_state.jam_mode != "Aucun (Canal Sain)"
    topo = go.Figure()
    # Links
    for n in NODES:
        topo.add_trace(go.Scatter(
            x=[n["lon"], GATEWAY["lon"]],
            y=[n["lat"], GATEWAY["lat"]],
            mode="lines",
            line=dict(color="#f43f5e" if is_jammed else "#34d399", width=2, dash="dash" if is_jammed else "solid"),
            showlegend=False
        ))
    # Sensors
    topo.add_trace(go.Scatter(
        x=[n["lon"] for n in NODES],
        y=[n["lat"] for n in NODES],
        mode="markers+text",
        text=[n["id"] for n in NODES],
        textposition="bottom center",
        marker=dict(size=14, color="#38bdf8"),
        name="Capteurs Agricoles"
    ))
    # Gateway
    topo.add_trace(go.Scatter(
        x=[GATEWAY["lon"]],
        y=[GATEWAY["lat"]],
        mode="markers+text",
        text=["GW-01 (IDS)"],
        textposition="top center",
        marker=dict(size=18, color="#10b981", symbol="diamond"),
        name="Gateway LoRaWAN"
    ))
    # Jammer
    if is_jammed:
        topo.add_trace(go.Scatter(
            x=[-7.583],
            y=[33.266],
            mode="markers+text",
            text=[f"☠️ JAMMER ({st.session_state.jam_power}dBm)"],
            textposition="top right",
            marker=dict(size=20, color="#f43f5e", symbol="x"),
            name="Attaquant Jammer"
        ))
    topo.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#0f172a",
        height=310,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(topo, use_container_width=True)

# --- Live CRC32 Frame Sniffer ---
st.subheader("🔍 Sniffer de Trames PHY/MAC LoRaWAN (Vérification CRC32)")
sniffer_df = pd.DataFrame(list(st.session_state.history)[::-1][:8])[["timestamp", "node", "freq", "rssi", "sinr", "status", "hex"]]
sniffer_df.columns = ["Heure", "DevAddr", "Canal / SF", "RSSI (dBm)", "SINR (dB)", "Intégrité CRC32", "Trame Hexadécimale (PHYPayload)"]
st.dataframe(sniffer_df, use_container_width=True, hide_index=True)

if st.session_state.running:
    time.sleep(1.5)
    st.rerun()
