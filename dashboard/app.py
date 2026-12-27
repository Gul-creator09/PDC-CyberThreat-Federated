import os
import subprocess
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ROYAL = "#2B3E4F"

st.set_page_config(page_title="Federated Cyber Threat Detection",
                   page_icon="🛡️", layout="wide")

# ---------- Style: slate blue palette ----------
st.markdown("""
<style>
.stApp {background: #F0F4F8;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #2B3E4F;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {color: white !important;}
h2, h3, p, [data-testid="stWidgetLabel"] * {color: #2B3E4F;}
[data-baseweb="select"] * {color: #2B3E4F !important;}
[data-baseweb="select"] > div {background: white;}
.hero {padding: 26px 32px; border-radius: 16px; margin-bottom: 20px;
       background: linear-gradient(120deg, #2B3E4F, #7992A8);}
.hero h1, .hero p {color: white !important;}
.hero h1 {margin: 0; padding: 0; font-size: 2.1rem;}
.hero p {margin: 6px 0 0 0;}
[data-testid="stMetric"] {background: white; border: 1px solid #C5D1DB; border-left: 6px solid #7992A8; border-radius: 14px; padding: 14px 18px;}
[data-testid="stMetric"] * {color: #2B3E4F !important;}
.stButton button {background: #C5D1DB; border: 2px solid #C5D1DB;
       border-radius: 10px; width: 100%; font-weight: 700;}
.stButton button p {color: #2B3E4F !important;}

/* Menu hide button (inside sidebar) and show button (top left) */
[data-testid="stSidebarCollapseButton"] {visibility: visible !important; display: inline !important;}
[data-testid="stSidebarCollapseButton"] button {background: white; border-radius: 8px;}
[data-testid="stSidebarCollapseButton"] * {color: #2B3E4F !important;}
[data-testid="stExpandSidebarButton"] {background: #2B3E4F !important; border-radius: 8px;}
[data-testid="stExpandSidebarButton"] * {color: white !important;}

[data-testid="stCode"] pre {background: white; border: 1px solid #C5D1DB;}
.st-key-results {animation: slideIn 0.9s ease-out;}
@keyframes slideIn {from {transform: translateX(-60px); opacity: 0;}
                    to {transform: translateX(0); opacity: 1;}}
</style>
<div class="hero">
  <h1>🛡️ Federated Cyber Threat Detection</h1>
  <p>MPI + OpenMP training on NSL-KDD. Data stays private, only weights are shared.</p>
</div>
""", unsafe_allow_html=True)


def load_speedup():
    f = RESULTS / "speedup.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    return s.groupby(["clients", "threads"], as_index=False)["time_seconds"].mean()


def load_accuracy():
    f = RESULTS / "federated.csv"
    if not f.exists():
        return None
    a = pd.read_csv(f)
    return None if a.empty else a


def speedup_table(sp):
    serial = sp[sp.clients == 0]["time_seconds"]
    par = sp[sp.clients > 0].copy()
    if serial.empty or par.empty:
        return None, None
    par["speedup"] = serial.iloc[0] / par["time_seconds"]
    par["efficiency"] = par["speedup"] / (par["clients"] * par["threads"])
    par["config"] = [f"{c}C x {t}T" for c, t in zip(par.clients, par.threads)]
    return serial.iloc[0], par


def summary_cards():
    acc, sp = load_accuracy(), load_speedup()
    best = final = speed = "-"
    if acc is not None:
        best = f"{acc.test_accuracy.max():.2f}%"
        final = f"{acc.test_accuracy.iloc[-1]:.2f}%"
    if sp is not None:
        _, par = speedup_table(sp)
        if par is not None:
            speed = f"{par.speedup.max():.2f}x"
    c1, c2, c3 = st.columns(3)
    c1.metric("Best accuracy (last run)", best)
    c2.metric("Final accuracy (last run)", final)
    c3.metric("Best speedup", speed)


def styled(chart):
    return (chart.properties(background="white", height=360)
            .configure_axis(labelColor="#2B3E4F", titleColor="#2B3E4F",
                            gridColor="#C5D1DB")
            .configure_view(strokeWidth=0))


# ---------- Sidebar ----------
st.sidebar.header("Training settings")
clients = st.sidebar.selectbox("Clients (organizations)", [1, 2, 3], index=2)
threads = st.sidebar.selectbox("OpenMP threads per client", [1, 2, 4], index=0)
start = st.sidebar.button("▶ Start training")

cards = st.empty()
st.subheader("Live training")
box = st.empty()
status = st.empty()
results = st.empty()


def train():
    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               OMP_WAIT_POLICY="passive")
    cmd = ["mpiexec", "-n", str(clients + 1), str(ROOT / "federated.exe")]
    lines = []
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, text=True,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        for line in proc.stdout:
            lines.append(line.rstrip())
            box.code("\n".join(lines))
        if proc.wait() == 0:
            st.session_state.log = "\n".join(lines)
            status.success("Training complete")
        else:
            status.error("Training failed, see the output above")
    except FileNotFoundError:
        status.error("mpiexec or federated.exe not found. Compile first.")


def show_results():
    acc = load_accuracy()
    if acc is not None:
        st.subheader("Global model accuracy")
        left, right = st.columns([2, 1])
        chart = alt.Chart(acc).mark_line(point=True, strokeWidth=3, color=ROYAL).encode(
            x=alt.X("round:O", title="Round"),
            y=alt.Y("test_accuracy:Q", title="Test accuracy (%)",
                    scale=alt.Scale(zero=False)),
            tooltip=["round", "test_accuracy"])
        left.altair_chart(styled(chart), width="stretch", theme=None)
        right.dataframe(acc, hide_index=True, width="stretch")

    sp = load_speedup()
    serial, par = speedup_table(sp) if sp is not None else (None, None)
    if par is None:
        st.write("Run run_experiments.bat to create the speedup results.")
        return
    st.subheader("Speedup and efficiency")
    st.write(f"Serial training time: **{serial:.2f} s** (C = clients, T = threads)")
    for col, field, title in zip(st.columns(2), ["speedup", "efficiency"],
                                 ["Speedup", "Efficiency"]):
        chart = alt.Chart(par).mark_bar(color=ROYAL, cornerRadius=5).encode(
            x=alt.X("config:N", sort=None, title=None,
                    axis=alt.Axis(labelAngle=-40)),
            y=alt.Y(f"{field}:Q", title=title),
            tooltip=["config", "speedup", "efficiency"])
        col.altair_chart(styled(chart), width="stretch", theme=None)
    st.dataframe(par[["config", "time_seconds", "speedup", "efficiency"]].round(2),
                 hide_index=True, width="stretch")


if start:
    results.empty()
    train()
elif "log" in st.session_state:
    box.code(st.session_state.log)
else:
    box.write("Choose settings in the sidebar, then press Start training.")

with cards.container():
    summary_cards()
with results.container():
    with st.container(key="results"):
        show_results()