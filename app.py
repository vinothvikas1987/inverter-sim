import streamlit as st
import subprocess
import os
import glob
import tempfile
import time

st.set_page_config(page_title="Inverter Simulation Suite", layout="wide")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

VERSIONS = {
    "v1 - H-Bridge + Transformer + LC + PR+PI": {
        "script": "v1_transformer_lc_prpi.py",
        "desc": "Basic single-phase inverter with transformer isolation. Nested PR voltage + PI current control. Includes parameter sweeps for L, C, and gains.",
        "image_pattern": ["*.png"],
        "args": [],
        "widgets": [
            ("V_dc", "V-dc", "slider", 65.0, 85.0, 80.0, 1.0),
            ("R_load", "R-load", "number", 10.0, 500.0, 120.0, 1.0),
            ("L_f (mH)", "L-f", "slider", 0.5, 10.0, 5.0, 0.1),
            ("C_f (μF)", "C-f", "slider", 0.5, 10.0, 5.0, 0.1),
            ("Kp_v (PR voltage)", "Kp-v", "slider", 0.01, 0.5, 0.12, 0.01),
            ("Ki_v (PR resonant)", "Ki-v", "slider", 0.01, 0.5, 0.10, 0.01),
            ("Kp_i (PI current)", "Kp-i", "slider", 0.01, 0.5, 0.15, 0.01),
            ("Ki_i (PI integral)", "Ki-i", "slider", 50.0, 500.0, 300.0, 10.0),
            ("T_sim (s)", "T-sim", "slider", 0.05, 0.5, 0.30, 0.01),
        ],
        "flags": [
            ("Skip parameter sweeps", "no-sweeps"),
            ("Skip voltage sweep", "no-voltage-sweep"),
        ],
    },
    "v2 - Boost + H-Bridge + LC + 3 Architectures": {
        "script": "v2_boost_3ctrl_comparison.py",
        "desc": "Adds interleaved boost pre-regulator (380V DC bus). Compares 3 control architectures: PR+PI, PR+PR, and dq+SOGI. Includes thermal/loss modeling.",
        "image_pattern": ["*.png"],
        "args": [],
        "widgets": [
            ("V_dc_in (V)", "V-dc-in", "slider", 65.0, 85.0, 80.0, 1.0),
            ("Power level (kW)", "power", "slider", 1.0, 3.0, 2.0, 0.5),
        ],
        "flags": [
            ("Skip DC voltage sweep", "no-sweep"),
        ],
    },
    "v3 - 2-Phase Boost + LCL + Multi-Harmonic Resonant": {
        "script": "v3_lcl_multiresonant_sweep.py",
        "desc": "Production-grade LCL filter with -60dB/dec attenuation. dq-SOGI control with parallel multi-harmonic resonant compensation (2ω₀,4ω₀,6ω₀). Duty-ratio-dependent dead-time compensation. 3D harmonic gain sweep.",
        "image_pattern": ["*.png"],
        "args": [],
        "widgets": [
            ("V_dc_init (V)", "V-dc-init", "slider", 65.0, 85.0, 80.0, 1.0),
            ("R_load_init (Ω)", "R-load-init", "number", 10.0, 200.0, 57.6, 0.1),
            ("T_sim (s)", "T-sim", "slider", 0.1, 1.0, 0.3, 0.05),
            ("L_f1 (mH)", "L-f1", "slider", 0.5, 5.0, 3.0, 0.1),
            ("C_f (μF)", "C-f", "slider", 2.0, 10.0, 5.0, 0.5),
        ],
        "flags": [
            ("Skip harmonic gain sweep", "no-sweep"),
        ],
    },
    "Production - Full 3-Stage Optimization + Validation": {
        "script": "v4_production_3stage_opt.py",
        "desc": "Most advanced version. 2-phase interleaved boost + LCL filter + dq-SOGI with parallel-nested PI + multi-harmonic resonant + IVFF. Saturable inductor, phase shedding, 2-layer RC thermal. 3-stage exhaustive optimization (LC filter → dq gains → resonant gains) with 1.0s transient validation.",
        "image_pattern": ["*.png"],
        "args": [],
        "widgets": [
            ("V_dc_init (V)", "V-dc-init", "slider", 65.0, 85.0, 85.0, 1.0),
            ("T_sim (s)", "T-sim", "slider", 0.2, 1.0, 1.0, 0.1),
        ],
        "flags": [
            ("Skip 3-stage optimization (use cached)", "skip-optimization"),
            ("Skip final validation", "no-validation"),
            ("Skip plot generation", "no-plots"),
        ],
    },
}


def build_cmd(version_key):
    info = VERSIONS[version_key]
    script_path = os.path.join(SCRIPT_DIR, info["script"])
    cmd = ["python", script_path]
    for label, arg, wtype, *wargs in info["widgets"]:
        key = f"{version_key}_{arg}"
        val = st.session_state.get(key)
        if val is not None:
            if arg == "L-f" or arg == "L-f1":
                val = val / 1000.0
            elif arg == "C-f":
                val = val / 1e6
            cmd.extend([f"--{arg}", str(val)])
    for label, flag in info["flags"]:
        key = f"{version_key}_{flag}"
        if st.session_state.get(key, False):
            cmd.append(f"--{flag}")
    return cmd


st.sidebar.title("⚡ Inverter Sim")
st.sidebar.markdown("---")
version_key = st.sidebar.selectbox("Select Version", list(VERSIONS.keys()))
info = VERSIONS[version_key]
st.sidebar.markdown(f"**{info['desc']}**")
st.sidebar.markdown("---")

st.sidebar.subheader("Parameters")
for label, arg, wtype, *wargs in info["widgets"]:
    key = f"{version_key}_{arg}"
    if wtype == "slider":
        mn, mx, default, step = wargs
        if arg in ("L-f",):
            st.sidebar.slider(label, mn, mx, default, step, key=key, format="%.2f mH")
        elif arg == "C-f" and version_key.startswith("v1"):
            st.sidebar.slider(label, mn, mx, default, step, key=key, format="%.1f μF")
        elif arg in ("L-f1",):
            st.sidebar.slider(label, mn, mx, default, step, key=key, format="%.1f mH")
        elif arg == "C-f" and version_key.startswith("v3"):
            st.sidebar.slider(label, mn, mx, default, step, key=key, format="%.1f μF")
        else:
            st.sidebar.slider(label, mn, mx, default, step, key=key)
    elif wtype == "number":
        mn, mx, default, step = wargs
        st.sidebar.number_input(label, mn, mx, default, step, key=key)

st.sidebar.markdown("---")
st.sidebar.subheader("Options")
for label, flag in info["flags"]:
    key = f"{version_key}_{flag}"
    st.sidebar.checkbox(label, key=key)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Run Simulation", type="primary", use_container_width=True)

# Main area
st.title("⚡ Single-Phase Inverter Simulation Suite")
st.markdown("Power electronics simulation: 65-85V DC → H-Bridge → LC/LCL filter → 240V RMS / 50Hz AC")

tab_desc, tab_run = st.tabs(["📖 About This Version", "📊 Results"])
with tab_desc:
    st.subheader(version_key)
    st.write(info["desc"])
    st.markdown("**Topology:** `65-85V DC → [Boost] → 380V DC Bus → [H-Bridge] → [LC/LCL Filter] → 240V AC`")
    st.markdown("**Controls available:** PR + PI, PR + PR, dq-SOGI, multi-harmonic resonant, IVFF")
    st.markdown("**Analysis:** THD, efficiency, thermal, FFT spectrum, parameter sweeps, transient response")

if run_btn:
    with tab_run:
        st.subheader(f"Running: {version_key}")
        with st.spinner("Simulating... this may take a while ⏳"):
            tmpdir = tempfile.mkdtemp(prefix="inverter_")
            cmd = build_cmd(version_key)
            cmd.extend(["--output-dir", tmpdir])
            st.code(" ".join(cmd), language="bash")
            start = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=SCRIPT_DIR)
            elapsed = time.time() - start
            st.success(f"Done in {elapsed:.1f}s")

        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Output Images")
            pngs = sorted(glob.glob(os.path.join(tmpdir, "*.png")))
            if pngs:
                for png in pngs:
                    st.image(png, caption=os.path.basename(png), use_container_width=True)
            else:
                st.info("No PNG images generated.")
        with col2:
            st.subheader("Console Output")
            stdout = result.stdout + "\n" + result.stderr
            st.text_area("Log", stdout, height=600)
