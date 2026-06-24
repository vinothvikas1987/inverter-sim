# Single-Phase Inverter Simulation Suite

Four progressively refined Python simulations of a **single-phase DC-AC inverter**
for power electronics design, research, and education.

```
65-85V DC → [Interleaved Boost] → 380V DC Bus → [H-Bridge] → [LC/LCL Filter] → 240V RMS / 50Hz AC
```

## Versions — The Evolution

### v1: `v1_transformer_lc_prpi.py`
**H-Bridge + Transformer + LC Filter + PR+PI Control**

Basic single-phase inverter with transformer isolation. Nested control architecture:
outer PR (proportional-resonant) voltage loop → inner PI (proportional-integral)
current loop → PWM. Includes parameter sweeps over L, C, and control gains.

```
python v1_transformer_lc_prpi.py --V-dc 80 --R-load 120 --no-sweeps
```

### v2: `v2_boost_3ctrl_comparison.py` — *"transformer invertere/"*
**Interleaved Boost + H-Bridge + LC Filter + 3 Control Architectures**

Adds a boost pre-regulator (380V DC bus) and compares three control strategies:
- **A — PR+PI:** Outer PR voltage + inner PI current (reference)
- **B — PR+PR:** Fully resonant (PR voltage + PR current)
- **C — dq+SOGI:** Synchronous frame with SOGI-based orthogonal signal generation

Includes conduction/switching/inductor loss modeling and junction temperature
estimation.

```
python v2_boost_3ctrl_comparison.py --output-dir ./results_v2
```

### v3: `v3_lcl_multiresonant_sweep.py`
**2-Phase Boost + H-Bridge + LCL Filter + Multi-Harmonic Resonant**

Replaces the LC filter with an LCL (3rd-order, -60dB/dec attenuation).
Control is dq-SOGI with parallel multi-harmonic resonant compensation at
2ω₀ (100 Hz), 4ω₀ (200 Hz), and 6ω₀ (300 Hz). Features:
- Duty-ratio-dependent dead-time compensation
- 3D parametric gain sweep (Kr_2 × Kr_4 × Kr_6)
- Long-duration validation with combined V_dc sag + load step transient
- 3-node RC thermal network

```
python v3_lcl_multiresonant_sweep.py --T-sim 0.3 --L-f1 3e-3 --C-f 5e-6
```

### Production: `v4_production_3stage_opt.py` — *"dq_pr_pi_interleaved comparison/"*
**2-Phase Boost + LCL + dq-SOGI + Parallel-Nested PI + Multi-Harmonic Resonant + IVFF**

The most advanced version combining all techniques:
- Saturable inductor model (L(I) = L₀ / (1 + α·I²))
- Phase shedding (2-phase ↔ 1-phase boost based on power level)
- 3-stage exhaustive grid search optimization:
  1. L_f1 × C_f sweep (25 combos)
  2. dq gain sweep (81 combos)
  3. Resonant gain Kr sweep (27 combos)
- Duty-ratio-dependent dead-time compensation
- IVFF (Input Voltage Feed-Forward)
- 2-layer RC thermal model with T_sim ≥ 1.0s thermal burn
- Results cached to `optimization_cache.npz`

```
python v4_production_3stage_opt.py --skip-optimization --T-sim 0.5
```

## Quick Start

### CLI Mode

```bash
# Install dependencies
pip install numpy scipy matplotlib

# Run any version
python v1_transformer_lc_prpi.py --help
python v2_boost_3ctrl_comparison.py --output-dir ./my_results
python v3_lcl_multiresonant_sweep.py --T-sim 0.3
python v4_production_3stage_opt.py --skip-optimization
```

All scripts accept `--help` to see all available options.

### Streamlit Web UI

For an interactive GUI (no CLI knowledge needed):

```bash
pip install streamlit
streamlit run app.py
```

This opens a browser-based interface where you can:
1. Select which simulation version to run
2. Adjust parameters with sliders and inputs
3. Click "Run Simulation" to execute
4. View generated plots and console output inline

## Output

Each simulation generates diagnostic PNG plots in the output directory:
- **Time-domain waveforms** (voltage, current, modulation)
- **FFT spectrum** with THD measurement
- **Steady-state error** analysis
- **Control signal** tracking
- **Thermal/efficiency** bar charts
- **Parameter sweep** landscapes

Generated images are also saved in version-specific subdirectories:
- `transformer invertere/` — v1 output examples
- `dq_pr_pi_interleaved comparison/` — v2 output examples

## Project Structure

```
inverter/
├── app.py                          # Streamlit web UI
├── v1_transformer_lc_prpi.py       # v1: H-Bridge + Transformer + LC + PR+PI
├── v2_boost_3ctrl_comparison.py    # v2: Boost + H-Bridge + LC + 3 architectures
├── v3_lcl_multiresonant_sweep.py   # v3: 2-Phase Boost + LCL + resonant sweep
├── v4_production_3stage_opt.py     # Production: 3-stage optimization + validation
├── transformer invertere/          # v1 outputs + duplicate script
├── dq_pr_pi_interleaved comparison/ # v2 outputs + duplicate script
├── pyproject.toml                  # Package build configuration
├── LICENSE                         # MIT License
└── README.md                       # This file
```

## License

MIT — free to use, modify, and distribute. See `LICENSE`.

---

**To push to GitHub:**
```bash
git init
git add .
git commit -m "Initial release: single-phase inverter simulation suite"
git remote add origin https://github.com/YOUR_USERNAME/inverter-sim.git
git branch -M main
git push -u origin main
```
