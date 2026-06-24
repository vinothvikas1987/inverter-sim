"""
Inverter Simulation: DC Source -> H-Bridge -> Transformer -> LC Filter
Nested feedback: outer PR voltage loop -> inner PI current loop -> PWM

Output: 240V AC from 65-85V DC battery
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import signal, fft
import warnings, os, argparse
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.max_open_warning': 0, 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})

# ============================================================
# SYSTEM PARAMETERS
# ============================================================
PARAMS = {
    'V_dc': 80.0,               # DC bus voltage (nominal, range 65-85V)
    'V_out_rms': 240.0,         # Desired output RMS voltage
    'f_out': 50.0,              # Output frequency (Hz)
    'f_sw': 20000.0,            # PWM switching frequency (Hz)
    'L_f': 5.0e-3,              # Filter inductance (H)
    'C_f': 5.0e-6,              # Filter capacitance (F)
    'R_load': 120.0,            # Load resistance (Ohm)
    # Outer loop: PR voltage controller (outputs current reference)
    'Kp_v': 0.12,               # PR proportional gain (A/V)
    'Ki_v': 0.10,               # PR resonant gain (A/V)
    # Inner loop: PI current controller (outputs modulation)
    'Kp_i': 0.15,               # PI proportional gain
    'Ki_i': 300.0,              # PI integral gain
    'I_max': 10.0,              # Current reference limit (A)
    'dt': 2e-6,                 # Simulation time step (s)
    'T_sim': 0.30,              # Simulation duration (s)
    'V_dc_min': 65.0,           # Min DC voltage for turns ratio
    'f_pr_bw': 5.0,             # PR bandwidth (Hz)
}

V_peak = PARAMS['V_out_rms'] * np.sqrt(2)
N_turns = V_peak / PARAMS['V_dc_min']
w_out = 2 * np.pi * PARAMS['f_out']
T_sw = 1 / PARAMS['f_sw']

print("=" * 60)
print("INVERTER SIMULATION — Nested PR Voltage + PI Current Control")
print("=" * 60)
print(f"DC Bus: {PARAMS['V_dc']}V  (range 65-85V)")
print(f"Output: {PARAMS['V_out_rms']}V RMS / {V_peak:.1f}V peak @ {PARAMS['f_out']}Hz")
print(f"Transformer turns ratio: {N_turns:.3f}")
print(f"LC Filter: L={PARAMS['L_f']*1e3:.2f}mH, C={PARAMS['C_f']*1e6:.2f}uF")
f_lc = 1 / (2 * np.pi * np.sqrt(PARAMS['L_f'] * PARAMS['C_f']))
print(f"LC resonant freq: {f_lc:.0f} Hz")
print(f"Switching freq: {PARAMS['f_sw']/1e3:.1f} kHz")
print(f"Load: {PARAMS['R_load']} Ohm ({V_peak**2/2/PARAMS['R_load']:.0f}W)")
print(f"Control: Outer PR(V) -> Iref -> Inner PI(I) -> Modulation -> PWM")
print("-" * 60)

# ============================================================
# SIMULATION ENGINE
# ============================================================
def run_simulation(params, verbose=True):
    V_dc = params['V_dc']
    V_peak_ref = params['V_out_rms'] * np.sqrt(2)
    f_out = params['f_out']; w_out = 2 * np.pi * f_out
    f_sw = params['f_sw']; dt = params['dt']; T_sim = params['T_sim']
    L_f_inv = 1.0 / params['L_f']; C_f_inv = 1.0 / params['C_f']
    R_load = params['R_load']
    Kp_v = params['Kp_v']; Ki_v = params['Ki_v']
    Kp_i = params['Kp_i']; Ki_i = params['Ki_i']
    I_max = params['I_max']; bw_pr = params['f_pr_bw']
    N = V_peak / params['V_dc_min']
    n_steps = int(T_sim / dt)
    t = np.linspace(0, T_sim, n_steps)
    ctrl_period = max(1, int(T_sw / dt))

    carrier = signal.sawtooth(2 * np.pi * f_sw * t + np.pi/2, 0.5)

    # Plant states
    i_L = 0.0; v_C = 0.0

    # PR voltage controller states (resonant bandpass)
    zeta_pr = bw_pr / f_out
    w_pr = w_out
    x1_pr = 0.0; x2_pr = 0.0

    # PI current controller state
    x_pi = 0.0

    modulation = 0.0
    i_ref = 0.0

    v_ref   = np.zeros(n_steps)
    v_out   = np.zeros(n_steps)
    i_L_arr = np.zeros(n_steps)
    i_ref_arr = np.zeros(n_steps)
    mod_arr = np.zeros(n_steps)
    v_sec_arr = np.zeros(n_steps)
    e_v_arr = np.zeros(n_steps)
    e_i_arr = np.zeros(n_steps)

    for i in range(n_steps):
        time = t[i]
        v_ref_i = V_peak_ref * np.sin(w_out * time)
        v_ref[i] = v_ref_i

        if i % ctrl_period == 0:
            dt_ctrl = ctrl_period * dt

            # --- Outer loop: PR Voltage Controller ---
            # Produces current reference from voltage error
            e_v = v_ref_i - v_C
            e_v_arr[i] = e_v
            x1_pr += dt_ctrl * (e_v - 2 * zeta_pr * w_pr * x1_pr - w_pr * x2_pr)
            x2_pr += dt_ctrl * (w_pr * x1_pr)
            y_r = 2 * zeta_pr * w_pr * x1_pr
            i_ref = np.clip(Kp_v * e_v + Ki_v * y_r, -I_max, I_max)
            i_ref_arr[i] = i_ref

            # --- Inner loop: PI Current Controller ---
            # Produces modulation from current error
            e_i = i_ref - i_L
            e_i_arr[i] = e_i
            x_pi += dt_ctrl * e_i
            mod_unsat = Kp_i * e_i + Ki_i * x_pi
            mod_new = np.clip(mod_unsat, -0.95, 0.95)
            # Anti-windup: back-calculation
            if Ki_i != 0:
                x_pi += dt_ctrl * (mod_new - mod_unsat) / Ki_i
            modulation = mod_new
            mod_arr[i] = modulation

        # PWM + Plant
        v_pri = V_dc if modulation > carrier[i] else -V_dc
        v_sec = v_pri * N
        v_sec_arr[i] = v_sec

        # RK2 integration for LC filter
        k1_diL = (v_sec - v_C) * L_f_inv
        k1_dvC = (i_L - v_C / R_load) * C_f_inv
        i_L_mid = i_L + 0.5 * dt * k1_diL
        v_C_mid = v_C + 0.5 * dt * k1_dvC
        i_L += dt * (v_sec - v_C_mid) * L_f_inv
        v_C += dt * (i_L_mid - v_C_mid / R_load) * C_f_inv

        v_out[i] = v_C
        i_L_arr[i] = i_L

    if verbose:
        v_rms = np.sqrt(np.mean(v_out[int(n_steps*0.3):]**2))
        print(f"Simulation: {n_steps} steps, {T_sim:.3f}s  |  Vout_rms = {v_rms:.1f}V")

    return {
        't': t, 'v_ref': v_ref, 'v_out': v_out,
        'i_L': i_L_arr, 'i_ref': i_ref_arr,
        'modulation': mod_arr, 'v_sec': v_sec_arr,
        'e_v': e_v_arr, 'e_i': e_i_arr, 'carrier': carrier,
        'params': params
    }

# ============================================================
# THD & PERFORMANCE ANALYSIS
# ============================================================
def calc_thd(signal_data, fs, f0=50.0, num_harmonics=50, zeropad=2):
    n = len(signal_data)
    n_pad = int(2 ** np.ceil(np.log2(n)) * zeropad)
    window = np.hanning(n)
    Y = fft.fft(signal_data * window, n_pad)
    freq = fft.fftfreq(n_pad, 1/fs)
    mag = np.abs(Y) / n * 2
    pos = freq >= 0; freq, mag = freq[pos], mag[pos]
    f_idx = np.argmin(np.abs(freq - f0))
    if 0 < f_idx < len(freq) - 1:
        y0, y1, y2 = np.log(mag[f_idx-1]), np.log(mag[f_idx]), np.log(mag[f_idx+1])
        correction = (y2 - y0) / (2 * (2*y1 - y0 - y2))
        f0_actual = freq[f_idx] + correction * (freq[1] - freq[0])
    else:
        f0_actual = freq[f_idx]
    fund_mag = mag[f_idx]
    harmonics = np.arange(2, num_harmonics + 1)
    harm_mags = [mag[np.argmin(np.abs(freq - h * f0_actual))] for h in harmonics]
    thd = 100 * np.sqrt(sum(m**2 for m in harm_mags)) / fund_mag if fund_mag > 0 else 0
    return thd, f0_actual, {'freq': freq, 'mag': mag, 'fund_mag': fund_mag,
                            'harm_mags': harm_mags, 'harmonics': harmonics}

def steady_state_error(v_ref, v_out, t, settle_time=0.10):
    mask = t >= settle_time
    if np.sum(mask) < 10: mask = t >= t[-1] * 0.5
    v_r, v_o = v_ref[mask], v_out[mask]
    err = v_r - v_o
    rms_ref = np.sqrt(np.mean(v_r**2)); rms_out = np.sqrt(np.mean(v_o**2))
    rms_err = np.sqrt(np.mean(err**2))
    amp_err_pct = 100 * abs(rms_out - rms_ref) / rms_ref if rms_ref > 0 else 0
    return {'rms_error': rms_err, 'peak_error': np.max(np.abs(err)),
            'relative_error_pct': 100 * rms_err / rms_ref if rms_ref > 0 else 0,
            'amp_error_pct': amp_err_pct, 'rms_out': rms_out, 'rms_ref': rms_ref}

# ============================================================
# PLOTTING
# ============================================================
def plot_all_results(result, output_dir='.'):
    t = result['t']; v_ref = result['v_ref']; v_out = result['v_out']
    i_L = result['i_L']; i_ref = result['i_ref']
    mod = result['modulation']; v_sec = result['v_sec']
    e_v = result['e_v']; e_i = result['e_i']
    params = result['params']; fs = 1 / params['dt']
    ss = steady_state_error(v_ref, v_out, t)
    thd_val, f0_actual, thd_data = calc_thd(v_out, fs, params['f_out'])

    print(f"\n--- PERFORMANCE METRICS ---")
    print(f"Output THD:         {thd_val:.2f}%  (target < 3%)")
    print(f"Vout RMS:           {ss['rms_out']:.1f} V  (target {params['V_out_rms']}V)")
    print(f"Amplitude error:    {ss['amp_error_pct']:.2f}%")
    print(f"Total error (RMS):  {ss['rms_error']:.2f}V ({ss['relative_error_pct']:.2f}%)")
    print(f"Fundamental freq:   {f0_actual:.2f} Hz")
    print(f"Modulation range:   [{np.min(mod):.3f}, {np.max(mod):.3f}]")
    print(f"I_ref range:        [{np.min(i_ref):.2f}, {np.max(i_ref):.2f}] A")

    # --- Figure 1: Main Time-Domain ---
    fig1 = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 1, hspace=0.35)
    ax = fig1.add_subplot(gs[0]); idx = t >= 0.02
    ax.plot(t[idx], v_ref[idx], 'b--', lw=1.5, label='Reference')
    ax.plot(t[idx], v_out[idx], 'r-', lw=1.0, label='Output')
    ax.set_ylabel('Voltage (V)'); ax.set_title('Output Voltage vs Reference (Outer PR Loop)')
    ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig1.add_subplot(gs[1])
    ax.plot(t[idx], i_L[idx], 'g-', lw=0.8, label='Inductor Current')
    ax.plot(t[idx], i_ref[idx], 'm--', lw=1.2, label='Current Ref (PR output)')
    ax.set_ylabel('Current (A)'); ax.set_title('Inductor Current & Reference (Inner PI Loop)')
    ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig1.add_subplot(gs[2])
    ax.plot(t[idx], mod[idx], 'c-', lw=1.0, label='Modulation')
    ax.set_ylabel('Modulation'); ax.set_ylim([-1.1, 1.1])
    ax.set_title('PWM Modulation Signal (PI output)'); ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig1.add_subplot(gs[3])
    ax.plot(t[idx], e_v[idx], 'orange', lw=0.8, label='Voltage Error (PR input)')
    ax.plot(t[idx], e_i[idx], 'purple', lw=0.8, alpha=0.6, label='Current Error (PI input)')
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Error')
    ax.set_title('Nested Loop Errors'); ax.legend(); ax.set_xlim([0.02, t[-1]])
    fig1.savefig(os.path.join(output_dir, '01_time_domain.png'), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("Saved: 01_time_domain.png")

    # --- Figure 2: PWM Detail ---
    fig2, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    zs, ze = 0.04, 0.043; zm = (t >= zs) & (t <= ze)
    axes[0].plot(t[zm], result['carrier'][zm], 'gray', lw=0.8, alpha=0.5, label='Carrier')
    axes[0].plot(t[zm], mod[zm], 'b-', lw=1.5, label='Modulation')
    axes[0].set_ylabel('Amplitude'); axes[0].set_ylim([-1.2, 1.2])
    axes[0].set_title('PWM Detail: Carrier vs Modulation'); axes[0].legend()
    axes[1].plot(t[zm], v_sec[zm], 'r-', lw=0.8)
    axes[1].set_ylabel('Voltage (V)'); axes[1].set_title('Transformer Secondary (PWM)')
    axes[2].plot(t[zm], v_out[zm], 'g-', lw=1.5, label='Output')
    axes[2].plot(t[zm], v_ref[zm], 'b--', lw=1.5, label='Ref')
    axes[2].set_xlabel('Time (s)'); axes[2].set_ylabel('Voltage (V)')
    axes[2].set_title('Filtered Output'); axes[2].legend()
    fig2.savefig(os.path.join(output_dir, '02_pwm_detail.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("Saved: 02_pwm_detail.png")

    # --- Figure 3: FFT ---
    fig3, axes = plt.subplots(2, 1, figsize=(16, 9))
    freq, mag = thd_data['freq'], thd_data['mag']; fm = freq <= 5000
    axes[0].bar(freq[fm], mag[fm], width=5, color='steelblue', edgecolor='navy', alpha=0.8)
    axes[0].set_xlabel('Frequency (Hz)'); axes[0].set_ylabel('Magnitude (V)')
    axes[0].set_title(f'Output Spectrum (THD = {thd_val:.2f}%)'); axes[0].set_xlim([0, 5000])
    fund_mag = thd_data['fund_mag']
    axes[0].annotate(f'Fund: {f0_actual:.1f}Hz ({fund_mag:.1f}V)',
                     xy=(f0_actual, fund_mag), xytext=(f0_actual+200, fund_mag*0.7),
                     arrowprops=dict(arrowstyle='->', color='red'), fontsize=9, color='red')
    harm_norm = [100*m/fund_mag for m in thd_data['harm_mags'][:10]]
    colors = ['crimson' if m > 1 else 'gray' for m in harm_norm]
    axes[1].bar(range(10), harm_norm, color=colors, edgecolor='darkred', alpha=0.8)
    axes[1].set_xticks(range(10)); axes[1].set_xticklabels([f'{h}' for h in range(2, 12)])
    axes[1].set_xlabel('Harmonic'); axes[1].set_ylabel('% of Fundamental')
    axes[1].set_title('Harmonic Content')
    for i, v in enumerate(harm_norm):
        if v > 0.3: axes[1].text(i, v+0.05, f'{v:.2f}%', ha='center', fontsize=7)
    fig3.savefig(os.path.join(output_dir, '03_fft_spectrum.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print("Saved: 03_fft_spectrum.png")

    # --- Figure 4: Steady State ---
    fig4, axes = plt.subplots(2, 1, figsize=(16, 8))
    ss_start = 0.12; sm = t >= ss_start
    axes[0].plot(t[sm], v_ref[sm], 'b--', lw=1.5, label='Ref')
    axes[0].plot(t[sm], v_out[sm], 'r-', lw=1.0, label='Out')
    axes[0].set_ylabel('Voltage (V)'); axes[0].set_title(f'Steady-State (from {ss_start}s)')
    axes[0].legend(); axes[0].set_xlim([ss_start, t[-1]])
    axes[1].plot(t[sm], v_ref[sm]-v_out[sm], 'purple', lw=0.8)
    axes[1].axhline(0, color='gray', lw=0.5)
    axes[1].set_xlabel('Time (s)'); axes[1].set_ylabel('Error (V)')
    axes[1].set_title(f'Error: RMS={ss["rms_error"]:.2f}V | Amp={ss["amp_error_pct"]:.2f}%')
    fig4.savefig(os.path.join(output_dir, '04_steady_state_error.png'), dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print("Saved: 04_steady_state_error.png")

    # --- Figure 5: Control Signals ---
    fig5, axes = plt.subplots(2, 2, figsize=(16, 10))
    ix = (t >= 0.02) & (t <= 0.15)
    axes[0,0].plot(t[ix], v_ref[ix], 'b-', lw=1.0, label='V_ref')
    axes[0,0].plot(t[ix], v_out[ix], 'r-', lw=1.0, label='V_out')
    axes[0,0].set_title('Voltage Tracking (Outer PR Loop)'); axes[0,0].legend()
    axes[0,1].plot(t[ix], i_ref[ix], 'm-', lw=1.2, label='I_ref (PR out)')
    axes[0,1].plot(t[ix], i_L[ix], 'g-', lw=1.0, label='I_L')
    axes[0,1].set_title('Current Tracking (Inner PI Loop)'); axes[0,1].legend()
    axes[1,0].plot(t[ix], mod[ix], 'c-', lw=1.0)
    axes[1,0].set_title('Modulation (PI out)'); axes[1,0].set_ylim([-1.1, 1.1])
    axes[1,1].plot(v_out[ix], i_L[ix], 'g-', lw=0.5, alpha=0.7)
    axes[1,1].set_xlabel('V_out (V)'); axes[1,1].set_ylabel('I_L (A)')
    axes[1,1].set_title('Phase Portrait')
    fig5.savefig(os.path.join(output_dir, '05_control_signals.png'), dpi=150, bbox_inches='tight')
    plt.close(fig5)
    print("Saved: 05_control_signals.png")

    return {'thd': thd_val, 'ss_error': ss, 'f0': f0_actual}

# ============================================================
# PARAMETER SWEEP
# ============================================================
def run_parameter_sweep(base_params, sweep_param, values, verbose=False):
    results = []
    for val in values:
        p = base_params.copy(); p[sweep_param] = val
        try:
            sim = run_simulation(p, verbose=False)
            ss = steady_state_error(sim['v_ref'], sim['v_out'], sim['t'])
            thd_val, f0, _ = calc_thd(sim['v_out'], 1/p['dt'], p['f_out'])
            results.append({'param_value': val, 'thd': thd_val,
                           'rms_err': ss['rms_error'],
                           'rel_err': ss['relative_error_pct'],
                           'amp_err': ss['amp_error_pct'],
                           'vout_rms': ss['rms_out']})
            if verbose:
                print(f"  {sweep_param}={val:.4g}: THD={thd_val:.2f}% AmpErr={ss['amp_error_pct']:.2f}%")
        except Exception as e:
            print(f"  {sweep_param}={val}: FAILED - {e}")
    return results

def plot_sweep_results(sweep_results, sweep_param, output_dir='.'):
    vals = [r['param_value'] for r in sweep_results]
    figs, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, data, ylbl, tit in zip(axes,
        [[r['thd'] for r in sweep_results], [r['amp_err'] for r in sweep_results], [r['vout_rms'] for r in sweep_results]],
        ['THD (%)', 'Amp Error (%)', 'Vout RMS (V)'],
        ['THD vs ' + sweep_param, 'Amplitude Error vs ' + sweep_param, 'Vout vs ' + sweep_param]):
        ax.plot(vals, data, 'o-', lw=2, markersize=6)
        ax.set_xlabel(sweep_param); ax.set_ylabel(ylbl); ax.set_title(tit)
    axes[2].axhline(y=240, color='gray', ls='--', lw=0.8, label='240V target')
    axes[2].legend()
    figs.tight_layout()
    figs.savefig(os.path.join(output_dir, f'sweep_{sweep_param}.png'), dpi=150, bbox_inches='tight')
    plt.close(figs)
    print(f"Saved: sweep_{sweep_param}.png")

# ============================================================
# SUMMARY DASHBOARD
# ============================================================
def plot_summary_dashboard(results, output_dir='.'):
    t = results['t']; v_ref = results['v_ref']; v_out = results['v_out']
    i_L = results['i_L']; i_ref = results['i_ref']
    params = results['params']; fs = 1/params['dt']
    thd_val, f0, thd_data = calc_thd(v_out, fs, params['f_out'])
    ss = steady_state_error(v_ref, v_out, t)
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(4, 3, hspace=0.35, wspace=0.3)
    ix = t >= 0.02

    ax = fig.add_subplot(gs[0, :])
    ax.plot(t[ix], v_ref[ix], 'b--', lw=1.0, alpha=0.8, label='Ref')
    ax.plot(t[ix], v_out[ix], 'r-', lw=0.8, label='Out')
    ax.set_ylabel('Voltage (V)')
    ax.set_title(f'Nested Control: Vdc={params["V_dc"]}V | Vout={ss["rms_out"]:.1f}V | THD={thd_val:.2f}%')
    ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig.add_subplot(gs[1, 0]); sz = 0.12; zm = t >= sz
    ax.plot(t[zm], v_ref[zm], 'b--', lw=1.0, label='Ref')
    ax.plot(t[zm], v_out[zm], 'r-', lw=0.8, label='Out')
    ax.set_title(f'Steady State (AmpErr: {ss["amp_error_pct"]:.2f}%)')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('V'); ax.legend(); ax.set_xlim([sz, t[-1]])

    ax = fig.add_subplot(gs[1, 1])
    freq, mag = thd_data['freq'], thd_data['mag']; fm = freq <= 5000
    ax.bar(freq[fm], mag[fm], width=3, color='steelblue', alpha=0.7)
    ax.set_xlabel('Freq (Hz)'); ax.set_ylabel('Mag (V)')
    ax.set_title(f'Spectrum THD={thd_val:.2f}%'); ax.set_xlim([0, 3000])

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(t[ix], results['e_v'][ix], 'orange', lw=0.7, label='V err')
    ax.plot(t[ix], results['e_i'][ix], 'purple', lw=0.7, alpha=0.6, label='I err')
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_title('Loop Errors'); ax.set_xlabel('Time (s)'); ax.set_ylabel('Error')
    ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(t[ix], i_L[ix], 'g-', lw=0.8, label='I_L')
    ax.plot(t[ix], i_ref[ix], 'm--', lw=0.8, label='I_ref')
    ax.set_title('Inductor Current Tracking'); ax.set_xlabel('Time (s)'); ax.set_ylabel('A')
    ax.legend(); ax.set_xlim([0.02, t[-1]])

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(t[ix], results['modulation'][ix], 'c-', lw=0.8)
    ax.set_title('Modulation (PI out)'); ax.set_xlabel('Time (s)'); ax.set_ylim([-1.1, 1.1])

    ax = fig.add_subplot(gs[2, 2])
    zs, ze = 0.04, 0.045; zm = (t >= zs) & (t <= ze)
    ax.plot(t[zm], results['carrier'][zm], 'gray', lw=0.6, alpha=0.5)
    ax.plot(t[zm], results['modulation'][zm], 'b-', lw=1.0)
    ax.set_title('PWM Zoom'); ax.set_xlabel('Time (s)'); ax.set_ylim([-1.2, 1.2])

    ax = fig.add_subplot(gs[3, 0])
    harm_norm = [100*m/thd_data['fund_mag'] for m in thd_data['harm_mags'][:8]]
    ax.bar(range(8), harm_norm, color='crimson', alpha=0.7)
    ax.set_xticks(range(8)); ax.set_xticklabels([f'{h}' for h in range(2, 10)])
    ax.set_xlabel('Harmonic'); ax.set_ylabel('%'); ax.set_title('Harmonics')

    ax = fig.add_subplot(gs[3, 1])
    ax.plot(v_out[ix], i_L[ix], 'g-', lw=0.5, alpha=0.5)
    ax.set_xlabel('V_out (V)'); ax.set_ylabel('I_L (A)'); ax.set_title('Phase Portrait')
    ax.axis('equal')

    ax = fig.add_subplot(gs[3, 2]); ax.axis('off')
    txt = (f"PARAMETERS\n==========\nVdc: {params['V_dc']} V\n"
           f"N: {V_peak/params['V_dc_min']:.2f}\n"
           f"L: {params['L_f']*1e3:.2f} mH  C: {params['C_f']*1e6:.2f} uF\n"
           f"Load: {params['R_load']} O  Fsw: {params['f_sw']/1e3:.1f} kHz\n\n"
           f"CONTROL\n=======\n"
           f"PR(V): Kp={params['Kp_v']:.3f} Ki={params['Ki_v']:.2f}\n"
           f"PI(I): Kp={params['Kp_i']:.3f} Ki={params['Ki_i']:.0f}\n"
           f"Imax: {params['I_max']:.0f} A\n\n"
           f"PERFORMANCE\n===========\nTHD: {thd_val:.2f} %\n"
           f"Vrms: {ss['rms_out']:.1f} V\n"
           f"Amp Err: {ss['amp_error_pct']:.2f} %\n"
           f"Tot Err: {ss['relative_error_pct']:.2f} %\n"
           f"P: {V_peak**2/2/params['R_load']:.0f} W")
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    fig.suptitle('INVERTER — Nested PR(V) + PI(I) Control', fontsize=14, fontweight='bold', y=0.98)
    fig.savefig(os.path.join(output_dir, '00_summary_dashboard.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 00_summary_dashboard.png")

# ============================================================
# VOLTAGE SWEEP
# ============================================================
def run_voltage_sweep(base_params, output_dir='.'):
    voltages = [65.0, 70.0, 75.0, 80.0, 85.0]
    print("\n"+"="*60); print("VOLTAGE SWEEP (65-85V DC Bus)"); print("="*60)
    all_metrics = []; fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    for i, vdc in enumerate(voltages):
        p = base_params.copy(); p['V_dc'] = vdc
        sim = run_simulation(p, verbose=False)
        ss = steady_state_error(sim['v_ref'], sim['v_out'], sim['t'])
        thd_val, f0, _ = calc_thd(sim['v_out'], 1/p['dt'], p['f_out'])
        all_metrics.append({'vdc': vdc, 'thd': thd_val, 'vout_rms': ss['rms_out'],
                           'amp_err': ss['amp_error_pct']})
        print(f"  Vdc={vdc}V: Vrms={ss['rms_out']:.1f}V  THD={thd_val:.2f}%  AmpErr={ss['amp_error_pct']:.2f}%")
        color = plt.cm.plasma(i / len(voltages))
        t = sim['t']; ix = t >= 0.02
        axes[0].plot(t[ix], sim['v_out'][ix], color=color, lw=0.8, label=f'Vdc={vdc}V')
        axes[1].plot(t[ix], sim['e_v'][ix], color=color, lw=0.8, label=f'Vdc={vdc}V')
    axes[0].plot(t[ix], sim['v_ref'][ix], 'k--', lw=1.0, label='Ref 240V')
    axes[0].set_ylabel('V_out (V)'); axes[0].set_title('Output Voltage vs DC Bus')
    axes[0].legend(ncol=3); axes[0].set_xlim([0.02, t[-1]])
    axes[1].axhline(0, color='gray', lw=0.5)
    axes[1].set_xlabel('Time (s)'); axes[1].set_ylabel('V Error (V)')
    axes[1].set_title('Voltage Error'); axes[1].legend(ncol=3); axes[1].set_xlim([0.02, t[-1]])
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '06_voltage_sweep.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 06_voltage_sweep.png")
    print(f"\n{'Vdc(V)':<10} {'Vrms(V)':<10} {'THD(%)':<10} {'AmpErr(%)':<10}")
    print("-"*40)
    for m in all_metrics:
        print(f"{m['vdc']:<10.1f} {m['vout_rms']:<10.1f} {m['thd']:<10.2f} {m['amp_err']:<10.2f}")
    return all_metrics

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Inverter Simulation v1 — H-Bridge + Transformer + LC Filter + PR+PI Control')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for plots (default: current directory)')
    parser.add_argument('--V-dc', type=float, default=80.0, help='DC bus voltage (65-85V, default: 80.0)')
    parser.add_argument('--R-load', type=float, default=120.0, help='Load resistance in Ohm (default: 120.0)')
    parser.add_argument('--L-f', type=float, default=5e-3, help='Filter inductance in H (default: 5e-3)')
    parser.add_argument('--C-f', type=float, default=5e-6, help='Filter capacitance in F (default: 5e-6)')
    parser.add_argument('--Kp-v', type=float, default=0.12, help='PR voltage proportional gain (default: 0.12)')
    parser.add_argument('--Ki-v', type=float, default=0.10, help='PR voltage resonant gain (default: 0.10)')
    parser.add_argument('--Kp-i', type=float, default=0.15, help='PI current proportional gain (default: 0.15)')
    parser.add_argument('--Ki-i', type=float, default=300.0, help='PI current integral gain (default: 300.0)')
    parser.add_argument('--T-sim', type=float, default=0.30, help='Simulation duration in s (default: 0.30)')
    parser.add_argument('--no-sweeps', action='store_true', help='Skip parameter sweeps')
    parser.add_argument('--no-voltage-sweep', action='store_true', help='Skip voltage sweep')
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir) if args.output_dir else os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    params = PARAMS.copy()
    params.update({
        'V_dc': args.V_dc, 'R_load': args.R_load, 'L_f': args.L_f, 'C_f': args.C_f,
        'Kp_v': args.Kp_v, 'Ki_v': args.Ki_v, 'Kp_i': args.Kp_i, 'Ki_i': args.Ki_i,
        'T_sim': args.T_sim,
    })

    print("\n--- BASELINE SIMULATION ---")
    result = run_simulation(params)
    metrics = plot_all_results(result, output_dir)
    plot_summary_dashboard(result, output_dir)

    if not args.no_voltage_sweep:
        run_voltage_sweep(params, output_dir)

    if not args.no_sweeps:
        print("\n"+"="*60)
        print("PARAMETER SWEEPS")
        print("="*60)

        print("\n--- Sweeping filter inductance L ---")
        L_vals = np.linspace(0.5e-3, 5.0e-3, 8)
        sweep_L = run_parameter_sweep(params, 'L_f', L_vals)
        plot_sweep_results(sweep_L, 'L_f (H)', output_dir)

        print("\n--- Sweeping filter capacitance C ---")
        C_vals = np.linspace(0.5e-6, 5.0e-6, 8)
        sweep_C = run_parameter_sweep(params, 'C_f', C_vals)
        plot_sweep_results(sweep_C, 'C_f (F)', output_dir)

        print("\n--- Sweeping PR resonant gain Ki_v ---")
        Ki_vals = np.linspace(0.005, 0.1, 8)
        sweep_Ki = run_parameter_sweep(params, 'Ki_v', Ki_vals)
        plot_sweep_results(sweep_Ki, 'Ki_v', output_dir)

        print("\n--- Sweeping PI current gain Kp_i ---")
        Kpi_vals = np.linspace(0.01, 0.15, 8)
        sweep_Kpi = run_parameter_sweep(params, 'Kp_i', Kpi_vals)
        plot_sweep_results(sweep_Kpi, 'Kp_i', output_dir)

        print("\n"+"="*60)
        print("ALL DONE!")
        print("="*60)
        for f in sorted(os.listdir(output_dir)):
            if f.endswith('.png'): print(f"  {f}")
        print("="*60)

        print(f"\nOptimal params (by lowest THD from sweeps):")
        for name, data in [('L_f', sweep_L), ('C_f', sweep_C), ('Ki_v', sweep_Ki), ('Kp_i', sweep_Kpi)]:
            if data:
                best = min(data, key=lambda x: x['thd'])
                print(f"  {name} = {best['param_value']:.4g}  (THD={best['thd']:.2f}%, AmpErr={best['amp_err']:.2f}%)")

if __name__ == '__main__':
    main()
