"""
Single-Phase Inverter with Interleaved Boost Pre-Regulator
Topology: 65-85V DC -> Interleaved Boost (1/2-phase) -> 380V DC Bus -> H-Bridge -> LC Filter -> Load
Control Architectures:
  A: Outer PR Voltage + Inner PI Current
  B: Outer PR Voltage + Inner PR Current
  C: Synchronous dq with SOGI-based orthogonal signal generation
Thermal: Conduction + Switching + Inductor losses with RC thermal impedance
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import fft, signal
import warnings, os, itertools, argparse
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.max_open_warning': 0, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})

OUTPUT_DIR = os.getcwd()

# ============================================================
# THERMAL & LOSS CONSTANTS
# ============================================================
T_AMBIENT   = 25.0       # °C
R_THETA_JA  = 1.2        # °C/W
R_DS_ON     = 15e-3      # 15 mOhm SiC MOSFET
T_SW_TRANS  = 50e-9      # 50 ns switching transition time
ESR_L       = 50e-3      # 50 mOhm inductor ESR
ESR_L_BOOST = 50e-3      # 50 mOhm boost inductor ESR

# ============================================================
# SYSTEM PARAMETERS
# ============================================================
BOOST_PARAMS = {
    'L_b': 150e-6,          # Boost inductor per phase (H)
    'C_b': 100e-6,          # Boost output capacitor (F)
    'f_sw_b': 40000.0,      # Boost switching frequency (Hz) per phase
    'V_bus_ref': 380.0,     # Target boost output voltage (V)
    'Kp_b': 0.01,           # Boost PI proportional gain
    'Ki_b': 10.0,           # Boost PI integral gain
    'I_b_max': 100.0,       # Boost inductor current limit (A) per phase
}

INV_PARAMS = {
    'f_out': 50.0,          # Output frequency (Hz)
    'f_sw': 20000.0,        # Inverter switching frequency (Hz)
    'L_f': 5.0e-3,          # Filter inductance (H)
    'C_f': 5.0e-6,          # Filter capacitance (F)
    'V_out_rms': 240.0,     # Target output RMS voltage (V)
    'dt': 2e-6,             # Simulation time step (s)
    'T_sim': 0.3,           # Simulation duration (s)
    'f_pr_bw': 5.0,         # PR voltage controller bandwidth (Hz)
    'f_pr_i_bw': 3.0,      # PR current controller bandwidth (Hz)
}

# Control gains per architecture
CTRL_A = {   # PR(V) + PI(I)
    'Kp_v': 0.25, 'Ki_v': 0.20,
    'Kp_i': 0.40, 'Ki_i': 800.0,
    'I_max': 25.0,
}
CTRL_B = {   # PR(V) + PR(I)
    'Kp_v': 0.25, 'Ki_v': 0.20,
    'Kp_i': 0.10, 'Ki_i': 30.0,
    'I_max': 25.0,
}
CTRL_C = {   # dq with SOGI
    'Kp_vd': 0.3,  'Ki_vd': 30.0,
    'Kp_vq': 0.3,  'Ki_vq': 30.0,
    'Kp_id': 3.0,  'Ki_id': 150.0,
    'Kp_iq': 3.0,  'Ki_iq': 150.0,
    'I_max_d': 30.0, 'I_max_q': 20.0,
    'k_sogi': 0.8,
}
BOOST_CTRL = {'Kp_b': 0.05, 'Ki_b': 10.0}

POWER_STEPS = [1000, 2000, 3000]
R_LOADS = [240.0**2 / p for p in POWER_STEPS]

ARCH_NAMES = {0: 'PR+PI', 1: 'PR+PR', 2: 'dq+SOGI'}
BOOST_NAMES = {1: '1-Phase', 2: '2-Phase'}

# ============================================================
# DERIVED QUANTITIES
# ============================================================
V_PEAK_REF = INV_PARAMS['V_out_rms'] * np.sqrt(2)
W_OUT = 2 * np.pi * INV_PARAMS['f_out']

# ============================================================
# SOGI IMPLEMENTATION
# ============================================================
class SOGI:
    def __init__(self, w, k=1.414):
        self.w = w
        self.k = k
        self.x1 = 0.0
        self.x2 = 0.0

    def update(self, input_val, dt):
        self.x1 += dt * (-self.k * self.w * self.x1 - self.w * self.w * self.x2 + self.k * self.w * input_val)
        self.x2 += dt * self.x1
        return self.x1, self.w * self.x2  # alpha (in-phase), beta (quadrature)

# ============================================================
# THERMAL LOSS CALCULATION
# ============================================================
def calc_losses_boost(I_L_rms, I_L_peak, V_bus, f_sw, n_phases=1):
    I_ph = I_L_rms / max(n_phases, 1)
    I_pk_ph = I_L_peak / max(n_phases, 1)
    P_cond = I_ph**2 * R_DS_ON * n_phases
    P_sw = V_bus * I_pk_ph * f_sw * T_SW_TRANS * n_phases
    P_ind = I_ph**2 * ESR_L_BOOST * n_phases
    return P_cond, P_sw, P_ind

def calc_losses_inv(I_L_rms, I_L_peak, V_bus, f_sw):
    P_cond = I_L_rms**2 * R_DS_ON * 2.0
    P_sw = V_bus * I_L_peak * f_sw * T_SW_TRANS * 2.0
    P_ind = I_L_rms**2 * ESR_L
    return P_cond, P_sw, P_ind

def junction_temp(P_total):
    return T_AMBIENT + P_total * R_THETA_JA

# ============================================================
# STEADY-STATE ERROR
# ============================================================
def steady_state_error(v_ref, v_out, t, settle_time=0.10):
    idx = t >= settle_time
    if np.sum(idx) < 10:
        idx = np.arange(len(t)//2, len(t))
    rms_ref = np.sqrt(np.mean(v_ref[idx]**2))
    rms_out = np.sqrt(np.mean(v_out[idx]**2))
    err = v_ref[idx] - v_out[idx]
    rms_err = np.sqrt(np.mean(err**2))
    amp_err_pct = 100.0 * abs(rms_out - rms_ref) / rms_ref
    rel_err_pct = 100.0 * rms_err / rms_ref
    return {'rms_ref': rms_ref, 'rms_out': rms_out, 'rms_error': rms_err,
            'relative_error_pct': rel_err_pct, 'amp_error_pct': amp_err_pct}

# ============================================================
# THD CALCULATION
# ============================================================
def calc_thd(signal_data, fs, f0=50.0, num_harmonics=50, zeropad=2):
    n = len(signal_data)
    n_pad = int(2**np.ceil(np.log2(n)) * zeropad)
    window = np.hanning(n)
    spec = fft.fft(signal_data * window, n_pad)
    mag = 2.0 * np.abs(spec[:n_pad//2]) / n
    freqs = np.fft.fftfreq(n_pad, 1/fs)[:n_pad//2]
    k0 = int(f0 * n_pad / fs)
    k_range = slice(max(0, k0-3), min(len(mag), k0+4))
    pk_idx = k0 + np.argmax(mag[k_range]) - 3
    if 1 < pk_idx < len(mag) - 1:
        a, b, c = np.log(mag[pk_idx-1:pk_idx+2])
        delta = 0.5 * (a - c) / (a - 2*b + c)
        f0_actual = freqs[pk_idx] + delta * freqs[1]
        mag_fund = mag[pk_idx] * np.exp(0.5 * delta * (a - c) / (2*b - a - c))
    else:
        f0_actual = freqs[k0]
        mag_fund = mag[k0]
    harm_sq = 0.0
    for h in range(2, num_harmonics + 1):
        kh = int(h * f0_actual * n_pad / fs)
        if kh < len(mag):
            harm_sq += mag[kh]**2
    thd = 100.0 * np.sqrt(harm_sq) / mag_fund if mag_fund > 0 else 0.0
    return thd, f0_actual, {'freqs': freqs, 'mag': mag, 'f0': f0_actual, 'fund_mag': mag_fund}

# ============================================================
# SETTLING TIME ESTIMATION
# ============================================================
def settling_time(v_ref, v_out, t, tol=0.02):
    err = np.abs(v_ref - v_out)
    ref_amp = np.max(np.abs(v_ref))
    band = tol * ref_amp
    for i in range(len(t)-1, -1, -1):
        if err[i] > band:
            return t[min(i+1, len(t)-1)]
    return t[0]

# ============================================================
# BOOST CONVERTER SIMULATION STEP
# ============================================================
class BoostConverter:
    def __init__(self, params, n_phases=1):
        self.L_b = params['L_b']
        self.C_b = params['C_b']
        self.f_sw = params['f_sw_b']
        self.V_ref = params['V_bus_ref']
        self.Kp = BOOST_CTRL['Kp_b']
        self.Ki = BOOST_CTRL['Ki_b']
        self.I_max = params['I_b_max']
        self.n_phases = n_phases
        self.T_sw = 1.0 / self.f_sw
        self.reset()

    def reset(self):
        self.i_L = [0.0] * self.n_phases
        self.v_bus = 80.0
        self.x_int = 0.0
        self.duty = 1.0 - 80.0 / self.V_ref

    def step(self, V_dc_in, dt, i_inv, time, ctrl_update=False, dt_ctrl=0.0):
        switch_states = []
        for p in range(self.n_phases):
            phase_shift = p * 0.5 / self.f_sw
            carrier = ((time + phase_shift) * self.f_sw) % 1.0
            # Current limit override: if phase current exceeds limit, force switch OFF
            if self.i_L[p] >= self.I_max and carrier < self.duty:
                sw = 0.0  # force off to discharge inductor
            else:
                sw = 1.0 if carrier < self.duty else 0.0
            switch_states.append(sw)
            di = (V_dc_in - (1.0 - sw) * self.v_bus) / self.L_b
            self.i_L[p] += dt * di
            if self.i_L[p] < 0.0:
                self.i_L[p] = 0.0
        if ctrl_update and dt_ctrl > 0:
            e_bus = self.V_ref - self.v_bus
            d_ff = 1.0 - V_dc_in / self.V_ref
            d_pi_unsat = self.Kp * e_bus + self.Ki * self.x_int
            d_pi = np.clip(d_pi_unsat, -0.2, 0.2)
            d_raw = d_ff + d_pi
            d_clip = np.clip(d_raw, 0.05, 0.95)
            # Conditional integration: only integrate when not saturated in PI
            if abs(d_pi) < 0.19:
                self.x_int += dt_ctrl * e_bus
            self.duty = d_clip
        i_charge = sum((1.0 - switch_states[p]) * self.i_L[p] for p in range(self.n_phases))
        dv = (i_charge - i_inv) / self.C_b
        self.v_bus += dt * dv
        if self.v_bus < V_dc_in:
            self.v_bus = V_dc_in
        return self.v_bus, self.i_L

# ============================================================
# SIMULATION ENGINE
# ============================================================
def run_simulation(V_dc_in, R_load, arch_id, n_boost_phases, params=None, verbose=False):
    bp = BOOST_PARAMS.copy()
    ip = INV_PARAMS.copy()
    if params:
        bp.update(params.get('boost', {}))
        ip.update(params.get('inv', {}))

    dt = ip['dt']
    T_sim = ip['T_sim']
    f_out = ip['f_out']
    f_sw = ip['f_sw']
    w_out = 2 * np.pi * f_out
    T_sw = 1.0 / f_sw
    n_steps = int(T_sim / dt)
    t = np.linspace(0, T_sim, n_steps)
    ctrl_period = max(1, int(T_sw / dt))

    V_peak_ref = ip['V_out_rms'] * np.sqrt(2)
    L_f = ip['L_f']; L_f_inv = 1.0 / L_f
    C_f = ip['C_f']; C_f_inv = 1.0 / C_f
    V_bus_ref = bp['V_bus_ref']

    # Boost converter
    boost = BoostConverter(bp, n_boost_phases)
    boost_sw_period = max(1, int(boost.T_sw / dt))
    f_pr_bw = ip['f_pr_bw']
    f_pr_i_bw = ip['f_pr_i_bw']
    zeta_pr = f_pr_bw / f_out
    zeta_pr_i = f_pr_i_bw / f_out

    # Inverter state
    i_L_inv = 0.0; v_C = 0.0
    modulation = 0.0; i_ref = 0.0

    # Control states
    if arch_id in (0, 1):
        ca = CTRL_A if arch_id == 0 else CTRL_B
        Kp_v = ca['Kp_v']; Ki_v = ca['Ki_v']
        Kp_i = ca['Kp_i']; Ki_i = ca['Ki_i']
        I_max = ca['I_max']
        x1_pr_v = 0.0; x2_pr_v = 0.0
        if arch_id == 0:
            x_pi = 0.0
        else:
            x1_pr_i = 0.0; x2_pr_i = 0.0
    else:
        cc = CTRL_C
        k_sogi = cc['k_sogi']
        Kp_vd = cc['Kp_vd']; Ki_vd = cc['Ki_vd']
        Kp_vq = cc['Kp_vq']; Ki_vq = cc['Ki_vq']
        Kp_id = cc['Kp_id']; Ki_id = cc['Ki_id']
        Kp_iq = cc['Kp_iq']; Ki_iq = cc['Ki_iq']
        I_max_d = cc['I_max_d']; I_max_q = cc['I_max_q']
        sogi_v = SOGI(w_out, k_sogi)
        sogi_i = SOGI(w_out, k_sogi)
        x_id_i = 0.0; x_iq_i = 0.0
        x_vd_i = 0.0; x_vq_i = 0.0

    # Arrays
    v_out_arr = np.zeros(n_steps)
    i_L_arr = np.zeros(n_steps)
    i_ref_arr = np.zeros(n_steps)
    mod_arr = np.zeros(n_steps)
    v_bus_arr = np.zeros(n_steps)
    i_b1_arr = np.zeros(n_steps)
    i_b2_arr = np.zeros(n_steps) if n_boost_phases >= 2 else np.zeros(n_steps)
    e_v_arr = np.zeros(n_steps)

    # Thermal accumulators
    p_cond_acc = 0.0; p_sw_acc = 0.0; p_ind_acc = 0.0
    n_thermal = 0

    carrier = signal.sawtooth(2 * np.pi * f_sw * t + np.pi/2, 0.5)

    for i in range(n_steps):
        time = t[i]
        v_ref_i = V_peak_ref * np.sin(w_out * time)

        # --- Boost control update (at boost switching rate) ---
        if i % boost_sw_period == 0:
            boost_ctrl = True
            dt_boost = boost_sw_period * dt
        else:
            boost_ctrl = False
            dt_boost = 0.0

        # --- Inverter control update (at inverter switching rate) ---
        if i % ctrl_period == 0:
            dt_ctrl = ctrl_period * dt

            if arch_id == 0:  # PR(V) + PI(I)
                e_v = v_ref_i - v_C
                x1_pr_v += dt_ctrl * (e_v - 2 * zeta_pr * w_out * x1_pr_v - w_out * x2_pr_v)
                x2_pr_v += dt_ctrl * (w_out * x1_pr_v)
                y_r = 2 * zeta_pr * w_out * x1_pr_v
                i_ref = np.clip(Kp_v * e_v + Ki_v * y_r, -I_max, I_max)

                e_i = i_ref - i_L_inv
                x_pi += dt_ctrl * e_i
                mod_unsat = Kp_i * e_i + Ki_i * x_pi
                mod_new = np.clip(mod_unsat, -0.95, 0.95)
                if Ki_i != 0:
                    x_pi += dt_ctrl * (mod_new - mod_unsat) / Ki_i
                modulation = mod_new

            elif arch_id == 1:  # PR(V) + PR(I)
                e_v = v_ref_i - v_C
                x1_pr_v += dt_ctrl * (e_v - 2 * zeta_pr * w_out * x1_pr_v - w_out * x2_pr_v)
                x2_pr_v += dt_ctrl * (w_out * x1_pr_v)
                y_r = 2 * zeta_pr * w_out * x1_pr_v
                i_ref = np.clip(Kp_v * e_v + Ki_v * y_r, -I_max, I_max)

                e_i = i_ref - i_L_inv
                x1_pr_i += dt_ctrl * (e_i - 2 * zeta_pr_i * w_out * x1_pr_i - w_out * x2_pr_i)
                x2_pr_i += dt_ctrl * (w_out * x1_pr_i)
                y_r_i = 2 * zeta_pr_i * w_out * x1_pr_i
                mod_unsat = Kp_i * e_i + Ki_i * y_r_i
                modulation = np.clip(mod_unsat, -0.95, 0.95)

            else:  # dq + SOGI
                theta = w_out * time
                v_alpha, v_beta = sogi_v.update(v_C, dt_ctrl)
                v_d = v_alpha * np.cos(theta) + v_beta * np.sin(theta)
                v_q = -v_alpha * np.sin(theta) + v_beta * np.cos(theta)

                i_alpha, i_beta = sogi_i.update(i_L_inv, dt_ctrl)
                i_d = i_alpha * np.cos(theta) + i_beta * np.sin(theta)
                i_q = -i_alpha * np.sin(theta) + i_beta * np.cos(theta)

                e_vd = V_peak_ref - v_d
                e_vq = 0.0 - v_q
                x_vd_i += dt_ctrl * e_vd
                x_vq_i += dt_ctrl * e_vq
                i_d_ref = np.clip(Kp_vd * e_vd + Ki_vd * x_vd_i, -I_max_d, I_max_d)
                i_q_ref = np.clip(Kp_vq * e_vq + Ki_vq * x_vq_i, -I_max_q, I_max_q)

                e_id = i_d_ref - i_d
                e_iq = i_q_ref - i_q
                x_id_i += dt_ctrl * e_id
                x_iq_i += dt_ctrl * e_iq
                v_d_mod = Kp_id * e_id + Ki_id * x_id_i
                v_q_mod = Kp_iq * e_iq + Ki_iq * x_iq_i

                v_d_ref_mod = v_d_mod - w_out * L_f * i_q + v_d
                v_q_ref_mod = v_q_mod + w_out * L_f * i_d + v_q

                v_alpha_mod = v_d_ref_mod * np.cos(theta) - v_q_ref_mod * np.sin(theta)
                modulation = np.clip(v_alpha_mod / boost.v_bus, -0.95, 0.95) if boost.v_bus > 0 else 0.0

            i_ref_arr[i] = i_ref if arch_id != 2 else i_d_ref
            e_v_arr[i] = e_v if arch_id != 2 else v_ref_i - v_C

        # --- Boost step ---
        v_bus, i_boost = boost.step(V_dc_in, dt, modulation * i_L_inv, time,
                                     ctrl_update=boost_ctrl, dt_ctrl=boost_sw_period * dt if boost_ctrl else 0.0)
        v_bus_val = boost.v_bus

        # --- Inverter PWM + Plant ---
        v_hb = v_bus_val if modulation > carrier[i] else -v_bus_val

        # RK2 for LC filter
        k1_diL = (v_hb - v_C) * L_f_inv
        k1_dvC = (i_L_inv - v_C / R_load) * C_f_inv
        i_L_mid = i_L_inv + 0.5 * dt * k1_diL
        v_C_mid = v_C + 0.5 * dt * k1_dvC
        i_L_inv += dt * (v_hb - v_C_mid) * L_f_inv
        v_C += dt * (i_L_mid - v_C_mid / R_load) * C_f_inv

        v_out_arr[i] = v_C
        i_L_arr[i] = i_L_inv
        mod_arr[i] = modulation
        v_bus_arr[i] = v_bus_val
        i_b1_arr[i] = i_boost[0] if n_boost_phases >= 1 else 0.0
        if n_boost_phases >= 2:
            i_b2_arr[i] = i_boost[1] if len(i_boost) >= 2 else i_boost[0]

        # --- Thermal accumulation ---
        if i % ctrl_period == 0:
            p_cond_acc += i_L_inv**2 * R_DS_ON * 2.0
            p_sw_acc += v_bus_val * abs(i_L_inv) * f_sw * T_SW_TRANS * 2.0
            p_ind_acc += i_L_inv**2 * ESR_L
            n_thermal += 1

    # Final thermal and efficiency
    if n_thermal > 0:
        P_cond_inv = p_cond_acc / n_thermal
        P_sw_inv = p_sw_acc / n_thermal
        P_ind_inv = p_ind_acc / n_thermal
    else:
        P_cond_inv = P_sw_inv = P_ind_inv = 0.0

    ss_idx = int(0.5 * n_steps)
    i_b1_rms = np.sqrt(np.mean(i_b1_arr[ss_idx:]**2))
    i_L_boost_rms = i_b1_rms
    i_b_peak = max(np.max(np.abs(i_b1_arr[ss_idx:])), 0.1)
    if n_boost_phases >= 2:
        i_b2_rms = np.sqrt(np.mean(i_b2_arr[ss_idx:]**2))
        i_L_boost_rms = np.sqrt(i_b1_rms**2 + i_b2_rms**2)
        i_b_peak = max(i_b_peak, np.max(np.abs(i_b2_arr[ss_idx:])))
    i_in_total = i_b1_arr + i_b2_arr if n_boost_phases >= 2 else i_b1_arr
    i_ripple_pkpk = np.ptp(i_in_total[-1000:]) if len(i_in_total) > 1000 else 0.0

    P_cond_b, P_sw_b, P_ind_b = calc_losses_boost(
        i_L_boost_rms, i_b_peak, v_bus_val, boost.f_sw, n_boost_phases)

    P_total = P_cond_inv + P_sw_inv + P_ind_inv + P_cond_b + P_sw_b + P_ind_b
    T_j = junction_temp(P_total)
    v_out_rms_half = np.sqrt(np.mean(v_out_arr[ss_idx:]**2))
    P_out = v_out_rms_half**2 / R_load
    eff = 100.0 * P_out / (P_out + P_total) if (P_out + P_total) > 0 else 0.0

    # Metrics
    ss = steady_state_error(
        V_peak_ref * np.sin(w_out * t), v_out_arr, t)
    thd, f0_act, _ = calc_thd(v_out_arr, 1/dt, ip['f_out'])
    t_settle = settling_time(
        V_peak_ref * np.sin(w_out * t), v_out_arr, t)

    results = {
        't': t, 'v_ref': V_peak_ref * np.sin(w_out * t), 'v_out': v_out_arr,
        'i_L': i_L_arr, 'i_ref': i_ref_arr, 'modulation': mod_arr,
        'v_bus': v_bus_arr, 'i_b1': i_b1_arr, 'i_b2': i_b2_arr,
        'thd': thd, 'f0': f0_act,
        'vout_rms': ss['rms_out'], 'amp_error': ss['amp_error_pct'],
        'rms_error': ss['rms_error'], 'rel_error': ss['relative_error_pct'],
        'settling_time': t_settle,
        'P_cond_inv': P_cond_inv, 'P_sw_inv': P_sw_inv, 'P_ind_inv': P_ind_inv,
        'P_cond_b': P_cond_b, 'P_sw_b': P_sw_b, 'P_ind_b': P_ind_b,
        'P_total': P_total, 'T_j': T_j, 'efficiency': eff,
        'P_out': P_out, 'n_boost_phases': n_boost_phases,
        'arch_id': arch_id, 'V_dc_in': V_dc_in, 'R_load': R_load,
        'i_boost_ripple_pp': i_ripple_pkpk,
    }
    if verbose:
        print(f"  Vbus={v_bus_val:.1f}V  Vout={ss['rms_out']:.1f}V  THD={thd:.2f}%  "
              f"AmpErr={ss['amp_error_pct']:.2f}%  Eff={eff:.1f}%  Tj={T_j:.1f}C  "
              f"Settle={t_settle*1000:.0f}ms")
    return results

# ============================================================
# COMPARISON RUNNER
# ============================================================
def run_comparison():
    configs = list(itertools.product([0, 1, 2], [1, 2], POWER_STEPS))
    all_results = []
    print("=" * 100)
    print("COMPARISON MATRIX: Arch x Boost Phases x Power")
    print("=" * 100)
    for arch_id, n_ph, pwr in configs:
        R_load = 240.0**2 / pwr
        arch_name = ARCH_NAMES[arch_id]
        boost_name = BOOST_NAMES[n_ph]
        label = f"{arch_name} / {boost_name} / {pwr//1000}kW"
        print(f"\n--- {label} ---")
        res = run_simulation(V_dc_in=80.0, R_load=R_load,
                             arch_id=arch_id, n_boost_phases=n_ph, verbose=True)
        res['config_label'] = label
        res['power_kw'] = pwr / 1000.0
        res['arch_name'] = arch_name
        res['boost_name'] = boost_name
        all_results.append(res)
    return all_results

# ============================================================
# VISUALIZATION
# ============================================================
def plot_comparison_table(all_results):
    print("\n" + "=" * 140)
    print(f"{'Control Loop':<16} {'Boost':<10} {'Power(kW)':<10} {'THD(%)':<10} "
          f"{'AmpErr(%)':<10} {'Settle(ms)':<12} {'Eff(%)':<10} {'Tj(C)':<10} {'Losses(W)':<10}")
    print("-" * 140)
    for r in all_results:
        print(f"{r['arch_name']:<16} {r['boost_name']:<10} {r['power_kw']:<10.1f} "
              f"{r['thd']:<10.2f} {r['amp_error']:<10.2f} {r['settling_time']*1000:<12.0f} "
              f"{r['efficiency']:<10.1f} {r['T_j']:<10.1f} {r['P_total']:<10.1f}")
    print("=" * 140)

def plot_efficiency_thermal(all_results):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {'PR+PI': '#2196F3', 'PR+PR': '#FF9800', 'dq+SOGI': '#4CAF50'}
    markers = {1: 'o', 2: 's'}
    for r in all_results:
        c = colors.get(r['arch_name'], '#333')
        m = markers.get(r['n_boost_phases'], 'o')
        ls = '-' if r['n_boost_phases'] == 1 else '--'
        axes[0].plot(r['power_kw'], r['efficiency'], marker=m, linestyle=ls, color=c, lw=2, ms=8,
                     label=f"{r['arch_name']} / {r['boost_name']}")
        axes[1].plot(r['power_kw'], r['T_j'], marker=m, linestyle=ls, color=c, lw=2, ms=8)
        axes[2].plot(r['power_kw'], r['P_cond_inv']+r['P_sw_inv']+r['P_ind_inv']+r['P_cond_b']+r['P_sw_b']+r['P_ind_b'],
                     marker=m, linestyle=ls, color=c, lw=2, ms=8)
    axes[0].set_xlabel('Power (kW)'); axes[0].set_ylabel('Efficiency (%)')
    axes[0].set_title('Efficiency vs Power'); axes[0].legend(fontsize=7, loc='lower left')
    axes[0].set_ylim(90, 100); axes[0].grid(True)
    axes[1].set_xlabel('Power (kW)'); axes[1].set_ylabel('Junction Temp (°C)')
    axes[1].set_title('T_j vs Power'); axes[1].grid(True)
    axes[2].set_xlabel('Power (kW)'); axes[2].set_ylabel('Total Losses (W)')
    axes[2].set_title('Losses vs Power'); axes[2].grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '10_efficiency_thermal.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 10_efficiency_thermal.png")

def plot_interleaving_detail(all_results):
    r = None
    for res in all_results:
        if res['n_boost_phases'] == 2 and res['arch_name'] == 'PR+PI' and abs(res['power_kw'] - 2.0) < 0.1:
            r = res
            break
    if r is None:
        for res in all_results:
            if res['n_boost_phases'] == 2 and res['arch_name'] == 'PR+PI':
                r = res; break
    if r is None:
        print("No 2-phase result found for interleaving detail")
        return

    t = r['t']
    mask = (t >= 0.10) & (t <= 0.101)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(t[mask], r['i_b1'][mask], 'b-', lw=1.5, label='Phase 1 Current')
    axes[0].plot(t[mask], r['i_b2'][mask], 'r-', lw=1.5, label='Phase 2 Current')
    axes[0].set_ylabel('Current (A)'); axes[0].legend(); axes[0].set_title('Boost Phase Currents (2-Phase Interleaved)')
    i_total = r['i_b1'] + r['i_b2']
    axes[1].plot(t[mask], i_total[mask], 'k-', lw=2, label='Total Input Current')
    axes[1].set_ylabel('Current (A)'); axes[1].legend(); axes[1].set_title('Combined Input Current (Ripple Cancellation)')
    axes[2].plot(t[mask], r['v_bus'][mask], 'g-', lw=2, label='DC Bus Voltage')
    axes[2].set_ylabel('Voltage (V)'); axes[2].set_xlabel('Time (s)')
    axes[2].legend(); axes[2].set_title('Boost Output Voltage (380V Bus)')
    axes[2].axhline(y=380, color='gray', ls='--', lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '11_interleaving_detail.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 11_interleaving_detail.png")

def plot_boost_phase_comparison(all_results):
    arch_colors = {'PR+PI': '#2196F3', 'PR+PR': '#FF9800', 'dq+SOGI': '#4CAF50'}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for arch in ['PR+PI', 'PR+PR', 'dq+SOGI']:
        for n_ph in [1, 2]:
            pts = [r for r in all_results if r['arch_name'] == arch and r['n_boost_phases'] == n_ph]
            pts.sort(key=lambda x: x['power_kw'])
            kw = [p['power_kw'] for p in pts]
            c = arch_colors[arch]
            ls = '-' if n_ph == 1 else '--'
            lbl = f'{arch}/{n_ph}ph'
            axes[0, 0].plot(kw, [p['efficiency'] for p in pts], marker='o', ls=ls, color=c, lw=2, ms=7, label=lbl)
            axes[0, 1].plot(kw, [p['P_total'] for p in pts], marker='o', ls=ls, color=c, lw=2, ms=7, label=lbl)
            axes[0, 2].plot(kw, [p['T_j'] for p in pts], marker='o', ls=ls, color=c, lw=2, ms=7, label=lbl)
            axes[1, 0].plot(kw, [p['thd'] for p in pts], marker='o', ls=ls, color=c, lw=2, ms=7, label=lbl)
            axes[1, 1].plot(kw, [p['amp_error'] for p in pts], marker='o', ls=ls, color=c, lw=2, ms=7, label=lbl)

    # Ripple comparison: pick dq+SOGI at 2kW for both phases and zoom into input currents
    r1 = r2 = None
    for r in all_results:
        if r['arch_name'] == 'dq+SOGI' and abs(r['power_kw'] - 2.0) < 0.1:
            if r['n_boost_phases'] == 1:
                r1 = r
            if r['n_boost_phases'] == 2:
                r2 = r
    ax_rip = axes[1, 2]
    if r1 is not None and r2 is not None:
        t1 = r1['t']; t2 = r2['t']
        mask1 = (t1 >= 0.10) & (t1 <= 0.102)
        mask2 = (t2 >= 0.10) & (t2 <= 0.102)
        # 1-phase: only i_b1 is the input current
        ax_rip.plot(t1[mask1], r1['i_b1'][mask1], 'b-', lw=1.5, label='1-Phase Input')
        # 2-phase: sum of both phases
        i_total_2ph = r2['i_b1'] + r2['i_b2']
        ax_rip.plot(t2[mask2], i_total_2ph[mask2], 'r-', lw=1.5, label='2-Phase Input')
        ax_rip.set_ylabel('Current (A)'); ax_rip.set_xlabel('Time (s)')
        ax_rip.legend(fontsize=8); ax_rip.set_title('Input Current Ripple: 1-Phase vs 2-Phase (dq+SOGI, 2kW)')
    else:
        ax_rip.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax_rip.transAxes)

    axes[0, 0].set_ylabel('Efficiency (%)'); axes[0, 0].set_title('Efficiency')
    axes[0, 0].legend(fontsize=7, loc='lower right')
    axes[0, 1].set_ylabel('Losses (W)'); axes[0, 1].set_title('Total Losses')
    axes[0, 1].legend(fontsize=7)
    axes[0, 2].set_ylabel('T_j (°C)'); axes[0, 2].set_title('Junction Temperature')
    axes[0, 2].legend(fontsize=7)
    axes[1, 0].set_ylabel('THD (%)'); axes[1, 0].set_xlabel('Power (kW)')
    axes[1, 0].set_title('THD'); axes[1, 0].legend(fontsize=7)
    axes[1, 0].axhline(y=3, color='gray', ls=':', lw=0.8)
    axes[1, 1].set_ylabel('Amp Error (%)'); axes[1, 1].set_xlabel('Power (kW)')
    axes[1, 1].set_title('Amplitude Error'); axes[1, 1].legend(fontsize=7)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle('Boost Phase Count Comparison (solid=1-phase, dashed=2-phase)', fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '14_boost_phase_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 14_boost_phase_comparison.png")

def plot_control_comparison(all_results):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    arch_colors = {'PR+PI': '#2196F3', 'PR+PR': '#FF9800', 'dq+SOGI': '#4CAF50'}
    for r in all_results:
        if r['n_boost_phases'] != 2 or abs(r['power_kw'] - 2.0) > 0.1:
            continue
        c = arch_colors.get(r['arch_name'], '#333')
        t_plot = r['t'][r['t'] >= 0.1]
        idx = np.arange(len(r['t']))[r['t'] >= 0.1]
        axes[0, 0].plot(t_plot, r['v_ref'][idx], 'k--', lw=0.8)
        axes[0, 0].plot(t_plot, r['v_out'][idx], color=c, lw=1.2,
                        label=r['arch_name'])
    axes[0, 0].set_title('Output Voltage (2-Phase Boost, 2kW)')
    axes[0, 0].set_ylabel('Voltage (V)'); axes[0, 0].legend(fontsize=8)

    for ax_idx, metric in enumerate(['thd', 'amp_error', 'efficiency', 'T_j', 'settling_time']):
        row = (ax_idx + 1) // 3
        col = (ax_idx + 1) % 3
        for r in all_results:
            if r['n_boost_phases'] != 2:
                continue
            c = arch_colors.get(r['arch_name'], '#333')
            m = 'o' if r['n_boost_phases'] == 1 else 's'
            axes[row, col].plot(r['power_kw'], r[metric], marker=m, color=c, lw=2, ms=8)
        ylabels = {'thd': 'THD (%)', 'amp_error': 'Amp Error (%)',
                   'efficiency': 'Efficiency (%)', 'T_j': 'T_j (C)',
                   'settling_time': 'Settle (s)'}
        axes[row, col].set_xlabel('Power (kW)')
        axes[row, col].set_ylabel(ylabels.get(metric, metric))
        axes[row, col].set_title(f'{ylabels.get(metric, metric)} vs Power')
        axes[row, col].grid(True)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '12_control_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 12_control_comparison.png")

def plot_thd_comparison(all_results):
    fig, ax = plt.subplots(figsize=(12, 5))
    arch_styles = {'PR+PI': {'color': '#2196F3', 'hatch': ''},
                   'PR+PR': {'color': '#FF9800', 'hatch': '//'},
                   'dq+SOGI': {'color': '#4CAF50', 'hatch': '..'}}
    labels_power = ['1kW', '2kW', '3kW']
    x = np.arange(3)
    width = 0.25
    for idx, arch in enumerate(['PR+PI', 'PR+PR', 'dq+SOGI']):
        vals = []
        for pwr in [1.0, 2.0, 3.0]:
            matched = [r for r in all_results if r['arch_name'] == arch
                       and abs(r['power_kw'] - pwr) < 0.1 and r['n_boost_phases'] == 2]
            vals.append(matched[0]['thd'] if matched else 0)
        style = arch_styles[arch]
        bars = ax.bar(x + idx*width, vals, width, label=arch,
                      color=style['color'], alpha=0.85, edgecolor='k', linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{v:.1f}%', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels_power)
    ax.set_ylabel('THD (%)')
    ax.set_title('THD Comparison: Control Architectures (2-Phase Boost)')
    ax.axhline(y=3.0, color='r', ls='--', lw=1, label='3% Target')
    ax.legend(fontsize=8)
    ax.set_ylim(0, max(8, max([r['thd'] for r in all_results if r['n_boost_phases'] == 2]) * 1.2))
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '13_thd_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: 13_thd_comparison.png")

# ============================================================
# SINGLE-RUN DIAGNOSTIC PLOTS
# ============================================================
def plot_single_run(results):
    t = results['t']
    fig, axes = plt.subplots(3, 2, figsize=(16, 10))
    # Voltage
    mask = t >= 0.05
    axes[0, 0].plot(t[mask], results['v_ref'][mask], 'k--', lw=0.8, label='V_ref')
    axes[0, 0].plot(t[mask], results['v_out'][mask], 'b-', lw=1.2, label='V_out')
    axes[0, 0].set_ylabel('Voltage (V)'); axes[0, 0].legend(); axes[0, 0].set_title('Output Voltage')
    # Current
    axes[0, 1].plot(t[mask], results['i_ref'][mask] if 'i_ref' in results else np.zeros_like(t[mask]),
                    'k--', lw=0.8, label='I_ref')
    axes[0, 1].plot(t[mask], results['i_L'][mask], 'r-', lw=1.2, label='I_L')
    axes[0, 1].set_ylabel('Current (A)'); axes[0, 1].legend(); axes[0, 1].set_title('Inductor Current')
    # Modulation
    axes[1, 0].plot(t[mask], results['modulation'][mask], 'g-', lw=1)
    axes[1, 0].set_ylabel('Modulation'); axes[1, 0].set_title('Modulation Signal')
    axes[1, 0].axhline(y=0.95, color='r', ls='--', lw=0.5)
    axes[1, 0].axhline(y=-0.95, color='r', ls='--', lw=0.5)
    # DC Bus
    axes[1, 1].plot(t, results['v_bus'], 'purple', lw=1)
    axes[1, 1].axhline(y=380, color='gray', ls='--', lw=0.8)
    axes[1, 1].set_ylabel('Voltage (V)'); axes[1, 1].set_title('DC Bus Voltage')
    axes[1, 1].set_ylim(0, 420)
    # Boost currents
    axes[2, 0].plot(t, results['i_b1'], lw=0.8, label='Phase 1')
    if np.any(results.get('i_b2', np.zeros_like(t)) != 0):
        axes[2, 0].plot(t, results['i_b2'], lw=0.8, label='Phase 2')
    axes[2, 0].set_ylabel('Current (A)'); axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].legend(); axes[2, 0].set_title('Boost Phase Currents')
    # Steady-state detail
    ss_mask = t >= 0.15
    axes[2, 1].plot(t[ss_mask], results['v_ref'][ss_mask], 'k--', lw=0.8)
    axes[2, 1].plot(t[ss_mask], results['v_out'][ss_mask], 'b-', lw=1.2)
    axes[2, 1].set_ylabel('Voltage (V)'); axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].set_title(f'Steady State (THD={results["thd"]:.2f}%)')

    info = (f"Arch={ARCH_NAMES.get(results['arch_id'], '?')}  "
            f"Boost={BOOST_NAMES.get(results['n_boost_phases'], '?')}  "
            f"Vout={results['vout_rms']:.1f}V  "
            f"THD={results['thd']:.2f}%  AmpErr={results['amp_error']:.2f}%  "
            f"Eff={results['efficiency']:.1f}%  Tj={results['T_j']:.1f}C")
    fig.suptitle(info, fontsize=10)
    fig.tight_layout()
    fname = f'diagnostic_{ARCH_NAMES.get(results["arch_id"], "x")}_B{BOOST_NAMES.get(results["n_boost_phases"], "x")}.png'
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {fname}")

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Inverter Simulation v2 — Interleaved Boost + H-Bridge + LC Filter (3 Control Architectures)')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for plots (default: current directory)')
    parser.add_argument('--V-dc-in', type=float, default=80.0, help='DC input voltage (default: 80.0)')
    parser.add_argument('--R-load', type=float, default=None,
                        help='Load resistance in Ohm (default: auto from power)')
    parser.add_argument('--power', type=float, default=2.0, help='Power level in kW (default: 2.0)')
    parser.add_argument('--arch', type=int, default=None, choices=[0, 1, 2],
                        help='Control architecture: 0=PR+PI, 1=PR+PR, 2=dq+SOGI (default: all)')
    parser.add_argument('--boost-phases', type=int, default=None, choices=[1, 2],
                        help='Boost converter phases (default: both)')
    parser.add_argument('--no-sweep', action='store_true', help='Skip DC voltage sweep')
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = os.path.abspath(args.output_dir) if args.output_dir else os.getcwd()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ALL_RESULTS = run_comparison()
    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    plot_comparison_table(ALL_RESULTS)

    print("\nGenerating comparative plots...")
    plot_efficiency_thermal(ALL_RESULTS)
    plot_interleaving_detail(ALL_RESULTS)
    plot_boost_phase_comparison(ALL_RESULTS)
    plot_control_comparison(ALL_RESULTS)
    plot_thd_comparison(ALL_RESULTS)

    print("\nGenerating single-run diagnostics...")
    for r in ALL_RESULTS:
        if r['n_boost_phases'] == 2 and abs(r['power_kw'] - 2.0) < 0.1:
            plot_single_run(r)

    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)

    if not args.no_sweep:
        print("\n" + "=" * 60)
        print("DC INPUT VOLTAGE SWEEP (dq+SOGI / 2-Phase / 2kW)")
        print("=" * 60)
        print(f"{'V_dc (V)':<10} {'Vbus (V)':<10} {'Vout (V)':<10} {'THD (%)':<10} {'AmpErr (%)':<10} {'Eff (%)':<10} {'Tj (C)':<10}")
        print("-" * 70)
        for Vdc in [65, 70, 75, 80, 85]:
            r = run_simulation(V_dc_in=float(Vdc), R_load=240**2/2000,
                               arch_id=2, n_boost_phases=2, verbose=False)
            print(f"{Vdc:<10.1f} {r['v_bus'][-1]:<10.1f} "
                  f"{r['vout_rms']:<10.1f} {r['thd']:<10.2f} {r['amp_error']:<10.2f} {r['efficiency']:<10.2f} {r['T_j']:<10.1f}")
        print("-" * 70)

if __name__ == '__main__':
    main()
