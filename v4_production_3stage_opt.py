"""
Production-Grade 2-Phase Interleaved Boost + Single-Phase Inverter (LCL)
=======================================================================
Input:  65-85V DC battery (nominal 80V)
Boost:  Interleaved (1/2-phase) @ 40kHz per phase -> 380V DC bus
Inverter: H-Bridge @ 20kHz -> LCL filter -> 240V RMS / 50Hz output
Control: dq-SOGI + parallel-nested PI + multi-harmonic resonant
         (2w0,4w0,6w0) with vector sum + IVFF
Features: LCL filter (-60dB/dec), duty-ratio-dependent dead-time
          compensation, 1-sample delay, saturable inductor (L_f1),
          2-layer RC thermal, phase shedding, 3-stage optimization
          (LC + dq gains + resonant Kr sweep), T_sim >= 1.0s thermal burn
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from scipy import fft, signal
import warnings, os, itertools, time, argparse
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.max_open_warning': 0, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})

OUTPUT_DIR = os.getcwd()

# ============================================================
# THERMAL & PHYSICAL CONSTANTS
# ============================================================
T_AMBIENT   = 25.0
R_THETA_JC  = 0.28
# R_THETA_CS  = 0.15 #Heat is more
R_THETA_CS  = 0.05 
# R_THETA_SA  = 0.45 #Heat is more
R_THETA_SA  = 0.20
R_JA_TOTAL  = R_THETA_JC + R_THETA_CS + R_THETA_SA
C_THETA_J   = 0.5
C_THETA_C   = 5.0
# R_DS_ON     = 15e-3  #Heat is more
R_DS_ON     = 7.5e-3 #parallel switches for 2 s
T_SW_TRANS  = 50e-9
# ESR_L_BOOST = 50e-3 #heat is more
ESR_L_BOOST = 15e-3
DEAD_TIME   = 1.5e-6

# ============================================================
# SYSTEM PARAMETERS (defaults, overwritten by optimization)
# ============================================================
BOOST_PARAMS = {
    'L_b': 150e-6, 'C_b': 100e-6, 'f_sw_b': 40000.0,
    'V_bus_ref': 380.0, 'I_b_max': 100.0,
}
INV_PARAMS = {
    'f_out': 50.0, 'f_sw': 20000.0,
    'L_f1': 1.0e-3, 'C_f': 4.7e-6, 'L_f2': 0.5e-3,
    'R_f1': 18e-3, 'R_f2': 10e-3, 'R_cf': 2e-3,
    'V_out_rms': 240.0, 'dt': 2e-6, 'T_sim': 1.0,
}
CTRL_PARAMS = {
    'Kp_v': 0.9, 'Ki_v': 80.0,
    'Kp_id': 4.0, 'Ki_id': 200.0,
    'Kp_iq': 4.0, 'Ki_iq': 200.0,
    'I_max_d': 30.0, 'I_max_q': 20.0,
    'k_sogi': 1.2,
    'Kr_2': 25.0, 'Kr_4': 12.0, 'Kr_6': 6.0,
}
POWER_STEPS = [1000, 2000, 3000]
R_LOADS = [240.0**2 / p for p in POWER_STEPS]

# ============================================================
# THERMAL NETWORK (2-layer RC model)
# ============================================================
class ThermalNetwork:
    def __init__(self, name='device'):
        self.name = name
        self.T_j = T_AMBIENT
        self.T_c = T_AMBIENT
    def step(self, P_loss, dt):
        dTj = (P_loss - (self.T_j - self.T_c) / R_THETA_JC) / C_THETA_J
        dTc = ((self.T_j - self.T_c) / R_THETA_JC - (self.T_c - T_AMBIENT) / (R_THETA_CS + R_THETA_SA)) / C_THETA_C
        self.T_j += dt * dTj
        self.T_c += dt * dTc

# ============================================================
# BOOST CONVERTER
# ============================================================
class BoostConverter:
    def __init__(self, params, n_phases=2):
        self.L_b = params['L_b']
        self.C_b = params['C_b']
        self.f_sw = params['f_sw_b']
        self.V_ref = params['V_bus_ref']
        self.I_max = params['I_b_max']
        self.n_phases = n_phases
        self.thermal = ThermalNetwork('boost')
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
            if self.i_L[p] >= self.I_max and carrier < self.duty:
                sw = 0.0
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
            d_pi_u = 0.05 * e_bus + 10.0 * self.x_int
            d_pi = np.clip(d_pi_u, -0.2, 0.2)
            d_clip = np.clip(d_ff + d_pi, 0.05, 0.95)
            if abs(d_pi) < 0.19:
                self.x_int += dt_ctrl * e_bus
            self.duty = d_clip
        i_charge = sum((1.0 - switch_states[p]) * self.i_L[p] for p in range(self.n_phases))
        self.v_bus += dt * (i_charge - i_inv) / self.C_b
        if self.v_bus < V_dc_in:
            self.v_bus = V_dc_in
        iL_total = sum(self.i_L)
        p_cond = sum(il**2 * R_DS_ON for il in self.i_L)
        p_sw = self.v_bus * max(abs(iL_total), 0.1) * self.f_sw * T_SW_TRANS * self.n_phases
        p_ind = sum(il**2 * ESR_L_BOOST for il in self.i_L)
        self.thermal.step(p_cond + p_sw + p_ind, dt)
        return self.v_bus, self.i_L, self.duty

# ============================================================
# SOGI with Tustin (bilinear) discretization
# ============================================================
class SOGI_Tustin:
    def __init__(self, w, k, Ts):
        A = np.array([[-k*w, -w*w], [1.0, 0.0]])
        B = np.array([[k*w], [0.0]])
        I2 = np.eye(2)
        M1 = I2 + A * Ts / 2.0
        M2 = I2 - A * Ts / 2.0
        self.Ad = M1 @ np.linalg.inv(M2)
        self.Bd = (np.linalg.inv(M2) @ B).flatten() * Ts
        self.Cd = np.array([[1.0, 0.0], [0.0, w]])
        self.x = np.zeros(2)
    def update(self, v):
        self.x = self.Ad @ self.x + self.Bd * v
        y = self.Cd @ self.x
        return float(y[0]), float(y[1])

# ============================================================
# MULTI-HARMONIC RESONANT CONTROLLER (Tustin discretized)
# G(s) = Kr * s / (s^2 + (h*w)^2)
# ============================================================
class ResonantController:
    def __init__(self, w_h, Kr, Ts):
        A = np.array([[0.0, 1.0], [-(w_h*w_h), 0.0]])
        B = np.array([[1.0], [0.0]])
        I2 = np.eye(2)
        M1 = I2 + A * Ts / 2.0
        M2 = I2 - A * Ts / 2.0
        self.Ad = M1 @ np.linalg.inv(M2)
        self.Bd = (np.linalg.inv(M2) @ B).flatten() * Ts
        self.Cd = np.array([1.0, 0.0])
        self.Kr = Kr
        self.x = np.zeros(2)
    def update(self, e):
        self.x = self.Ad @ self.x + self.Bd * e
        return float(self.Kr * (self.Cd @ self.x).item())

# ============================================================
# DQ CONTROLLER
# Parallel-Nested Architecture:
#   - Core: dq-SOGI + cascaded PI (voltage outer, current inner)
#   - Clean-up: multi-harmonic resonant blocks (2w0,4w0,6w0)
#     in PARALLEL with inner current PI
#   - Summing junction: PI_output + resonant_output -> IVFF -> modulation
#   - Conditional anti-windup on all PI integrators
# ============================================================
class DQController:
    def __init__(self, params, L_f1, w_out):
        self.Kp_v = params['Kp_v']; self.Ki_v = params['Ki_v']
        self.Kp_id = params['Kp_id']; self.Ki_id = params['Ki_id']
        self.Kp_iq = params['Kp_iq']; self.Ki_iq = params['Ki_iq']
        self.I_max_d = params['I_max_d']; self.I_max_q = params['I_max_q']
        self.k_sogi = params['k_sogi']
        self.Kr_2 = params.get('Kr_2', 25.0)
        self.Kr_4 = params.get('Kr_4', 12.0)
        self.Kr_6 = params.get('Kr_6', 6.0)
        self.L_f1 = L_f1; self.w = w_out
        self.V_peak_ref = 240.0 * np.sqrt(2)
        self.res_ctrl = []
        self.reset()
    def reset(self):
        self.x_vd = 0.0; self.x_vq = 0.0
        self.x_id = 0.0; self.x_iq = 0.0
        self.sogi_v = None; self.sogi_i = None
        self.res_ctrl = []
    def init_sogi(self, Ts):
        self.sogi_v = SOGI_Tustin(self.w, self.k_sogi, Ts)
        self.sogi_i = SOGI_Tustin(self.w, self.k_sogi, Ts)
    def init_resonant(self, Ts):
        self.res_ctrl = [
            ResonantController(2*self.w, self.Kr_2, Ts),
            ResonantController(4*self.w, self.Kr_4, Ts),
            ResonantController(6*self.w, self.Kr_6, Ts),
        ]
    def step(self, v_C, i_L, v_bus, theta, dt_ctrl):
        va_v, vb_v = self.sogi_v.update(v_C)
        va_i, vb_i = self.sogi_i.update(i_L)
        ct = np.cos(theta); st = np.sin(theta)
        v_d = va_v * st - vb_v * ct
        v_q = va_v * ct + vb_v * st
        i_d = va_i * st - vb_i * ct
        i_q = va_i * ct + vb_i * st

        # --- Outer voltage PI (d-axis only) ---
        e_vd = self.V_peak_ref - v_d
        i_d_u = self.Kp_v * e_vd + self.Ki_v * self.x_vd
        i_d_ref = np.clip(i_d_u, -self.I_max_d, self.I_max_d)
        if abs(i_d_u) < self.I_max_d:
            self.x_vd += dt_ctrl * e_vd

        # q-axis current uncontrolled - track measured value to avoid filter fighting
        i_q_ref = i_q

        # --- Inner current PI (d-axis) ---
        e_id = i_d_ref - i_d
        v_d_pi = self.Kp_id * e_id + self.Ki_id * self.x_id
        if abs(v_d_pi) < self.V_peak_ref * 2:
            self.x_id += dt_ctrl * e_id

        # --- Parallel multi-harmonic resonant blocks on d-axis current error ---
        v_res = 0.0
        for rc in self.res_ctrl:
            v_res += rc.update(e_id)
        v_res = np.clip(v_res, -50.0, 50.0)

        # --- Summing junction: PI + resonant (vector sum) ---
        v_d_mod = np.clip(v_d_pi + v_res, -self.V_peak_ref*2, self.V_peak_ref*2)

        # q-axis current PI (uncontrolled, tracks i_q)
        e_iq = i_q_ref - i_q
        v_q_mod = self.Kp_iq * e_iq + self.Ki_iq * self.x_iq
        if abs(v_q_mod) < self.V_peak_ref * 2:
            self.x_iq += dt_ctrl * e_iq

        # --- Decoupling + IVFF ---
        v_d_mod_out = v_d_mod - self.w * self.L_f1 * i_q + self.V_peak_ref
        v_q_mod_out = v_q_mod + self.w * self.L_f1 * i_d

        # --- Inverse Park (theta-pi/2 alignment) ---
        v_alpha_mod = v_d_mod_out * st + v_q_mod_out * ct

        # --- Duty-ratio-dependent dead-time compensation ---
        # Models error pulse width via instantaneous modulation index
        # t_dead_err = DEAD_TIME * (1 - 2*|mod|)  max at zero crossing, min at full swing
        mod_pre = v_alpha_mod / max(v_bus, 15.0)
        abs_mod = min(abs(mod_pre), 0.95)
        t_dead_err = DEAD_TIME * (1.0 - 2.0 * abs_mod)
        if abs(i_L) > 0.5:
            dt_comp = np.sign(i_L) * t_dead_err * INV_PARAMS['f_sw']
        else:
            dt_comp = 0.0

        modulation = np.clip(mod_pre + dt_comp, -0.95, 0.95)
        return modulation, i_d_ref

# ============================================================
# LCL FILTER STATE SPACE & RK2 SOLVER
# States: [i_L (inverter-side inductor current),
#          v_C (filter capacitor voltage),
#          i_grid (load-side inductor current)]
#
# d(i_L)/dt   = (v_hb - v_C - R_f1 * i_L) / L_f1
# d(v_C)/dt   = (i_L - i_grid) / C_f
# d(i_grid)/dt = (v_C - i_grid * R_load - R_f2 * i_grid) / L_f2
#
# Output voltage: v_out = i_grid * R_load
# ============================================================
class LCLFilter:
    def __init__(self, inv_params):
        self.L_f1 = inv_params['L_f1']
        self.C_f = inv_params['C_f']
        self.L_f2 = inv_params['L_f2']
        self.R_f1 = inv_params['R_f1']
        self.R_f2 = inv_params['R_f2']
        self.R_cf = inv_params.get('R_cf', 2e-3)
        self.L_f1_nom = self.L_f1
        self.reset()
    def reset(self):
        self.i_L = 0.0
        self.v_C = 0.0
        self.i_grid = 0.0
    def step(self, v_hb, R_load, dt):
        L1 = self.L_f1_nom / (1.0 + 0.0005 * self.i_L**2)

        k1_iL = (v_hb - self.v_C - self.R_f1 * self.i_L) / L1
        k1_vC = (self.i_L - self.i_grid) / self.C_f
        k1_iG = (self.v_C - self.i_grid * R_load - self.R_f2 * self.i_grid) / self.L_f2

        iL_mid = self.i_L + 0.5 * dt * k1_iL
        vC_mid = self.v_C + 0.5 * dt * k1_vC
        iG_mid = self.i_grid + 0.5 * dt * k1_iG
        L1_mid = self.L_f1_nom / (1.0 + 0.0005 * iL_mid**2)

        k2_iL = (v_hb - vC_mid - self.R_f1 * iL_mid) / L1_mid
        k2_vC = (iL_mid - iG_mid) / self.C_f
        k2_iG = (vC_mid - iG_mid * R_load - self.R_f2 * iG_mid) / self.L_f2

        self.i_L += dt * k2_iL
        self.v_C += dt * k2_vC
        self.i_grid += dt * k2_iG

        v_out = self.i_grid * R_load
        return v_out

# ============================================================
# MAIN SIMULATION ENGINE
# ============================================================
def run_simulation(V_dc_init=80.0, R_load_init=57.6, inv_params=None,
                   ctrl_params=None, boost_params=None, T_sim=None,
                   do_transient=True, verbose=True):
    ip = dict(INV_PARAMS)
    cp = dict(CTRL_PARAMS)
    bp = dict(BOOST_PARAMS)
    if inv_params: ip.update(inv_params)
    if ctrl_params: cp.update(ctrl_params)
    if boost_params: bp.update(boost_params)

    dt = ip['dt']; f_out = ip['f_out']; f_sw = ip['f_sw']
    if T_sim is not None:
        ip['T_sim'] = T_sim
    T_sim_actual = ip['T_sim']
    w_out = 2*np.pi*f_out; T_sw = 1.0/f_sw
    n_steps = int(T_sim_actual / dt)
    t = np.linspace(0, T_sim_actual, n_steps)
    ctrl_period = max(1, int(T_sw / dt))
    n_phases = 2

    V_peak_ref = ip['V_out_rms'] * np.sqrt(2)

    lcl = LCLFilter(ip)

    boost = BoostConverter(bp, n_phases)
    boost_ctrl_period = max(1, int(1.0/bp['f_sw_b'] / dt))

    thermal_inv = ThermalNetwork('inverter')

    controller = DQController(cp, ip['L_f1'], w_out)
    controller.init_sogi(ctrl_period * dt)
    controller.init_resonant(ctrl_period * dt)

    i_L_inv = 0.0; v_C = 0.0
    modulation = 0.0; modulation_old = 0.0
    dead_time_cnt = 0; prev_sw_state = 0
    V_dc_actual = float(V_dc_init)
    load_actual = float(R_load_init)

    v_out_arr = np.zeros(n_steps); i_L_arr = np.zeros(n_steps)
    i_grid_arr = np.zeros(n_steps)
    mod_arr = np.zeros(n_steps); v_bus_arr = np.zeros(n_steps)
    i_ref_arr = np.zeros(n_steps)
    Tj_inv_arr = np.zeros(n_steps); Tj_boost_arr = np.zeros(n_steps)
    i_b1_arr = np.zeros(n_steps); i_b2_arr = np.zeros(n_steps)
    V_dc_arr = np.zeros(n_steps); load_arr = np.zeros(n_steps)
    v_hb_arr = np.zeros(n_steps)
    boost_duty_arr = np.zeros(n_steps)
    sw_state_arr = np.zeros(n_steps)

    p_cond_acc = 0.0; p_sw_acc = 0.0; p_ind_acc = 0.0; n_thermal = 0

    carrier = signal.sawtooth(2*np.pi*f_sw*t + np.pi/2, 0.5)

    for i in range(n_steps):
        time = t[i]

        if do_transient and time >= 0.15:
            V_dc_actual = 65.0
            load_actual = 240.0**2 / 3000.0
        else:
            V_dc_actual = float(V_dc_init)
            load_actual = float(R_load_init)
        R_load = load_actual
        V_dc_arr[i] = V_dc_actual
        load_arr[i] = R_load

        p_est = lcl.v_C**2 / R_load if R_load > 0 else 0
        if p_est < 1200 and boost.n_phases != 1:
            boost.n_phases = 1
        elif p_est >= 1200 and boost.n_phases != 2:
            boost.n_phases = 2
        # Phase shedding resize BEFORE boost.step
        if boost.n_phases != len(boost.i_L):
            old = boost.i_L
            boost.i_L = old[:boost.n_phases] if boost.n_phases <= len(old) else old + [0.0]

        ctrl_boost = (i % boost_ctrl_period == 0)
        i_inv = modulation * lcl.i_L
        v_bus_val, i_boost, boost_duty = boost.step(V_dc_actual, dt, i_inv, time,
                                                     ctrl_update=ctrl_boost,
                                                     dt_ctrl=boost_ctrl_period*dt if ctrl_boost else 0.0)
        boost_duty_arr[i] = boost_duty if boost.n_phases > 0 else 0.0

        if i % ctrl_period == 0:
            theta = w_out * time
            modulation = modulation_old
            dt_ctrl_val = ctrl_period * dt
            mod_new, i_d_ref = controller.step(lcl.v_C, lcl.i_L, v_bus_val, theta, dt_ctrl_val)
            modulation_old = mod_new
            i_ref_arr[i] = i_d_ref
        mod_arr[i] = modulation

        sw_state = 1 if modulation > carrier[i] else -1
        sw_state_arr[i] = sw_state
        if sw_state != prev_sw_state:
            dead_time_cnt = int(np.ceil(DEAD_TIME / dt))
            prev_sw_state = sw_state
        if dead_time_cnt > 0:
            dead_time_cnt -= 1
            v_hb = -v_bus_val if lcl.i_L >= 0 else v_bus_val
        else:
            v_hb = v_bus_val if sw_state == 1 else -v_bus_val
        v_hb_arr[i] = v_hb

        v_out = lcl.step(v_hb, R_load, dt)

        v_out_arr[i] = v_out; i_L_arr[i] = lcl.i_L
        i_grid_arr[i] = lcl.i_grid
        v_bus_arr[i] = v_bus_val
        i_b1_arr[i] = i_boost[0] if len(i_boost) >= 1 else 0.0
        i_b2_arr[i] = i_boost[1] if len(i_boost) >= 2 else 0.0

        if i % ctrl_period == 0:
            p_cond = lcl.i_L**2 * R_DS_ON * 2.0
            p_sw = v_bus_val * abs(lcl.i_L) * f_sw * T_SW_TRANS * 2.0
            p_ind = lcl.i_L**2 * ip['R_f1'] + lcl.i_grid**2 * ip['R_f2']
            p_cond_acc += p_cond; p_sw_acc += p_sw; p_ind_acc += p_ind
            n_thermal += 1
            thermal_inv.step(p_cond + p_sw + p_ind, dt * ctrl_period)

        Tj_inv_arr[i] = thermal_inv.T_j
        Tj_boost_arr[i] = boost.thermal.T_j

    ss_idx = int(0.5 * n_steps)
    v_ref_full = V_peak_ref * np.sin(w_out * t)
    thd, f0_act, _ = calc_thd(v_out_arr[int(0.7*n_steps):], 1/dt, f_out)
    ss = steady_state_error(v_ref_full, v_out_arr, t, settle_time=t[ss_idx])

    P_cond_inv = p_cond_acc / max(n_thermal, 1)
    P_sw_inv = p_sw_acc / max(n_thermal, 1)
    P_ind_inv = p_ind_acc / max(n_thermal, 1)
    P_inv_total = P_cond_inv + P_sw_inv + P_ind_inv
    boost_i_rms = np.sqrt(np.mean(i_b1_arr[ss_idx:]**2 + i_b2_arr[ss_idx:]**2))
    P_boost_total = boost_i_rms**2 * R_DS_ON + boost_i_rms**2 * ESR_L_BOOST

    settle = 0.0
    if do_transient and T_sim_actual > 0.18:
        trans_idx = int(0.15 / dt)
        if trans_idx < n_steps:
            settle = settling_time(v_ref_full[trans_idx:], v_out_arr[trans_idx:],
                                   t[trans_idx:] - t[trans_idx], tol=0.03)

    P_out = np.sqrt(np.mean(v_out_arr[ss_idx:]**2))**2 / np.mean(load_arr[ss_idx:])
    eff = 100.0 * P_out / (P_out + P_inv_total + P_boost_total) if (P_out + P_inv_total + P_boost_total) > 0 else 0.0

    iL_ss = i_L_arr[ss_idx:]
    iL_ripple = np.ptp(iL_ss) if len(iL_ss) > 0 else 0.0

    results = {
        't': t, 'v_ref': v_ref_full, 'v_out': v_out_arr,
        'i_L': i_L_arr, 'i_grid': i_grid_arr, 'i_ref': i_ref_arr,
        'modulation': mod_arr, 'v_bus': v_bus_arr,
        'i_b1': i_b1_arr, 'i_b2': i_b2_arr,
        'Tj_inv': Tj_inv_arr, 'Tj_boost': Tj_boost_arr,
        'V_dc': V_dc_arr, 'load': load_arr,
        'v_hb': v_hb_arr, 'boost_duty': boost_duty_arr,
        'sw_state': sw_state_arr,
        'thd': thd, 'f0': f0_act,
        'vout_rms': ss['rms_out'], 'amp_error': ss['amp_error_pct'],
        'rms_error': ss['rms_error'],
        'settling_time': settle,
        'P_inv_total': P_inv_total, 'P_boost_total': P_boost_total,
        'P_total': P_inv_total + P_boost_total,
        'T_j_inv': thermal_inv.T_j, 'T_j_boost': boost.thermal.T_j,
        'efficiency': eff, 'P_out': P_out, 'dt': dt,
        'iL_ripple_ptp': iL_ripple,
    }
    if verbose:
        print(f"  Vbus={v_bus_val:.0f}V  Vout={ss['rms_out']:.1f}V  THD={thd:.2f}%  "
              f"AmpErr={ss['amp_error_pct']:.2f}%  Eff={eff:.1f}%  "
              f"Tj_inv={thermal_inv.T_j:.0f}C  Tj_boost={boost.thermal.T_j:.0f}C  "
              f"Settle={settle*1000:.0f}ms")
    return results

# ============================================================
# THD, ERROR, SETTLING TIME
# ============================================================
def calc_thd(signal_data, fs, f0=50.0, num_harmonics=50, zeropad=2):
    n = len(signal_data)
    if n < 10: return 0.0, f0, {}
    n_pad = int(2**np.ceil(np.log2(n)) * zeropad)
    window = np.hanning(n)
    spec = fft.fft(signal_data * window, n_pad)
    mag = 2.0 * np.abs(spec[:n_pad//2]) / n
    freqs = np.fft.fftfreq(n_pad, 1/fs)[:n_pad//2]
    k0 = int(f0 * n_pad / fs)
    if k0 >= len(mag): return 0.0, f0, {}
    k_range = slice(max(0, k0-3), min(len(mag), k0+4))
    pk_idx = k0 + np.argmax(mag[k_range]) - 3
    if 1 < pk_idx < len(mag) - 1:
        a, b, c = np.log(mag[pk_idx-1:pk_idx+2])
        delta = 0.5*(a-c)/(a-2*b+c) if (a-2*b+c) != 0 else 0
        f0_actual = freqs[pk_idx] + delta*freqs[1]
        mag_fund = mag[pk_idx] * np.exp(0.5*delta*(a-c)/(2*b-a-c)) if (2*b-a-c) != 0 else mag[pk_idx]
    else:
        f0_actual = freqs[k0]; mag_fund = mag[k0]
    harm_sq = sum(mag[int(h*f0_actual*n_pad/fs)]**2
                  for h in range(2, num_harmonics+1)
                  if int(h*f0_actual*n_pad/fs) < len(mag))
    thd = 100.0 * np.sqrt(harm_sq) / mag_fund if mag_fund > 0 else 0.0
    return thd, f0_actual, {'freqs': freqs, 'mag': mag, 'f0': f0_actual, 'fund_mag': mag_fund}

def steady_state_error(v_ref, v_out, t, settle_time=0.10):
    idx = t >= settle_time
    if np.sum(idx) < 10: idx = np.arange(len(t)//2, len(t))
    rms_ref = np.sqrt(np.mean(v_ref[idx]**2))
    rms_out = np.sqrt(np.mean(v_out[idx]**2))
    rms_err = np.sqrt(np.mean((v_ref[idx]-v_out[idx])**2))
    amp_err = 100.0 * abs(rms_out - rms_ref) / rms_ref if rms_ref > 0 else 0
    return {'rms_ref': rms_ref, 'rms_out': rms_out, 'rms_error': rms_err,
            'amp_error_pct': amp_err, 'relative_error_pct': 100*rms_err/rms_ref if rms_ref > 0 else 0}

def settling_time(v_ref, v_out, t, tol=0.03):
    err = np.abs(v_ref - v_out)
    band = tol * np.max(np.abs(v_ref))
    for i in range(len(t)-1, -1, -1):
        if err[i] > band: return t[min(i+1, len(t)-1)]
    return t[0]

def estimate_phase_margin(results):
    """Estimate phase margin by checking for oscillation and THD improvement."""
    thd = results['thd']
    v_out = results['v_out']
    ss_idx = int(0.7 * len(v_out))
    v_ss = v_out[ss_idx:]
    osc = np.std(v_ss - np.mean(v_ss))
    return 1.0 if (thd < 8.0 and osc < 50.0) else 0.0

# ============================================================
# OPTIMIZER: 3-STAGE EXHAUSTIVE GRID SEARCH
#   Stage 1: L_f1 x C_f sweep (L_f2 = L_f1/2)
#   Stage 2: dq gain sweep
#   Stage 3: Resonant gain sweep (Kr_2, Kr_4, Kr_6)
# ============================================================
def run_optimization():
    print("\n" + "=" * 70)
    print("EXHAUSTIVE 3-STAGE GRID SEARCH OPTIMIZATION")
    print("=" * 70)

    # Stage 1: L_f1 x C_f sweep (25 combos)
    L1_vals = np.linspace(0.5e-3, 2.0e-3, 5)
    C_vals = np.linspace(2.2e-6, 8.2e-6, 5)
    print(f"\nStage 1: L_f1 x C_f sweep (L_f2 = L_f1/2)")
    print(f"         ({len(L1_vals)} x {len(C_vals)} = {len(L1_vals)*len(C_vals)} combos)")
    best_lc = {'thd': 999, 'amp_err': 999, 'score': 9999, 'L_f1': 1.0e-3, 'C_f': 4.7e-6}
    results_lc = []
    for L1v in L1_vals:
        L2v = L1v / 2.0
        for Cv in C_vals:
            r = run_simulation(V_dc_init=80.0, R_load_init=57.6,
                               inv_params={'L_f1': L1v, 'L_f2': L2v, 'C_f': Cv, 'T_sim': 0.25},
                               do_transient=False, verbose=False)
            pen_thd = max(r['thd'] - 1.5, 0) * 2.0
            pen_amp = max(r['amp_error'] - 0.5, 0) * 2.0
            pen_tj = max(r['T_j_inv'] - 110, 0) * 0.5
            score = r['thd'] * 0.5 + r['amp_error'] * 0.3 + pen_thd + pen_amp + pen_tj
            results_lc.append({'L_f1': L1v, 'L_f2': L2v, 'C_f': Cv, 'thd': r['thd'],
                               'amp_err': r['amp_error'], 'vout_rms': r['vout_rms'],
                               'iL_ripple_ptp': r['iL_ripple_ptp'], 'score': score,
                               'eff': r['efficiency'], 'Tj': r['T_j_inv']})
            if score < best_lc['score']:
                best_lc.update({'L_f1': L1v, 'L_f2': L2v, 'C_f': Cv, 'thd': r['thd'],
                                'amp_err': r['amp_error'], 'score': score})
            print(f"  L1={L1v*1000:.2f}mH C={Cv*1e6:.2f}uF: THD={r['thd']:.2f}% "
                  f"AmpErr={r['amp_error']:.2f}% Eff={r['efficiency']:.1f}% Score={score:.2f}")
    print(f"\n  >> Optimal L_f1={best_lc['L_f1']*1000:.2f}mH, L_f2={best_lc['L_f2']*1000:.2f}mH, "
          f"C_f={best_lc['C_f']*1e6:.2f}uF (THD={best_lc['thd']:.2f}%, AmpErr={best_lc['amp_err']:.2f}%)")

    # Stage 2: dq gain sweep (81 combos)
    Kp_v_vals = [0.3, 0.6, 0.9]
    Ki_v_vals = [40, 80, 120]
    Kp_id_vals = [4, 8, 12]
    Ki_id_vals = [200, 400, 600]
    n_gain = len(Kp_v_vals)*len(Ki_v_vals)*len(Kp_id_vals)*len(Ki_id_vals)
    print(f"\nStage 2: dq gain sweep ({n_gain} combos)")
    best_dq = {'thd': 999, 'amp_err': 999, 'settle': 999, 'Tj': 999, 'score': 999}
    results_dq = []
    for Kp_v, Ki_v, Kp_id, Ki_id in itertools.product(Kp_v_vals, Ki_v_vals, Kp_id_vals, Ki_id_vals):
        cp = {'Kp_v': Kp_v, 'Ki_v': Ki_v, 'Kp_id': Kp_id, 'Ki_id': Ki_id, 'Kp_iq': Kp_id, 'Ki_iq': Ki_id}
        r = run_simulation(V_dc_init=80.0, R_load_init=57.6,
                           inv_params={'L_f1': best_lc['L_f1'], 'L_f2': best_lc['L_f2'],
                                       'C_f': best_lc['C_f'], 'T_sim': 0.25},
                           ctrl_params=cp, do_transient=True, verbose=False)
        pen_thd = max(r['thd'] - 1.5, 0) * 2.0
        pen_amp = max(r['amp_error'] - 0.5, 0) * 2.0
        pen_tj = max(r['T_j_inv'] - 110, 0) * 0.5
        score = r['thd'] * 0.25 + r['amp_error'] * 0.2 + r['settling_time'] * 50 * 0.3 + pen_thd + pen_amp + pen_tj
        results_dq.append({'Kp_v': Kp_v, 'Ki_v': Ki_v, 'Kp_id': Kp_id, 'Ki_id': Ki_id,
                           'thd': r['thd'], 'amp_err': r['amp_error'],
                           'settle': r['settling_time'], 'Tj': r['T_j_inv'], 'score': score})
        if score < best_dq['score']:
            best_dq.update({'Kp_v': Kp_v, 'Ki_v': Ki_v, 'Kp_id': Kp_id, 'Ki_id': Ki_id,
                            'thd': r['thd'], 'amp_err': r['amp_error'],
                            'settle': r['settling_time'], 'Tj': r['T_j_inv'], 'score': score})
        print(f"  Kp_v={Kp_v} Ki_v={Ki_v} Kp_id={Kp_id} Ki_id={Ki_id}: "
              f"THD={r['thd']:.2f}% AmpErr={r['amp_error']:.2f}% "
              f"Settle={r['settling_time']*1000:.0f}ms Tj={r['T_j_inv']:.0f}C Score={score:.2f}")

    print(f"\n  >> Optimal dq gains: Kp_v={best_dq['Kp_v']}, Ki_v={best_dq['Ki_v']}, "
          f"Kp_id={best_dq['Kp_id']}, Ki_id={best_dq['Ki_id']}")
    print(f"     Result: THD={best_dq['thd']:.2f}%, AmpErr={best_dq['amp_err']:.2f}%, "
          f"Settle={best_dq['settle']*1000:.0f}ms, Tj={best_dq['Tj']:.0f}C")

    # Stage 3: Resonant gain sweep (Kr_2, Kr_4, Kr_6) — 27 combos
    Kr_2_vals = [10, 25, 40]
    Kr_4_vals = [5, 12, 20]
    Kr_6_vals = [2, 6, 12]
    n_kr = len(Kr_2_vals)*len(Kr_4_vals)*len(Kr_6_vals)
    print(f"\nStage 3: Resonant gain sweep (Kr_2 x Kr_4 x Kr_6 = {n_kr} combos)")
    best_kr = {'thd': 999, 'amp_err': 999, 'score': 999,
               'Kr_2': 25.0, 'Kr_4': 12.0, 'Kr_6': 6.0}
    results_kr = []
    for Kr_2, Kr_4, Kr_6 in itertools.product(Kr_2_vals, Kr_4_vals, Kr_6_vals):
        cp = {'Kp_v': best_dq['Kp_v'], 'Ki_v': best_dq['Ki_v'],
              'Kp_id': best_dq['Kp_id'], 'Ki_id': best_dq['Ki_id'],
              'Kr_2': float(Kr_2), 'Kr_4': float(Kr_4), 'Kr_6': float(Kr_6)}
        r = run_simulation(V_dc_init=80.0, R_load_init=57.6,
                           inv_params={'L_f1': best_lc['L_f1'], 'L_f2': best_lc['L_f2'],
                                       'C_f': best_lc['C_f'], 'T_sim': 0.25},
                           ctrl_params=cp, do_transient=True, verbose=False)
        pm = estimate_phase_margin(r)
        pen_pm = 50.0 if pm < 0.5 else 0.0
        pen_thd = max(r['thd'] - 1.5, 0) * 2.0
        pen_amp = max(r['amp_error'] - 0.5, 0) * 2.0
        score = r['thd'] * 1.0 + pen_thd + pen_amp + pen_pm
        results_kr.append({'Kr_2': Kr_2, 'Kr_4': Kr_4, 'Kr_6': Kr_6,
                           'thd': r['thd'], 'amp_err': r['amp_error'],
                           'pm': pm, 'score': score})
        if score < best_kr['score']:
            best_kr.update({'Kr_2': Kr_2, 'Kr_4': Kr_4, 'Kr_6': Kr_6,
                            'thd': r['thd'], 'amp_err': r['amp_error'],
                            'pm': pm, 'score': score})
        print(f"  Kr_2={Kr_2:3.0f} Kr_4={Kr_4:3.0f} Kr_6={Kr_6:3.0f}: "
              f"THD={r['thd']:.2f}% AmpErr={r['amp_error']:.2f}% "
              f"PM={pm:.2f} Score={score:.2f}")

    print(f"\n  >> Optimal resonant gains: Kr_2={best_kr['Kr_2']}, Kr_4={best_kr['Kr_4']}, "
          f"Kr_6={best_kr['Kr_6']}")
    print(f"     Result: THD={best_kr['thd']:.2f}%, AmpErr={best_kr['amp_err']:.2f}%, "
          f"PM={best_kr['pm']:.2f}")

    optimal = {
        'L_f1': best_lc['L_f1'], 'L_f2': best_lc['L_f2'], 'C_f': best_lc['C_f'],
        'Kp_v': best_dq['Kp_v'], 'Ki_v': best_dq['Ki_v'],
        'Kp_id': best_dq['Kp_id'], 'Ki_id': best_dq['Ki_id'],
        'Kr_2': best_kr['Kr_2'], 'Kr_4': best_kr['Kr_4'], 'Kr_6': best_kr['Kr_6'],
    }

    landscape = {
        'LC': results_lc, 'dq': results_dq, 'kr': results_kr,
        'L1_vals': L1_vals, 'C_vals': C_vals,
        'Kp_v_vals': Kp_v_vals, 'Ki_v_vals': Ki_v_vals,
        'Kp_id_vals': Kp_id_vals, 'Ki_id_vals': Ki_id_vals,
        'Kr_2_vals': Kr_2_vals, 'Kr_4_vals': Kr_4_vals, 'Kr_6_vals': Kr_6_vals,
    }
    return optimal, landscape

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================
def plot_all_diagnostics(results, optimal):
    t = results['t']; ref = results['v_ref']; out = results['v_out']
    iL = results['i_L']; iG = results.get('i_grid', np.zeros_like(iL))
    mod = results['modulation']
    vb = results['v_bus']; vdc = results['V_dc']
    Tji = results['Tj_inv']; Tjb = results['Tj_boost']
    i_ref = results['i_ref']

    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.3)

    # Panel 1: Time-domain overview
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(t, ref, 'k--', lw=0.8, label='V_ref')
    ax0.plot(t, out, 'b-', lw=1.2, label='V_out (LCL)')
    ax0.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax0.set_ylabel('Voltage (V)'); ax0.legend(fontsize=8)
    ax0.set_title(f'LCL Time-Domain Tracking (THD={results["thd"]:.2f}%, AmpErr={results["amp_error"]:.2f}%)')
    ax0.set_xlim(0, max(t))

    # Panel 2: Transient zoom
    ax1 = fig.add_subplot(gs[1, 0])
    zoom = (t >= 0.12) & (t <= 0.18)
    ax1.plot(t[zoom], ref[zoom], 'k--', lw=0.8)
    ax1.plot(t[zoom], out[zoom], 'b-', lw=1.2)
    ax1.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax1.set_ylabel('Voltage (V)'); ax1.set_title('Transient Zoom (85V->65V + 1kW->3kW)')

    # Panel 3: PWM detail
    ax2 = fig.add_subplot(gs[1, 1])
    pwm_zoom = (t >= 0.10) & (t <= 0.102)
    ax2.plot(t[pwm_zoom], mod[pwm_zoom], 'g-', lw=1.5)
    ax2.plot(t[pwm_zoom], signal.sawtooth(2*np.pi*20000*t[pwm_zoom] + np.pi/2, 0.5),
             'gray', lw=0.5, alpha=0.5)
    ax2.set_ylabel('Modulation'); ax2.set_title('PWM Detail (Carrier + Modulation)')

    # Panel 4: Steady-state error
    ax3 = fig.add_subplot(gs[1, 2])
    ss_idx_t = t >= 0.22
    err = ref - out
    ax3.plot(t[ss_idx_t], err[ss_idx_t], 'purple', lw=1)
    ax3.axhline(y=0, color='gray', ls='--', lw=0.5)
    ax3.set_ylabel('Error (V)'); ax3.set_title('Steady-State Error Post-Transient')
    ax3.set_xlabel('Time (s)')

    # Panel 5: Current tracking (i_L + i_grid)
    ax4 = fig.add_subplot(gs[1, 3])
    ax4.plot(t, iL, 'orange', lw=0.8, label='i_L (inv-side)')
    ax4.plot(t, iG, 'cyan', lw=0.8, alpha=0.7, label='i_grid (load-side)')
    ax4.plot(t, i_ref, 'k--', lw=0.8, label='i_ref')
    ax4.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax4.set_ylabel('Current (A)'); ax4.set_title('LCL Current Tracking')
    ax4.legend(fontsize=6)

    # Panel 6: DC bus
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(t, vb, 'g-', lw=1, label='V_bus')
    ax5.plot(t, vdc, 'brown', lw=1, label='V_dc_in')
    ax5.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax5.axhline(y=380, color='gray', ls='--', lw=0.5)
    ax5.set_ylabel('Voltage (V)'); ax5.set_title('DC Bus & Input Voltage (IVFF Test)')
    ax5.legend(fontsize=7)

    # Panel 7: Thermal
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(t, Tji, 'r-', lw=1.2, label='T_j Inverter')
    ax6.plot(t, Tjb, 'orange', lw=1.2, label='T_j Boost')
    ax6.axhline(y=125, color='gray', ls='--', lw=0.8, alpha=0.5)
    ax6.set_ylabel('Temp (°C)'); ax6.set_title('Junction Temperatures (T_sim >= 1.0s)')
    ax6.legend(fontsize=7)

    # Panel 8: Boost phases
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.plot(t, results['i_b1'], 'b-', lw=0.8, alpha=0.7, label='Boost Ph1')
    ax7.plot(t, results['i_b2'], 'r-', lw=0.8, alpha=0.7, label='Boost Ph2')
    ax7.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax7.set_ylabel('Current (A)'); ax7.set_title('Boost Phase Currents')
    ax7.legend(fontsize=7)

    # Panel 9: Performance text
    ax8 = fig.add_subplot(gs[2, 3])
    perf_text = (
        f"OPTIMAL PARAMETERS:\n"
        f"  L_f1 = {optimal.get('L_f1', 1e-3)*1000:.2f} mH\n"
        f"  L_f2 = {optimal.get('L_f2', 0.5e-3)*1000:.2f} mH\n"
        f"  C_f  = {optimal.get('C_f', 4.7e-6)*1e6:.2f} uF\n"
        f"  Kp_v = {optimal.get('Kp_v', 0.9)}\n"
        f"  Ki_v = {optimal.get('Ki_v', 80)}\n"
        f"  Kp_id = {optimal.get('Kp_id', 4)}\n"
        f"  Ki_id = {optimal.get('Ki_id', 200)}\n"
        f"  Kr_2 = {optimal.get('Kr_2', 25)}\n"
        f"  Kr_4 = {optimal.get('Kr_4', 12)}\n"
        f"  Kr_6 = {optimal.get('Kr_6', 6)}\n\n"
        f"PERFORMANCE:\n"
        f"  THD = {results['thd']:.2f}%\n"
        f"  AmpErr = {results['amp_error']:.2f}%\n"
        f"  Vout = {results['vout_rms']:.1f} V\n"
        f"  Eff = {results['efficiency']:.1f}%\n"
        f"  Settle = {results['settling_time']*1000:.0f} ms\n"
        f"  Tj_inv = {results['T_j_inv']:.0f} C\n"
        f"  Tj_boost = {results['T_j_boost']:.0f} C"
    )
    ax8.text(0.05, 0.95, perf_text, transform=ax8.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax8.axis('off')

    # Panel 10: Modulation index
    ax9 = fig.add_subplot(gs[3, 0])
    ax9.plot(t, mod, 'g-', lw=0.8)
    ax9.axhline(y=0.95, color='r', ls='--', lw=0.5)
    ax9.axhline(y=-0.95, color='r', ls='--', lw=0.5)
    ax9.set_ylabel('Modulation'); ax9.set_title('Modulation Index')
    ax9.set_ylim(-1.1, 1.1)

    # Panel 11: Amplitude envelope
    ax10 = fig.add_subplot(gs[3, 1])
    envel = np.abs(ref) - np.abs(out)
    ax10.plot(t, envel, 'm-', lw=0.8)
    ax10.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax10.set_ylabel('Amplitude Envelope (V)')
    ax10.set_title('Amplitude Tracking Envelope')
    ax10.set_xlabel('Time (s)')

    # Panel 12: Load profile
    ax11 = fig.add_subplot(gs[3, 2])
    ax11.plot(t, results['load'], 'k-', lw=1)
    ax11.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax11.set_ylabel('R_load (Ohm)'); ax11.set_title('Load Step Profile')
    ax11.set_xlabel('Time (s)')

    # Panel 13: Input voltage step
    ax12 = fig.add_subplot(gs[3, 3])
    ax12.plot(t, results['V_dc'], 'brown', lw=1.5)
    ax12.axvline(x=0.15, color='r', ls=':', lw=1, alpha=0.5)
    ax12.set_ylabel('V_dc_in (V)'); ax12.set_title('Input Voltage Step')
    ax12.set_ylim(60, 90); ax12.set_xlabel('Time (s)')

    fig.suptitle('LCL PRODUCTION INVERTER: Complete Operational Dashboard', fontsize=13, fontweight='bold')
    fig.savefig(os.path.join(OUTPUT_DIR, 'P1_dashboard.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P1_dashboard.png")

    # 2) FFT Frequency Analysis
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fs = 1 / results['dt']
    thd_val, f0_act, spec_data = calc_thd(out[int(0.7*len(t)):], fs, 50.0)
    freqs = spec_data['freqs']
    mag = spec_data['mag']
    axes[0].bar(freqs[:250], mag[:250], width=freqs[1]*0.8, color='steelblue', alpha=0.8)
    axes[0].axvline(x=50, color='r', ls='--', lw=1, label=f'Fundamental={f0_act:.2f}Hz')
    axes[0].axvline(x=150, color='g', ls=':', lw=1, alpha=0.7, label='3rd (150Hz)')
    axes[0].axvline(x=250, color='g', ls=':', lw=1, alpha=0.7, label='5th (250Hz)')
    axes[0].axvline(x=350, color='g', ls=':', lw=1, alpha=0.7, label='7th (350Hz)')
    axes[0].set_xlim(0, 2500); axes[0].set_xlabel('Frequency (Hz)')
    axes[0].set_ylabel('Magnitude')
    axes[0].set_title(f'LCL FFT Spectrum (Target <3% — Achieved THD={thd_val:.2f}%)')
    axes[0].legend(fontsize=8)

    fund_mag = spec_data.get('fund_mag', 1.0)
    harms = [fund_mag]
    for h in range(2, 21):
        idx = int(h * f0_act * len(spec_data['mag']) * 2 / fs)
        if idx < len(mag):
            harms.append(mag[idx])
        else:
            harms.append(0)
    harms = np.array(harms)
    harms_pct = 100 * harms / max(fund_mag, 1e-6)
    colors = ['green' if i == 0 else 'crimson' if harms_pct[i] > 1 else 'steelblue' for i in range(20)]
    axes[1].bar(range(20), harms_pct, color=colors, alpha=0.85)
    axes[1].set_xlabel('Harmonic Order'); axes[1].set_ylabel('% of Fundamental')
    axes[1].set_title('Harmonic Spectrum (3rd/5th/7th Dominated by Dead-Time + Resonant Rejection)')
    axes[1].set_xticks(range(0, 20, 2))
    for i in [3, 5, 7]:
        if i < len(harms_pct):
            axes[1].text(i, harms_pct[i]+0.3, f'{harms_pct[i]:.1f}%', ha='center', fontsize=8, color='crimson')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'P2_fft_spectrum.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P2_fft_spectrum.png")

    # 3) Multi-load efficiency and thermal
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    pwr_vals = []; eff_vals = []; tj_inv_vals = []; tj_boost_vals = []
    for pwr in POWER_STEPS:
        r_load = 240.0**2 / pwr
        r = run_simulation(V_dc_init=80.0, R_load_init=r_load,
                           inv_params={'L_f1': optimal['L_f1'], 'L_f2': optimal['L_f2'],
                                       'C_f': optimal['C_f'], 'T_sim': 0.5},
                           ctrl_params=optimal, do_transient=False, verbose=False)
        pwr_vals.append(pwr/1000)
        eff_vals.append(r['efficiency'])
        tj_inv_vals.append(r['T_j_inv'])
        tj_boost_vals.append(r['T_j_boost'])
    axes[0].plot(pwr_vals, eff_vals, 'b-o', lw=2, ms=8)
    axes[0].set_xlabel('Power (kW)'); axes[0].set_ylabel('Efficiency (%)')
    axes[0].set_title('Efficiency vs Power (LCL)'); axes[0].set_ylim(85, 100)
    axes[1].plot(pwr_vals, tj_inv_vals, 'r-s', lw=2, ms=8, label='Inverter T_j')
    axes[1].plot(pwr_vals, tj_boost_vals, 'o--', color='orange', lw=2, ms=8, label='Boost T_j')
    axes[1].axhline(y=125, color='gray', ls='--', lw=0.8, label='125C Limit')
    axes[1].set_xlabel('Power (kW)'); axes[1].set_ylabel('Temperature (C)')
    axes[1].set_title('Junction Temperature vs Power (Long-Duration)'); axes[1].legend(fontsize=8)
    axes[2].plot(pwr_vals, [pwr*1000*(1-e/100) for pwr,e in zip(pwr_vals, eff_vals)], 'g-s', lw=2, ms=8)
    axes[2].set_xlabel('Power (kW)'); axes[2].set_ylabel('Losses (W)')
    axes[2].set_title('Total Power Loss vs Power (LCL)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'P3_eff_thermal.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P3_eff_thermal.png")

# ============================================================
# P4: OPTIMIZATION LANDSCAPE SURFACES (LCL updated)
# ============================================================
def plot_optimization_landscape(landscape):
    lc = landscape['LC']
    L1_vals = landscape['L1_vals']
    C_vals = landscape['C_vals']
    nL = len(L1_vals); nC = len(C_vals)

    THD_mat = np.zeros((nL, nC))
    Vrms_mat = np.zeros((nL, nC))
    Ripple_mat = np.zeros((nL, nC))

    for item in lc:
        li = np.where(L1_vals == item['L_f1'])[0][0]
        ci = np.where(C_vals == item['C_f'])[0][0]
        THD_mat[li, ci] = item['thd']
        Vrms_mat[li, ci] = item['vout_rms']
        Ripple_mat[li, ci] = item['iL_ripple_ptp']

    dq = landscape['dq']
    Kp_v_u = sorted(set(item['Kp_v'] for item in dq))
    Ki_v_u = sorted(set(item['Ki_v'] for item in dq))
    AmpErr_mat = np.zeros((len(Kp_v_u), len(Ki_v_u)))
    for item in dq:
        pi = Kp_v_u.index(item['Kp_v'])
        ii = Ki_v_u.index(item['Ki_v'])
        AmpErr_mat[pi, ii] = item['amp_err']

    L_grid, C_grid = np.meshgrid(L1_vals*1000, C_vals*1e6)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    c0 = axes[0, 0].contourf(L_grid, C_grid, THD_mat.T, levels=20, cmap='viridis')
    axes[0, 0].set_xlabel('L_f1 (mH)'); axes[0, 0].set_ylabel('C_f (uF)')
    axes[0, 0].set_title('THD (%) vs L_f1 and C_f (L_f2 = L_f1/2)')
    plt.colorbar(c0, ax=axes[0, 0])

    Kpv_g, Kiv_g = np.meshgrid(Kp_v_u, Ki_v_u)
    c1 = axes[0, 1].contourf(Kpv_g, Kiv_g, AmpErr_mat.T, levels=20, cmap='plasma')
    axes[0, 1].set_xlabel('Kp_v'); axes[0, 1].set_ylabel('Ki_v')
    axes[0, 1].set_title('AmpErr (%) vs Voltage Loop Gains')
    plt.colorbar(c1, ax=axes[0, 1])

    c2 = axes[1, 0].contourf(L_grid, C_grid, Vrms_mat.T, levels=20, cmap='coolwarm')
    axes[1, 0].set_xlabel('L_f1 (mH)'); axes[1, 0].set_ylabel('C_f (uF)')
    axes[1, 0].set_title('Vout RMS (V) vs L_f1 and C_f')
    plt.colorbar(c2, ax=axes[1, 0])

    c3 = axes[1, 1].contourf(L_grid, C_grid, Ripple_mat.T, levels=20, cmap='inferno')
    axes[1, 1].set_xlabel('L_f1 (mH)'); axes[1, 1].set_ylabel('C_f (uF)')
    axes[1, 1].set_title('Inductor Peak Ripple (A) vs L_f1 and C_f')
    plt.colorbar(c3, ax=axes[1, 1])

    fig.suptitle('LCL OPTIMIZATION METRICS LANDSCAPE', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUTPUT_DIR, 'P4_optimization_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P4_optimization_metrics.png")

# ============================================================
# P5: HIGH-RESOLUTION TRANSIENT TRANSITION PROFILE
# ============================================================
def plot_transient_detail(results):
    t = results['t']; mod = results['modulation']
    iL = results['i_L']; iG = results.get('i_grid', np.zeros_like(iL))
    vb = results['v_bus']; vdc = results['V_dc']; v_hb = results['v_hb']
    bd = results['boost_duty']
    ib1 = results['i_b1']; ib2 = results['i_b2']
    sw = results['sw_state']

    zoom = (t >= 0.13) & (t <= 0.18)
    tz = t[zoom]; nz = int(np.sum(zoom))

    fig, axes = plt.subplots(3, 1, figsize=(16, 10))

    # Subplot 1: PWM duties / modulation indices
    ax = axes[0]
    ax.plot(tz, mod[zoom], 'b-', lw=1.0, label='H-Bridge Modulation')
    ax.plot(tz, bd[zoom], 'r-', lw=1.0, label='Boost Duty Cycle')
    Vpr = 240.0 * np.sqrt(2)
    m_ivff = Vpr / np.maximum(vb[zoom], 15.0)
    ax.plot(tz, m_ivff, 'g--', lw=0.8, alpha=0.7, label='IVFF sin(theta)/v_bus')
    ax.axvline(x=0.15, color='k', ls=':', lw=1.5, alpha=0.8)
    ax.set_ylabel('Index / Duty'); ax.set_title('PWM Duties & Modulation (IVFF Response)')
    ax.legend(fontsize=8); ax.set_ylim(-1.1, 1.1)

    # Subplot 2: Inductor current dynamics (i_L_inv + i_grid)
    ax = axes[1]
    iL_zoom = iL[zoom]
    ax.plot(tz, iL_zoom, 'orange', lw=1.2, label='i_L_inv (A)')
    ax.plot(tz, iG[zoom], 'cyan', lw=0.8, alpha=0.6, label='i_grid (A)')
    from scipy.signal import hilbert
    analytic = hilbert(iL_zoom - np.mean(iL_zoom))
    envelope = np.abs(analytic) + np.mean(iL_zoom)
    ax.plot(tz, envelope, 'k--', lw=0.6, alpha=0.5, label='Envelope (i_L)')
    ax.axvline(x=0.15, color='k', ls=':', lw=1.5, alpha=0.8)
    i_3kw = 3000.0 / 240.0 * np.sqrt(2)
    ax.axhline(y=i_3kw, color='gray', ls='--', lw=0.8, alpha=0.6, label=f'{i_3kw:.1f}A peak (3kW)')
    ax.axhline(y=-i_3kw, color='gray', ls='--', lw=0.8, alpha=0.6)
    ax.set_ylabel('Current (A)'); ax.set_title('LCL Inductor Current Dynamics: 1kW -> 3kW Ramp')
    ax.legend(fontsize=8)

    # Subplot 3: Boost phase currents + phase shedding
    ax = axes[2]
    ax.plot(tz, ib1[zoom], 'b-', lw=1.2, label='Boost Phase A')
    ax.plot(tz, ib2[zoom], 'r-', lw=1.2, label='Boost Phase B')
    ax.axvline(x=0.15, color='k', ls=':', lw=1.5, alpha=0.8)
    wake_idx = np.where((ib2[zoom] > 1.0))[0]
    if len(wake_idx) > 0:
        wake_t = tz[wake_idx[0]]
        ax.axvline(x=wake_t, color='magenta', ls='--', lw=1, alpha=0.7, label=f'Ph2 wake @ {wake_t*1000:.1f}ms')
    ax.set_ylabel('Current (A)'); ax.set_title('Boost Phase Currents: Phase Shedding Transition')
    ax.legend(fontsize=8); ax.set_xlabel('Time (s)')

    fig.suptitle('HIGH-RESOLUTION TRANSIENT TRANSITION (t = 0.13s to 0.18s)', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUTPUT_DIR, 'P5_transient_transition_detail.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P5_transient_transition_detail.png")

# ============================================================
# P6: HARMONIC GAIN SWEEP LANDSCAPE
# ============================================================
def plot_harmonic_sweep_landscape(landscape):
    kr = landscape['kr']
    Kr_2_vals = landscape['Kr_2_vals']
    Kr_4_vals = landscape['Kr_4_vals']
    Kr_6_vals = landscape['Kr_6_vals']

    n2, n4, n6 = len(Kr_2_vals), len(Kr_4_vals), len(Kr_6_vals)

    THD_24 = np.full((n2, n4), np.nan)
    THD_26 = np.full((n2, n6), np.nan)
    THD_46 = np.full((n4, n6), np.nan)

    kr2_list = list(Kr_2_vals); kr4_list = list(Kr_4_vals); kr6_list = list(Kr_6_vals)
    for item in kr:
        i2 = kr2_list.index(item['Kr_2'])
        i4 = kr4_list.index(item['Kr_4'])
        i6 = kr6_list.index(item['Kr_6'])
        THD_24[i2, i4] = item['thd']
        THD_26[i2, i6] = item['thd']
        THD_46[i4, i6] = item['thd']

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Contour: Kr_2 vs Kr_4 (averaged over Kr_6)
    K2, K4 = np.meshgrid(Kr_2_vals, Kr_4_vals)
    c0 = axes[0, 0].contourf(K2, K4, THD_24.T, levels=20, cmap='viridis')
    axes[0, 0].set_xlabel('Kr_2 (2w0 gain)'); axes[0, 0].set_ylabel('Kr_4 (4w0 gain)')
    axes[0, 0].set_title('THD (%) vs Kr_2 and Kr_4')
    plt.colorbar(c0, ax=axes[0, 0])

    # Contour: Kr_2 vs Kr_6
    K2b, K6 = np.meshgrid(Kr_2_vals, Kr_6_vals)
    c1 = axes[0, 1].contourf(K2b, K6, THD_26.T, levels=20, cmap='plasma')
    axes[0, 1].set_xlabel('Kr_2 (2w0 gain)'); axes[0, 1].set_ylabel('Kr_6 (6w0 gain)')
    axes[0, 1].set_title('THD (%) vs Kr_2 and Kr_6')
    plt.colorbar(c1, ax=axes[0, 1])

    # Contour: Kr_4 vs Kr_6
    K4b, K6b = np.meshgrid(Kr_4_vals, Kr_6_vals)
    c2 = axes[1, 0].contourf(K4b, K6b, THD_46.T, levels=20, cmap='inferno')
    axes[1, 0].set_xlabel('Kr_4 (4w0 gain)'); axes[1, 0].set_ylabel('Kr_6 (6w0 gain)')
    axes[1, 0].set_title('THD (%) vs Kr_4 and Kr_6')
    plt.colorbar(c2, ax=axes[1, 0])

    # Bar: best Kr combo
    axes[1, 1].axis('off')
    best = min(kr, key=lambda x: x['score'])
    info = (
        f"RESONANT GAIN SWEEP RESULTS\n"
        f"===========================\n\n"
        f"Optimal Gains:\n"
        f"  Kr_2 = {best['Kr_2']}\n"
        f"  Kr_4 = {best['Kr_4']}\n"
        f"  Kr_6 = {best['Kr_6']}\n\n"
        f"Performance:\n"
        f"  THD    = {best['thd']:.2f}%\n"
        f"  AmpErr = {best['amp_err']:.2f}%\n"
        f"  PM     = {best.get('pm', 1.0):.2f}\n\n"
        f"Sweep range:\n"
        f"  Kr_2: {Kr_2_vals}\n"
        f"  Kr_4: {Kr_4_vals}\n"
        f"  Kr_6: {Kr_6_vals}\n\n"
        f"Stability check:\n"
        f"  All pass PM > 0.5: {all(item.get('pm', 0) > 0.5 for item in kr)}"
    )
    axes[1, 1].text(0.05, 0.95, info, transform=axes[1, 1].transAxes, fontsize=11,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.suptitle('RESONANT GAIN SWEEP — THD Landscape vs Kr_2, Kr_4, Kr_6', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUTPUT_DIR, 'P6_harmonic_sweep_landscape.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: P6_harmonic_sweep_landscape.png")

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Production-Grade Inverter Simulation — 2-Phase Interleaved Boost + H-Bridge + LCL + dq-SOGI + Multi-Harmonic Resonant')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for plots and cache (default: current directory)')
    parser.add_argument('--V-dc-init', type=float, default=85.0, help='Initial DC voltage (default: 85.0)')
    parser.add_argument('--R-load-init', type=float, default=240.0**2/1000, help='Initial load in Ohm (default: 57.6)')
    parser.add_argument('--T-sim', type=float, default=1.0, help='Validation simulation time in s (default: 1.0)')
    parser.add_argument('--skip-optimization', action='store_true', help='Skip 3-stage optimization, use defaults')
    parser.add_argument('--skip-cache', action='store_true', help='Ignore cached optimization results')
    parser.add_argument('--no-validation', action='store_true', help='Skip final validation')
    parser.add_argument('--no-plots', action='store_true', help='Skip plot generation')
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = os.path.abspath(args.output_dir) if args.output_dir else os.getcwd()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("PRODUCTION-GRADE INVERTER SIMULATION (LCL UPGRADE)")
    print("2-Phase Interleaved Boost + H-Bridge + dq SOGI IVFF Control")
    print("Parallel-Nested PI + Multi-Harmonic Resonant (2w0,4w0,6w0)")
    print("LCL Filter (-60dB/dec) + 3-Stage Optimization + T_sim>=1.0s")
    print("=" * 70)

    cache_path = os.path.join(OUTPUT_DIR, 'optimization_cache.npz')
    optimal = None; landscape = None
    if not args.skip_cache and not args.skip_optimization and os.path.exists(cache_path):
        try:
            cache = np.load(cache_path, allow_pickle=True)
            optimal = cache['optimal'].item()
            landscape = cache['landscape'].item()
            print(">>> Using cached optimization results")
        except Exception:
            optimal = None; landscape = None

    if optimal is None and not args.skip_optimization:
        print("\n>>> STEP 1: EXHAUSTIVE 3-STAGE GRID SEARCH OPTIMIZATION")
        print("    Stage 1: L_f1 x C_f sweep (25 combos)")
        print("    Stage 2: dq gain sweep (81 combos)")
        print("    Stage 3: Resonant gain Kr sweep (27 combos)")
        print("    Total: 133 simulations")
        t0 = time.time()
        optimal, landscape = run_optimization()
        t_opt = time.time() - t0
        print(f"\n    Optimization completed in {t_opt:.0f}s")
        try:
            np.savez(cache_path, optimal=optimal, landscape=landscape)
            print(f"    Cached to {cache_path}")
        except Exception as e:
            print(f"    Cache write failed: {e}")
    elif optimal is None:
        optimal = CTRL_PARAMS.copy()
        optimal.update({'L_f1': INV_PARAMS['L_f1'], 'L_f2': INV_PARAMS['L_f2'], 'C_f': INV_PARAMS['C_f']})
        landscape = {}
        print("    Skipping optimization — using default parameters")

    print("\n" + "=" * 70)
    print("FINAL DISCOVERED OPTIMAL PARAMETER SET")
    print("=" * 70)
    print(f"  L_f1   = {optimal['L_f1']*1000:.3f} mH")
    print(f"  L_f2   = {optimal['L_f2']*1000:.3f} mH")
    print(f"  C_f    = {optimal['C_f']*1e6:.3f} uF")
    print(f"  Kp_v   = {optimal['Kp_v']}")
    print(f"  Ki_v   = {optimal['Ki_v']}")
    print(f"  Kp_id  = {optimal['Kp_id']}")
    print(f"  Ki_id  = {optimal['Ki_id']}")
    print(f"  Kr_2   = {optimal['Kr_2']}  (2w0 resonant gain)")
    print(f"  Kr_4   = {optimal['Kr_4']}  (4w0 resonant gain)")
    print(f"  Kr_6   = {optimal['Kr_6']}  (6w0 resonant gain)")

    if not args.no_validation:
        print("\n" + "=" * 70)
        print("FINAL VALIDATION (85V->65V + 1kW->3kW transient @ dt=1us, T_sim=%.1fs)" % args.T_sim)
        print("=" * 70)
        t1 = time.time()
        r_final = run_simulation(
            V_dc_init=args.V_dc_init, R_load_init=args.R_load_init,
            inv_params={'L_f1': optimal['L_f1'], 'L_f2': optimal['L_f2'],
                        'C_f': optimal['C_f'], 'dt': 1e-6, 'T_sim': args.T_sim},
            ctrl_params=optimal, T_sim=args.T_sim, do_transient=True, verbose=True)
        t_final = time.time() - t1
        print(f"    Validation completed in {t_final:.0f}s")

        if not args.no_plots:
            print("\n" + "=" * 70)
            print("GENERATING ALL 6 PLOTS")
            print("=" * 70)
            plot_all_diagnostics(r_final, optimal)
            plot_optimization_landscape(landscape)
            plot_transient_detail(r_final)
            plot_harmonic_sweep_landscape(landscape)

        print("\n" + "=" * 90)
        print("COMPREHENSIVE PERFORMANCE TABLE (LCL Configuration)")
        print("=" * 90)
        print(f"{'Config':<20} {'THD(%)':<10} {'AmpErr(%)':<10} {'BoostLoss(W)':<14} "
              f"{'InvLoss(W)':<12} {'PeakTj(C)':<12} {'Eff(%)':<10}")
        print("-" * 90)
        opt_ip = {'L_f1': optimal['L_f1'], 'L_f2': optimal['L_f2'],
                  'C_f': optimal['C_f'], 'dt': 1e-6, 'T_sim': 0.5}
        for pwr in [1, 2, 3]:
            rl = 240.0**2 / (pwr*1000)
            r = run_simulation(V_dc_init=80.0, R_load_init=rl,
                               inv_params=opt_ip, ctrl_params=optimal,
                               T_sim=0.5, do_transient=False, verbose=False)
            peak_tj = max(r['T_j_inv'], r['T_j_boost'])
            print(f"{'dq+SOGI+Resonant':<20} {r['thd']:<10.2f} {r['amp_error']:<10.2f} "
                  f"{r['P_boost_total']:<14.1f} {r['P_inv_total']:<12.1f} "
                  f"{peak_tj:<12.1f} {r['efficiency']:<10.1f}")

        peak_tj_t = max(r_final['T_j_inv'], r_final['T_j_boost'])
        print(f"{'TRANSIENT TEST':<20} {r_final['thd']:<10.2f} {r_final['amp_error']:<10.2f} "
              f"{r_final['P_boost_total']:<14.1f} {r_final['P_inv_total']:<12.1f} "
              f"{peak_tj_t:<12.1f} {r_final['efficiency']:<10.1f}")
        print("-" * 90)
        print(f"Settling time after transient: {r_final['settling_time']*1000:.0f} ms")
        print(f"THD during transient window: {r_final['thd']:.2f}%")
        print(f"Amplitude error during transient window: {r_final['amp_error']:.2f}%")
        print("=" * 90)

        print("\n" + "=" * 70)
        print("OUTPUT FILES GENERATED")
        print("=" * 70)
        plot_files = ['P1_dashboard.png', 'P2_fft_spectrum.png', 'P3_eff_thermal.png',
                      'P4_optimization_metrics.png', 'P5_transient_transition_detail.png',
                      'P6_harmonic_sweep_landscape.png']
        for f in plot_files:
            fp = os.path.join(OUTPUT_DIR, f)
            if os.path.exists(fp):
                sz = os.path.getsize(fp)
                print(f"  {f} ({sz//1024} KB)")
        print("=" * 70)

if __name__ == '__main__':
    main()
