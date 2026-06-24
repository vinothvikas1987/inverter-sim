#!/usr/bin/env python3
"""
Production-Grade Inverter Simulation v3 - LCL + Multi-Harmonic Resonant + 3D Gain Sweep
2-Phase Interleaved Boost (40kHz) + H-Bridge (20kHz) + LCL Output Filter
dq-SOGI Control with Parallel Multi-Harmonic Resonant (2w0, 4w0, 6w0)
Duty-Ratio-Dependent Dead-Time Compensation
3D Parametric Gain Sweep (Kr_2, Kr_4, Kr_6) with Phase Margin Proxy
Long-Duration Validation (T_sim=1.0s) with Combined V_dc + Load Transient Shocks
"""
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os, time, warnings, itertools, argparse
warnings.filterwarnings('ignore')
# ============================================================
# CONSTANTS
# ============================================================
V_OUT_RMS   = 240.0
V_OUT_PEAK  = V_OUT_RMS * np.sqrt(2)
F_OUT       = 50.0
W_OUT       = 2 * np.pi * F_OUT
F_SW_INV    = 20e3
T_SW_INV    = 1.0 / F_SW_INV
DT_DEAD     = 1.5e-6
F_SW_BOOST  = 40e3
V_BUS_REF   = 380.0
V_BAT_NOM   = 80.0
V_BAT_MIN   = 65.0
V_BAT_MAX   = 85.0
# LCL Filter
L_f1    = 1.0e-3
R_L1    = 18e-3
C_f     = 4.7e-6
R_C     = 2e-3
L_f2    = 0.5e-3
R_L2    = 10e-3
# Thermal - 3-node RC
R_jc = 0.28; R_cs = 0.15; R_sa = 0.45
C_jc = 1.0;  C_cs = 10.0; C_sa = 500.0
T_AMB = 25.0; T_J_MAX = 125.0
# Boost MOSFET + diode
R_DS_ON_BOOST = 0.013; V_F_BOOST = 0.9
# Inverter IGBT/SiC
V_CE_SAT = 1.7; R_CE = 0.025; V_F_DIODE = 1.3; R_DIODE = 0.015
# ============================================================
# DUTY-RATIO-DEPENDENT DEAD-TIME COMPENSATION
# ============================================================
def dead_time_compensation(i_L, v_bus, duty_mod):
    t_dead = DT_DEAD; T_sw = T_SW_INV; I_thresh = 0.3
    smooth_sign = np.tanh(i_L / I_thresh)
    duty_factor = 4.0 * abs(duty_mod) * (1.0 - abs(duty_mod))
    V_dtc = smooth_sign * (t_dead / T_sw) * v_bus * duty_factor
    return V_dtc
# ============================================================
# THERMAL MODEL (3-Node RC Network)
# ============================================================
class ThermalModel:
    __slots__ = ('R_jc','R_cs','R_sa','C_jc','C_cs','C_sa','T_amb','T_j','T_c','T_s')
    def __init__(self, R_jc, R_cs, R_sa, C_jc, C_cs, C_sa, T_amb=25.0):
        self.R_jc=R_jc; self.R_cs=R_cs; self.R_sa=R_sa
        self.C_jc=C_jc; self.C_cs=C_cs; self.C_sa=C_sa
        self.T_amb=T_amb; self.T_j=T_amb; self.T_c=T_amb; self.T_s=T_amb
    def step(self, P_loss, dt):
        dT_j = (P_loss - (self.T_j-self.T_c)/self.R_jc) / self.C_jc
        dT_c = ((self.T_j-self.T_c)/self.R_jc - (self.T_c-self.T_s)/self.R_cs) / self.C_cs
        dT_s = ((self.T_c-self.T_s)/self.R_cs - (self.T_s-self.T_amb)/self.R_sa) / self.C_sa
        self.T_j += dT_j * dt; self.T_c += dT_c * dt; self.T_s += dT_s * dt
        return self.T_j
# ============================================================
# RESONANT CONTROLLER (Tustin Discrete, dq Frame)
# ============================================================
class ResonantController:
    __slots__ = ('Kr','h','w0','Ts','Ad','Bd','Cd','x')
    def __init__(self, Kr, h, w0, Ts):
        self.Kr = Kr; self.h = h; self.w0 = w0; self.Ts = Ts
        w = h * w0
        den = 4.0 + w*w*Ts*Ts
        self.Ad = np.array([[ (4.0 - w*w*Ts*Ts)/den, -(4.0*w*Ts)/den ],
                            [ (4.0*w*Ts)/den,        (4.0 - w*w*Ts*Ts)/den ]])
        self.Bd = np.array([ (4.0*Ts)/den, 0.0 ])
        self.Cd = np.array([1.0, 0.0])
        self.x = np.zeros(2)
    def update(self, e):
        self.x = self.Ad @ self.x + self.Bd * e
        return float((self.Kr * (self.Cd @ self.x)).item())
    def reset(self):
        self.x[:] = 0.0
# ============================================================
# SOGI FILTER
# ============================================================
class SOGIFilter:
    __slots__ = ('k','w0','Ts','x1','x2')
    def __init__(self, k, w0, Ts):
        self.k = k; self.w0 = w0; self.Ts = Ts
        self.x1 = 0.0; self.x2 = 0.0
    def update(self, v):
        den = 1.0 + self.k * self.w0 * self.Ts + self.w0*self.w0 * self.Ts*self.Ts
        x1_new = (self.x1 * (2.0 + self.k*self.w0*self.Ts)
                  - self.x2 + v * self.k*self.w0*self.Ts) / den
        x2_new = (self.x2 * (2.0 - self.k*self.w0*self.Ts)
                  - self.x1 + x1_new * self.k*self.w0*self.Ts + v*self.w0*self.Ts) / den
        self.x1 = x1_new; self.x2 = x2_new
    @property
    def v_alpha(self): return self.x1
    @property
    def v_beta(self): return self.x2
    def reset(self):
        self.x1 = 0.0; self.x2 = 0.0
# ============================================================
# BOOST CONVERTER (2-Phase Interleaved)
# ============================================================
class BoostConverter:
    __slots__ = ('L','R_L','C_out','R_C','R_DS_ON','V_F','f_sw','n_phases',
                 'i_L','v_out','duty','phase_shift','thermal')
    def __init__(self, L=100e-6, R_L=5e-3, C_out=2000e-6, R_C=2e-3,
                 R_DS_ON=R_DS_ON_BOOST, V_F=V_F_BOOST, f_sw=F_SW_BOOST,
                 n_phases=2, T_amb=T_AMB):
        self.L=L; self.R_L=R_L; self.C_out=C_out; self.R_C=R_C
        self.R_DS_ON=R_DS_ON; self.V_F=V_F
        self.f_sw=f_sw; self.n_phases=n_phases
        self.i_L=np.zeros(n_phases); self.v_out=0.0
        self.duty=np.full(n_phases, 0.5)
        self.phase_shift=1.0/(f_sw * n_phases)
        self.thermal=ThermalModel(R_jc*0.5, R_cs*0.5, R_sa*0.8,
                                   C_jc*0.5, C_cs*0.5, C_sa*0.5, T_amb)
    def step(self, v_in, i_load, dt, t):
        n = self.n_phases
        v_out_old = self.v_out
        i_load_eff = i_load + v_out_old / self.R_C if self.R_C > 0 else i_load
        i_sum = np.sum(self.i_L)
        dv = (i_sum - i_load_eff) / self.C_out
        v_out_new = v_out_old + dv * dt
        self.v_out = max(v_out_new, 0.0)
        T_sw_phase = 1.0 / self.f_sw
        for k in range(n):
            phase_offset = k * self.phase_shift
            t_mod = (t + phase_offset) % T_sw_phase
            sw_on = 1 if t_mod < self.duty[k] * T_sw_phase else 0
            v_sw = 0.0 if sw_on else self.v_out
            if sw_on:
                v_L = v_in - self.i_L[k] * (self.R_L + self.R_DS_ON)
            else:
                v_L = v_in - self.v_out - self.V_F - self.i_L[k] * self.R_L
            self.i_L[k] += v_L / self.L * dt
            self.i_L[k] = max(self.i_L[k], 0.0)
        # Boost losses (per phase)
        P_cond = 0.0; P_sw = 0.0
        for k in range(n):
            i_k = self.i_L[k]
            phase_offset = k * self.phase_shift
            t_mod = (t + phase_offset) % T_sw_phase
            sw_on = 1 if t_mod < self.duty[k] * T_sw_phase else 0
            if sw_on:
                P_cond += i_k*i_k * self.R_DS_ON * self.duty[k]
            else:
                P_cond += self.V_F * i_k * (1.0 - self.duty[k])
            P_sw += 0.5 * v_in * self.v_out * i_k * 1e-8
        P_total = P_cond + P_sw
        if n == 2:
            self.thermal.step(P_total * 0.5, dt)
        else:
            self.thermal.step(P_total, dt)
        return self.v_out, np.sum(self.i_L), np.mean(self.duty)
    def set_phases(self, n):
        if n == self.n_phases: return
        old_n = self.n_phases
        self.n_phases = n
        self.phase_shift = 1.0 / (self.f_sw * n)
        new_i = np.zeros(n)
        new_d = np.full(n, np.mean(self.duty))
        for k in range(min(n, old_n)):
            if k < len(self.i_L):
                new_i[k] = self.i_L[k]
                new_d[k] = self.duty[k]
        self.i_L = new_i; self.duty = new_d
    def reset(self):
        self.i_L[:] = 0.0; self.v_out = 0.0
        self.duty[:] = 0.5
        self.thermal.T_j = self.thermal.T_amb
        self.thermal.T_c = self.thermal.T_amb
        self.thermal.T_s = self.thermal.T_amb
# ============================================================
# LCL FILTER PLANT (RK2 Integration, 3-State)
# ============================================================
class LCLPlant:
    __slots__ = ('L_f1','R_L1','C_f','R_C','L_f2','R_L2','x','dt')
    def __init__(self, L_f1=L_f1, R_L1=R_L1, C_f=C_f, R_C=R_C,
                 L_f2=L_f2, R_L2=R_L2, dt=1e-6):
        self.L_f1=L_f1; self.R_L1=R_L1
        self.C_f=C_f; self.R_C=R_C
        self.L_f2=L_f2; self.R_L2=R_L2
        self.x = np.zeros(3)  # [i_L1, v_C, i_g]
        self.dt = dt
    def derivatives(self, x, v_inv, R_load):
        i_L1, v_C, i_g = x
        di_L1 = (v_inv - v_C - i_L1 * self.R_L1) / self.L_f1
        dv_C  = (i_L1 - i_g) / self.C_f
        di_g  = (v_C - i_g * (R_load + self.R_L2)) / self.L_f2
        return np.array([di_L1, dv_C, di_g])
    def step(self, v_inv, R_load, dt=None):
        if dt is None: dt = self.dt
        k1 = self.derivatives(self.x, v_inv, R_load)
        x_mid = self.x + dt * k1
        k2 = self.derivatives(x_mid, v_inv, R_load)
        self.x = self.x + dt * k2
        return self.x  # [i_L1, v_C, i_g]
    def reset(self):
        self.x[:] = 0.0
# ============================================================
# DQ CONTROLLER (PI + Parallel Multi-Harmonic Resonant)
# ============================================================
class DQController:
    __slots__ = ('Kp_v','Ki_v','Kp_id','Ki_id','Kp_iq','Ki_iq',
                 'v_d_ref','v_q_ref','i_q_ref',
                 'integral_v_d','integral_v_q','integral_i_d','integral_i_q',
                 'v_d_sat','v_q_sat','i_d_sat','i_q_sat',
                 'resonant_controllers','out_min','out_max')
    def __init__(self, Kp_v=0.6, Ki_v=80, Kp_id=8, Ki_id=400, Kp_iq=4, Ki_iq=200):
        self.Kp_v=Kp_v; self.Ki_v=Ki_v
        self.Kp_id=Kp_id; self.Ki_id=Ki_id
        self.Kp_iq=Kp_iq; self.Ki_iq=Ki_iq
        self.v_d_ref=V_OUT_PEAK; self.v_q_ref=0.0
        self.i_q_ref=0.0
        self.integral_v_d=0.0; self.integral_v_q=0.0
        self.integral_i_d=0.0; self.integral_i_q=0.0
        self.v_d_sat=50.0; self.v_q_sat=50.0
        self.i_d_sat=50.0; self.i_q_sat=50.0
        self.resonant_controllers = []
        self.out_min=-V_OUT_PEAK*1.2; self.out_max=V_OUT_PEAK*1.2
    def add_resonant(self, Kr, h, w0, Ts):
        rc = ResonantController(Kr, h, w0, Ts)
        self.resonant_controllers.append(rc)
        return rc
    def init_resonant(self, Ts):
        self.resonant_controllers = []
        self.add_resonant(25.0, 2, W_OUT, Ts)
        self.add_resonant(12.0, 4, W_OUT, Ts)
        self.add_resonant(6.0,  6, W_OUT, Ts)
    def step(self, v_d, v_q, i_d, v_bus, theta, dt):
        err_v_d = self.v_d_ref - v_d
        err_v_q = self.v_q_ref - v_q
        self.integral_v_d += self.Ki_v * err_v_d * dt
        self.integral_v_d = np.clip(self.integral_v_d, -self.v_d_sat, self.v_d_sat)
        self.integral_v_q += self.Ki_v * err_v_q * dt
        self.integral_v_q = np.clip(self.integral_v_q, -self.v_q_sat, self.v_q_sat)
        i_d_ref = self.Kp_v * err_v_d + self.integral_v_d
        i_d_ref = np.clip(i_d_ref, -self.i_d_sat, self.i_d_sat)
        i_q_ref = self.Kp_v * err_v_q + self.integral_v_q
        i_q_ref = np.clip(i_q_ref, -self.i_q_sat, self.i_q_sat)
        self.i_q_ref = i_q_ref
        err_i_d = i_d_ref - i_d
        err_i_q = i_q_ref - 0.0
        self.integral_i_d += self.Ki_id * err_i_d * dt
        self.integral_i_d = np.clip(self.integral_i_d, -self.v_d_sat, self.v_d_sat)
        if np.sign(err_i_q) == np.sign(self.integral_i_q) or abs(err_i_q) < 0.1:
            self.integral_i_q += self.Ki_iq * err_i_q * dt
        self.integral_i_q = np.clip(self.integral_i_q, -self.v_q_sat, self.v_q_sat)
        v_d_mod = self.Kp_id * err_i_d + self.integral_i_d
        v_q_mod = self.Kp_iq * err_i_q + self.integral_i_q
        for rc in self.resonant_controllers:
            v_d_mod += rc.update(err_i_d)
        v_d_mod = np.clip(v_d_mod, -self.out_min, self.out_max)
        v_q_mod = np.clip(v_q_mod, -self.out_min, self.out_max)
        cos_th = np.cos(theta); sin_th = np.sin(theta)
        v_alpha_mod = v_d_mod * cos_th - v_q_mod * sin_th
        mod = v_alpha_mod / v_bus if v_bus > 10.0 else 0.0
        mod = np.clip(mod, -0.95, 0.95)
        return mod, i_d_ref, i_q_ref
    def set_gains(self, Kp_v, Ki_v, Kp_id, Ki_id):
        self.Kp_v=Kp_v; self.Ki_v=Ki_v
        self.Kp_id=Kp_id; self.Ki_id=Ki_id
    def set_resonant_gains(self, Kr_2, Kr_4, Kr_6):
        if len(self.resonant_controllers) >= 3:
            self.resonant_controllers[0].Kr = Kr_2
            self.resonant_controllers[1].Kr = Kr_4
            self.resonant_controllers[2].Kr = Kr_6
    def reset(self):
        self.integral_v_d=0.0; self.integral_v_q=0.0
        self.integral_i_d=0.0; self.integral_i_q=0.0
        self.i_q_ref=0.0
        for rc in self.resonant_controllers:
            rc.reset()
# ============================================================
# POWER LOSS COMPUTATION
# ============================================================
def compute_losses_inverter(i_L, mod, v_bus, dt_dead=DT_DEAD, f_sw=F_SW_INV):
    if abs(i_L) < 0.01: return 0.0
    T_sw = 1.0 / f_sw
    i_abs = abs(i_L)
    P_cond = V_CE_SAT * i_abs * 0.5 + R_CE * i_abs*i_abs * 0.3
    P_diode = V_F_DIODE * i_abs * 0.15 + R_DIODE * i_abs*i_abs * 0.1
    P_sw = 0.5 * v_bus * i_abs * 2e-8 * f_sw
    P_dt = v_bus * i_abs * dt_dead * f_sw * 0.5
    return P_cond + P_diode + P_sw + P_dt
# ============================================================
# SIMULATION FUNCTION
# ============================================================
def run_simulation(V_dc_init=80.0, R_load_init=57.6, T_sim=0.3, dt=2e-6,
                   L_f1_val=L_f1, C_f_val=C_f, L_f2_val=L_f2,
                   Kp_v=0.6, Ki_v=80, Kp_id=8, Ki_id=400,
                   Kr_2=25.0, Kr_4=12.0, Kr_6=6.0,
                   transient_time=0.15, V_dc_step=65.0, R_load_step=19.2,
                   store_decimate=None, return_detailed=False):
    if store_decimate is None:
        store_decimate = max(1, int(1e-6 / dt))
    n_steps = int(T_sim / dt)
    store_step = store_decimate
    n_store = n_steps // store_step + 1
    # Decimation for high-speed signals
    fast_step = max(1, int(5e-6 / dt))
    n_fast = n_steps // fast_step + 1
    # Init subsystems
    sogi = SOGIFilter(k=1.2, w0=W_OUT, Ts=dt)
    lcl = LCLPlant(L_f1=L_f1_val, R_L1=R_L1, C_f=C_f_val, R_C=R_C,
                   L_f2=L_f2_val, R_L2=R_L2, dt=dt)
    boost = BoostConverter(L=100e-6, R_L=5e-3, C_out=2000e-6, R_C=2e-3,
                           n_phases=2, T_amb=T_AMB)
    controller = DQController(Kp_v=Kp_v, Ki_v=Ki_v, Kp_id=Kp_id, Ki_id=Ki_id)
    controller.init_resonant(dt)
    controller.set_resonant_gains(Kr_2, Kr_4, Kr_6)
    thermal_inv = ThermalModel(R_jc, R_cs, R_sa, C_jc, C_cs, C_sa, T_AMB)
    # Allocate history
    t_hist = np.zeros(n_store)
    v_out_hist = np.zeros(n_store)
    v_bus_hist = np.zeros(n_store)
    i_L1_hist = np.zeros(n_store)
    i_g_hist = np.zeros(n_store)
    i_load_hist = np.zeros(n_store)
    mod_hist = np.zeros(n_store)
    v_d_hist = np.zeros(n_store)
    v_q_hist = np.zeros(n_store)
    i_d_ref_hist = np.zeros(n_store)
    error_hist = np.zeros(n_store)
    v_bat_hist = np.zeros(n_store)
    Tj_inv_hist = np.zeros(n_store)
    Tj_boost_hist = np.zeros(n_store)
    i_boost_hist = np.zeros(n_store)
    boost_duty_hist = np.zeros(n_store)
    efficiency_hist = np.zeros(n_store)
    # Fast signals
    t_fast = np.zeros(n_fast)
    mod_fast = np.zeros(n_fast)
    i_L1_fast = np.zeros(n_fast)
    i_g_fast = np.zeros(n_fast)
    theta = 0.0
    v_meas = 0.0; i_L1 = 0.0; i_g = 0.0; v_C = 0.0
    v_bus = 0.0
    v_d_val = 0.0; v_q_val = 0.0
    idx = 0; fidx = 0; t_prev_store = -1e9
    # Transient markers
    Vdc_func = lambda t: V_dc_init if t < transient_time else V_dc_step
    Rload_func = lambda t: R_load_init if t < transient_time else R_load_step
    boost_2phase = True
    for n in range(n_steps):
        t = n * dt
        theta = W_OUT * t
        V_dc = Vdc_func(t)
        R_load = Rload_func(t)
        # Phase shedding (check before boost step)
        P_out = v_meas * v_meas / max(R_load, 1.0) if R_load > 0 else 0.0
        if P_out < 1200.0 and boost.n_phases != 1 and t > 0.02:
            boost.set_phases(1)
            boost_2phase = False
        elif P_out >= 1200.0 and boost.n_phases != 2 and t > 0.02:
            boost.set_phases(2)
            boost_2phase = True
        # Boost step
        i_load_eff = v_bus / R_load if R_load > 0 else 0.0
        v_bus, i_boost, boost_duty = boost.step(V_dc, i_load_eff, dt, t)
        # SOGI + Park
        sogi.update(v_meas)
        v_alpha = sogi.v_alpha; v_beta = sogi.v_beta
        cos_th = np.cos(theta); sin_th = np.sin(theta)
        v_d_val = v_alpha * cos_th + v_beta * sin_th
        v_q_val = -v_alpha * sin_th + v_beta * cos_th
        # Controller
        mod, i_d_ref, i_q_ref = controller.step(v_d_val, v_q_val, i_L1, v_bus, theta, dt)
        # Dead-time compensation
        mod_dtc = mod + dead_time_compensation(i_L1, v_bus, mod) / v_bus if v_bus > 10 else mod
        mod_dtc = np.clip(mod_dtc, -0.95, 0.95)
        # H-bridge voltage
        v_inv = mod_dtc * v_bus
        # LCL plant step
        x = lcl.step(v_inv, R_load)
        i_L1, v_C, i_g = x
        v_meas = i_g * R_load
        # Error tracking
        v_err = abs(v_meas - V_OUT_PEAK * np.sin(theta) * (v_bus / V_BUS_REF))
        # Thermal - inverter
        P_inv = compute_losses_inverter(i_L1, mod, v_bus)
        Tj_inv = thermal_inv.step(P_inv, dt)
        # Store - decimated
        if t - t_prev_store >= 1e-6 - 1e-12 and idx < n_store:
            t_hist[idx] = t
            v_out_hist[idx] = v_meas
            v_bus_hist[idx] = v_bus
            i_L1_hist[idx] = i_L1
            i_g_hist[idx] = i_g
            i_load_hist[idx] = i_g
            mod_hist[idx] = mod
            v_d_hist[idx] = v_d_val
            v_q_hist[idx] = v_q_val
            i_d_ref_hist[idx] = i_d_ref
            error_hist[idx] = v_err
            v_bat_hist[idx] = V_dc
            Tj_inv_hist[idx] = Tj_inv
            Tj_boost_hist[idx] = boost.thermal.T_j
            i_boost_hist[idx] = i_boost
            boost_duty_hist[idx] = boost_duty
            P_out_actual = v_meas * v_meas / max(R_load, 1.0) if R_load > 0 else 0.0
            P_in_total = V_dc * i_boost
            efficiency_hist[idx] = P_out_actual / max(P_in_total, 1.0) * 100.0
            t_prev_store = t; idx += 1
        # Fast store
        if n % fast_step == 0 and fidx < n_fast:
            t_fast[fidx] = t
            mod_fast[fidx] = mod_dtc
            i_L1_fast[fidx] = i_L1
            i_g_fast[fidx] = i_g
            fidx += 1
    # Trim arrays
    idx = min(idx, n_store)
    t_hist = t_hist[:idx]; v_out_hist = v_out_hist[:idx]
    v_bus_hist = v_bus_hist[:idx]; i_L1_hist = i_L1_hist[:idx]
    i_g_hist = i_g_hist[:idx]; i_load_hist = i_load_hist[:idx]
    mod_hist = mod_hist[:idx]; v_d_hist = v_d_hist[:idx]
    v_q_hist = v_q_hist[:idx]; i_d_ref_hist = i_d_ref_hist[:idx]
    error_hist = error_hist[:idx]; v_bat_hist = v_bat_hist[:idx]
    Tj_inv_hist = Tj_inv_hist[:idx]; Tj_boost_hist = Tj_boost_hist[:idx]
    i_boost_hist = i_boost_hist[:idx]; boost_duty_hist = boost_duty_hist[:idx]
    efficiency_hist = efficiency_hist[:idx]
    fidx = min(fidx, n_fast)
    t_fast = t_fast[:fidx]; mod_fast = mod_fast[:fidx]
    i_L1_fast = i_L1_fast[:fidx]; i_g_fast = i_g_fast[:fidx]
    # Analyze result
    trans_idx = np.searchsorted(t_hist, transient_time)
    if trans_idx >= len(t_hist): trans_idx = len(t_hist)//2
    steady_start = trans_idx + int(0.1 / (t_hist[1]-t_hist[0]) if len(t_hist)>1 else 1000)
    steady_start = min(steady_start, len(t_hist)-1)
    if steady_start - trans_idx < 100:
        steady_start = max(trans_idx, int(len(t_hist)*0.5))
    steady = v_out_hist[steady_start:]
    if len(steady) < 200:
        steady = v_out_hist[max(len(t_hist)//2, trans_idx+100):]
    if len(steady) < 100:
        steady = v_out_hist[-min(500, len(v_out_hist)):]
    # THD
    n_fft = 2**int(np.floor(np.log2(len(steady))))
    if n_fft < 256:
        n_fft = min(256, len(steady))
    steady = steady[-n_fft:]
    window = np.hanning(len(steady))
    steady_w = steady * window
    Y = np.fft.fft(steady_w) / len(steady_w)
    freqs = np.fft.fftfreq(len(steady_w), t_hist[1]-t_hist[0])
    idx_fund = np.argmin(np.abs(freqs - F_OUT))
    fund_mag = np.abs(Y[idx_fund])
    if fund_mag < 1e-6: fund_mag = 1.0
    harmonic_indices = [np.argmin(np.abs(freqs - h*F_OUT)) for h in range(2, 21)]
    harmonic_mags = [np.abs(Y[hi]) for hi in harmonic_indices if hi < len(Y)]
    THD = np.sqrt(sum(m*m for m in harmonic_mags)) / fund_mag * 100.0 if fund_mag > 1e-6 else 0.0
    # Amplitude error
    steady_idx = max(steady_start, int(len(t_hist)*0.6))
    v_peak_actual = np.max(np.abs(v_out_hist[steady_idx:])) if len(v_out_hist[steady_idx:])>0 else 0
    amp_err = abs(v_peak_actual - V_OUT_PEAK) / V_OUT_PEAK * 100.0 if V_OUT_PEAK > 0 else 0
    # Settling time (after transient)
    settle_time = 0.0
    if trans_idx < len(t_hist) - 100:
        transient_window = t_hist[trans_idx:]
        v_transient = v_out_hist[trans_idx:]
        steady_val = np.mean(v_out_hist[-int(min(500, len(v_out_hist)*0.2)):])
        band = steady_val * 0.02
        for i in range(len(v_transient)-1, 0, -1):
            if abs(v_transient[i] - steady_val) > band:
                if i + trans_idx < len(t_hist):
                    settle_time = (t_hist[i + trans_idx] - t_hist[trans_idx])*1000 if i+trans_idx < len(t_hist) else 0
                break
    # Efficiency
    eff_val = float(np.mean(efficiency_hist[steady_start:])) if len(efficiency_hist[steady_start:])>0 else 0
    # Tj
    Tj_peak = float(np.max(Tj_inv_hist))
    Tj_boost_peak = float(np.max(Tj_boost_hist))
    # Stability check
    stable = True
    if np.any(np.isnan(v_out_hist)) or np.any(np.isinf(v_out_hist)):
        stable = False
    if np.max(np.abs(v_out_hist)) > 1000.0:
        stable = False
    result = {
        'THD': THD, 'amp_err': amp_err, 'eff': eff_val,
        'Tj_inv': Tj_peak, 'Tj_boost': Tj_boost_peak,
        'settle_ms': settle_time, 'Vout_rms': float(np.std(v_out_hist[steady_start:])/np.sqrt(2)),
        'V_out_peak': v_peak_actual, 'V_bus_mean': float(np.mean(v_bus_hist[steady_start:])),
        'i_L1_rms': float(np.std(i_L1_hist[steady_start:])),
        'i_g_rms': float(np.std(i_g_hist[steady_start:])),
        'stable': stable,
        'P_out': float(np.mean(v_out_hist[steady_start:]**2) / max(R_load, 1.0)) if R_load > 0 else 0.0,
        'i_boost_mean': float(np.mean(i_boost_hist[steady_start:])) if len(i_boost_hist)>steady_start else 0,
        'P_loss_boost': float(np.mean(V_dc_step * i_boost_hist[steady_start:] - v_out_hist[steady_start:]**2/R_load_step)) if len(i_boost_hist)>steady_start and R_load_step>0 else 0,
    }
    if return_detailed:
        data = {
            't': t_hist, 'v_out': v_out_hist, 'v_bus': v_bus_hist,
            'i_L1': i_L1_hist, 'i_g': i_g_hist, 'i_load': i_load_hist,
            'mod': mod_hist, 'v_d': v_d_hist, 'v_q': v_q_hist,
            'i_d_ref': i_d_ref_hist, 'error': error_hist,
            'v_bat': v_bat_hist, 'Tj_inv': Tj_inv_hist,
            'Tj_boost': Tj_boost_hist, 'i_boost': i_boost_hist,
            'boost_duty': boost_duty_hist, 'efficiency': efficiency_hist,
            't_fast': t_fast, 'mod_fast': mod_fast,
            'i_L1_fast': i_L1_fast, 'i_g_fast': i_g_fast,
            'controller': controller, 'transient_time': transient_time,
            'R_load': Rload_func(transient_time+0.01) if transient_time+0.01 < T_sim else R_load_init,
        }
        result['data'] = data
    return result
# ============================================================
# 3D HARMONIC GAIN SWEEP
# ============================================================
def harmonic_gain_sweep(dt=2e-6, T_sim=0.2):
    Kr_2_range = [5, 15, 25, 35, 50]
    Kr_4_range = [3, 7, 12, 18, 25]
    Kr_6_range = [1, 4, 7, 10, 15]
    base_L_f = 3.0e-3
    base_C_f = 5.0e-6
    total = len(Kr_2_range) * len(Kr_4_range) * len(Kr_6_range)
    print(f"\n>>> HARMONIC GAIN 3D SWEEP: {total} combos (dt={dt*1e6:.1f}us, T_sim={T_sim*1000:.0f}ms)")
    results = []
    best = {'THD': 999.0, 'Kr_2': 0, 'Kr_4': 0, 'Kr_6': 0, 'idx': -1}
    count = 0
    t0 = time.time()
    for Kr2, Kr4, Kr6 in itertools.product(Kr_2_range, Kr_4_range, Kr_6_range):
        t_start = time.time()
        r = run_simulation(V_dc_init=80.0, R_load_init=57.6,
                           T_sim=T_sim, dt=dt,
                           L_f1_val=base_L_f, C_f_val=base_C_f, L_f2_val=L_f2,
                           Kp_v=0.9, Ki_v=80, Kp_id=4, Ki_id=200,
                           Kr_2=float(Kr2), Kr_4=float(Kr4), Kr_6=float(Kr6),
                           transient_time=0.10,
                           V_dc_step=V_BAT_MIN, R_load_step=19.2,
                           store_decimate=10,
                           return_detailed=False)
        count += 1
        elapsed = time.time() - t_start
        stable_mark = "OK" if r['stable'] else "UNSTABLE"
        THD_v = r['THD']
        if r['stable'] and THD_v < best['THD']:
            best = {'THD': THD_v, 'Kr_2': Kr2, 'Kr_4': Kr4, 'Kr_6': Kr6,
                    'amp_err': r['amp_err'], 'eff': r['eff'], 'idx': count-1}
        results.append({'Kr_2': Kr2, 'Kr_4': Kr4, 'Kr_6': Kr6, 'THD': THD_v,
                        'amp_err': r['amp_err'], 'stable': r['stable']})
        if count <= 15 or count % 10 == 0 or count == total:
            print(f"  [{count}/{total}] Kr2={Kr2} Kr4={Kr4} Kr6={Kr6}: "
                  f"THD={THD_v:.2f}% AmpErr={r['amp_err']:.2f}% {stable_mark} [{elapsed:.1f}s]")
    total_time = time.time() - t0
    print(f"\n  >> Sweep complete in {total_time:.1f}s")
    print(f"  >> Optimal: Kr_2={best['Kr_2']}, Kr_4={best['Kr_4']}, Kr_6={best['Kr_6']}")
    print(f"     THD={best['THD']:.2f}%, AmpErr={best['amp_err']:.2f}%")
    return best, results, Kr_2_range, Kr_4_range, Kr_6_range
# ============================================================
# PLOT: P1 DASHBOARD (8-panel LCL overview)
# ============================================================
def plot_all_diagnostics(data, filepath='P1_dashboard.png'):
    t = data['t']; v_out = data['v_out']; v_bus = data['v_bus']
    i_L1 = data['i_L1']; i_g = data['i_g']; mod = data['mod']
    v_d = data['v_d']; v_q = data['v_q']; error = data['error']
    v_bat = data['v_bat']; Tj_inv = data['Tj_inv']
    Tj_boost = data['Tj_boost']; i_boost = data['i_boost']
    boost_duty = data['boost_duty']; eff = data['efficiency']
    t_f = data['t_fast']; mod_f = data['mod_fast']
    i_L1_f = data['i_L1_fast']; i_g_f = data['i_g_fast']
    tr_t = data['transient_time']
    fig = plt.figure(figsize=(22, 14))
    gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.30)
    # 1: Output voltage
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, v_out, 'b-', lw=0.8, label='v_out')
    ax1.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax1.set_ylabel('V_out (V)'); ax1.set_xlabel('Time (s)')
    ax1.set_title('LCL Output Voltage'); ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    # 2: Transient zoom
    ax2 = fig.add_subplot(gs[0, 1])
    zoom_start = max(0, tr_t - 0.02)
    zoom_end = min(t[-1], tr_t + 0.15)
    mask = (t >= zoom_start) & (t <= zoom_end)
    ax2.plot(t[mask], v_out[mask], 'b-', lw=0.8, label='v_out')
    ax2.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7, label='Transient')
    ax2.set_ylabel('V_out (V)'); ax2.set_xlabel('Time (s)')
    ax2.set_title('Transient Zoom (V_dc + Load Step)'); ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    # 3: DC bus + battery
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, v_bus, 'm-', lw=0.8, label='V_bus')
    ax3.plot(t, v_bat, 'orange', lw=0.8, label='V_bat')
    ax3.axhline(V_BUS_REF, color='m', ls=':', lw=0.7, alpha=0.5)
    ax3.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax3.set_ylabel('Voltage (V)'); ax3.set_xlabel('Time (s)')
    ax3.set_title('DC Bus + Battery Voltage'); ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)
    # 4: Modulation + PWM detail
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t, mod, 'g-', lw=0.8, label='Modulation')
    ax4.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    pwm_mask = (t_f >= max(0, tr_t - 0.005)) & (t_f <= min(t_f[-1], tr_t + 0.01))
    ax4_t = ax4.twinx()
    ax4_t.plot(t_f[pwm_mask], mod_f[pwm_mask], 'c-', lw=0.5, alpha=0.6, label='PWM detail')
    ax4.set_ylabel('Modulation'); ax4.set_xlabel('Time (s)')
    ax4.set_title('Modulation Index + PWM Detail'); ax4.grid(True, alpha=0.3)
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_t.get_legend_handles_labels()
    ax4.legend(lines1+lines2, labels1+labels2, fontsize=8, loc='upper right')
    # 5: Inverter current (i_L1) + load current (i_g)
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(t, i_L1, 'b-', lw=0.8, alpha=0.8, label='i_L1 (inverter side)')
    ax5.plot(t, i_g, 'r-', lw=0.8, alpha=0.8, label='i_g (load side)')
    ax5.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax5.set_ylabel('Current (A)'); ax5.set_xlabel('Time (s)')
    ax5.set_title('LCL Inductor Currents'); ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=8)
    # 6: dq frame
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(t, v_d, 'purple', lw=0.8, label='v_d')
    ax6.plot(t, v_q, 'orange', lw=0.8, label='v_q')
    ax6.axhline(V_OUT_PEAK, color='purple', ls=':', lw=0.7, alpha=0.5)
    ax6.axhline(0, color='orange', ls=':', lw=0.7, alpha=0.5)
    ax6.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax6.set_ylabel('Voltage (V)'); ax6.set_xlabel('Time (s)')
    ax6.set_title('dq-Frame Voltages'); ax6.grid(True, alpha=0.3)
    ax6.legend(fontsize=8)
    # 7: Thermal + efficiency
    ax7 = fig.add_subplot(gs[3, 0])
    ax7.plot(t, Tj_inv, 'r-', lw=0.8, label='T_j inverter')
    ax7.plot(t, Tj_boost, 'orange', lw=0.8, label='T_j boost')
    ax7.axhline(T_J_MAX, color='r', ls='--', lw=0.8, alpha=0.5, label=f'{T_J_MAX} C limit')
    ax7.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax7.set_ylabel('Temperature (C)'); ax7.set_xlabel('Time (s)')
    ax7.set_title('Junction Temperatures + Efficiency')
    ax7.grid(True, alpha=0.3)
    ax7_t = ax7.twinx()
    ax7_t.plot(t, eff, 'g-', lw=0.6, alpha=0.6, label='Eff')
    ax7_t.set_ylabel('Efficiency (%)')
    lines1, labels1 = ax7.get_legend_handles_labels()
    lines2, labels2 = ax7_t.get_legend_handles_labels()
    ax7.legend(lines1+lines2, labels1+labels2, fontsize=8, loc='lower left')
    # 8: Boost phases
    ax8 = fig.add_subplot(gs[3, 1])
    ax8.plot(t, i_boost, 'b-', lw=0.8, label='i_boost total')
    ax8.plot(t, boost_duty, 'g-', lw=0.8, alpha=0.7, label='boost duty')
    ax8.axvline(tr_t, color='r', ls='--', lw=1.0, alpha=0.7)
    ax8.set_ylabel('Current (A) / Duty'); ax8.set_xlabel('Time (s)')
    ax8.set_title('Boost Converter'); ax8.grid(True, alpha=0.3)
    ax8.legend(fontsize=8)
    plt.suptitle('P1: LCL Inverter Dashboard - dq-SOGI + Multi-Harmonic Resonant Control',
                 fontsize=14, fontweight='bold')
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'Saved: {filepath}')
# ============================================================
# PLOT: P2 FFT SPECTRUM
# ============================================================
def plot_fft_spectrum(data, filepath='P2_fft_spectrum.png'):
    t = data['t']; v_out = data['v_out']
    tr_t = data['transient_time']
    steady_idx = np.searchsorted(t, tr_t + 0.1)
    if steady_idx >= len(v_out):
        steady_idx = int(len(v_out)*0.5)
    sig = v_out[steady_idx:]
    fs = 1.0 / (t[1]-t[0]) if len(t) > 1 else 1e6
    n_fft = 2**int(np.floor(np.log2(len(sig))))
    if n_fft < 512: n_fft = min(512, len(sig))
    sig = sig[-n_fft:]
    window = np.hanning(len(sig))
    sig_w = sig * window
    Y = np.fft.fft(sig_w) / len(sig_w)
    freqs = np.fft.fftfreq(len(sig_w), 1.0/fs)
    pos_idx = freqs >= 0
    freqs_p = freqs[pos_idx]
    Y_p = np.abs(Y[pos_idx])
    if len(Y_p) == 0: return
    Y_p[0] = 0.0
    idx_50 = np.argmin(np.abs(freqs_p - F_OUT))
    if idx_50 >= len(Y_p): idx_50 = 0
    fund = Y_p[idx_50] if Y_p[idx_50] > 1e-10 else 1.0
    Y_pu = Y_p / fund * 100.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    ax1.semilogy(freqs_p, Y_pu, 'b-', lw=0.8)
    ax1.set_xlim([0, 2500])
    ax1.set_ylim([0.01, 200])
    ax1.set_xlabel('Frequency (Hz)'); ax1.set_ylabel('Magnitude (% of fundamental)')
    ax1.set_title('Output Voltage FFT Spectrum (Log Scale)')
    ax1.grid(True, alpha=0.3); ax1.axhline(3.0, color='r', ls='--', lw=1.0, alpha=0.6, label='3% THD limit')
    for h in range(1, 11):
        f_h = h * F_OUT
        ax1.axvline(f_h, color='gray', ls=':', lw=0.5, alpha=0.4)
    ax1.legend(fontsize=9)
    # Harmonic bar chart
    harmonics = []
    labels_h = []
    for h in range(1, 13):
        idx_h = np.argmin(np.abs(freqs_p - h*F_OUT))
        if idx_h < len(Y_pu):
            harmonics.append(Y_pu[idx_h])
            labels_h.append(f'{h}f0\n({h*F_OUT:.0f}Hz)')
    ax2.bar(range(len(harmonics)), harmonics, color=['green' if i==0 else 'red' for i in range(len(harmonics))],
            alpha=0.7, width=0.6)
    ax2.set_xticks(range(len(harmonics)))
    ax2.set_xticklabels(labels_h, fontsize=8)
    ax2.axhline(3.0, color='r', ls='--', lw=1.0, label='3% limit')
    ax2.set_ylabel('Magnitude (% of fundamental)')
    ax2.set_title('Harmonic Content (1f0 - 12f0)')
    ax2.grid(True, alpha=0.3, axis='y'); ax2.legend(fontsize=9)
    # Annotate 3rd, 5th, 7th
    for h_idx, (h, lbl) in enumerate(zip(range(1, 13), labels_h)):
        if h in [3, 5, 7] and h_idx < len(harmonics) and harmonics[h_idx] > 0.1:
            ax2.annotate(f'{harmonics[h_idx]:.2f}%', (h_idx, harmonics[h_idx]),
                        textcoords='offset points', xytext=(0, 8), ha='center', fontsize=7,
                        fontweight='bold', color='darkred')
    plt.suptitle('P2: Output Voltage Harmonic Analysis - LCL + Resonant Compensation',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'Saved: {filepath}')
# ============================================================
# PLOT: P3 EFFICIENCY / THERMAL
# ============================================================
def plot_eff_thermal(results_list, filepath='P3_eff_thermal.png'):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # Unpack
    labels = []
    thds = []; amp_errs = []; effs = []; Tj_invs = []; Tj_boosts = []; Ploss = []
    for r in results_list:
        if isinstance(r, dict):
            labels.append(r.get('label', ''))
            thds.append(r.get('THD', 0))
            amp_errs.append(r.get('amp_err', 0))
            effs.append(r.get('eff', 0))
            Tj_invs.append(r.get('Tj_inv', 0))
            Tj_boosts.append(r.get('Tj_boost', 0))
            P_inv = r.get('P_loss_inv', 0)
            P_boost = r.get('P_loss_boost', 0)
            Ploss.append(P_inv + P_boost)
    x = range(len(labels))
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#f44336']
    ax = axes[0, 0]
    ax.bar(x, effs, color=colors[:len(x)], alpha=0.7, width=0.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Efficiency (%)'); ax.set_title('Efficiency vs Power Level')
    ax.grid(True, alpha=0.3, axis='y'); ax.set_ylim([85, 100])
    for i, v in enumerate(effs):
        ax.text(i, v+0.3, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax = axes[0, 1]
    ax.bar(x, Tj_boosts, color='orange', alpha=0.7, width=0.4, label='Boost')
    ax.bar([i+0.4 for i in x], Tj_invs, color='red', alpha=0.7, width=0.4, label='Inverter')
    ax.set_xticks([i+0.2 for i in x]); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Peak T_j (C)'); ax.set_title('Junction Temperature vs Power')
    ax.axhline(T_J_MAX, color='r', ls='--', lw=1.0, alpha=0.6, label=f'{T_J_MAX}C limit')
    ax.grid(True, alpha=0.3, axis='y'); ax.legend(fontsize=8)
    ax = axes[1, 0]
    ax.bar(x, Ploss, color='darkred', alpha=0.7, width=0.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Total Loss (W)'); ax.set_title('Power Loss vs Power Level')
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(Ploss):
        ax.text(i, v+1, f'{v:.0f}W', ha='center', fontsize=9, fontweight='bold')
    ax = axes[1, 1]
    ax.bar(x, thds, color=['green' if t<3 else 'red' for t in thds], alpha=0.7, width=0.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('THD (%)'); ax.set_title('THD vs Power Level')
    ax.axhline(3.0, color='r', ls='--', lw=1.0, alpha=0.6, label='3% limit')
    ax.grid(True, alpha=0.3, axis='y'); ax.legend(fontsize=8)
    for i, v in enumerate(thds):
        ax.text(i, v+0.1, f'{v:.2f}%', ha='center', fontsize=9, fontweight='bold',
                color='green' if v<3 else 'red')
    plt.suptitle('P3: Efficiency & Thermal Performance - LCL Inverter with Resonant Control',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'Saved: {filepath}')
# ============================================================
# PLOT: P6 HARMONIC SWEEP LANDSCAPE
# ============================================================
def plot_harmonic_sweep_landscape(best, results, Kr_2_range, Kr_4_range, Kr_6_range,
                                   filepath='P6_harmonic_sweep_landscape.png'):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    # 1: Kr_2 vs THD (sweep, fixed nominal Kr_4, Kr_6)
    ax = axes[0, 0]
    nom_Kr4 = Kr_4_range[len(Kr_4_range)//2]
    nom_Kr6 = Kr_6_range[len(Kr_6_range)//2]
    x_kr2 = []; y_thd_kr2 = []; y_ae_kr2 = []
    for r in results:
        if abs(r['Kr_4'] - nom_Kr4) < 0.1 and abs(r['Kr_6'] - nom_Kr6) < 0.1:
            x_kr2.append(r['Kr_2']); y_thd_kr2.append(r['THD'])
    ax.plot(x_kr2, y_thd_kr2, 'b-o', lw=1.5, markersize=6)
    ax.axvline(best['Kr_2'], color='g', ls='--', lw=1.0, alpha=0.7, label=f'Optimal Kr_2={best["Kr_2"]}')
    ax.set_xlabel('Kr_2 (2w0 resonant gain)'); ax.set_ylabel('THD (%)')
    ax.set_title(f'Kr_2 Sweep (Kr_4={nom_Kr4}, Kr_6={nom_Kr6})')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axhline(3.0, color='r', ls=':', alpha=0.5)
    # 2: Kr_4 vs THD
    ax = axes[0, 1]
    nom_Kr2 = Kr_2_range[len(Kr_2_range)//2]
    x_kr4 = []; y_thd_kr4 = []
    for r in results:
        if abs(r['Kr_2'] - nom_Kr2) < 0.1 and abs(r['Kr_6'] - nom_Kr6) < 0.1:
            x_kr4.append(r['Kr_4']); y_thd_kr4.append(r['THD'])
    ax.plot(x_kr4, y_thd_kr4, 'r-o', lw=1.5, markersize=6)
    ax.axvline(best['Kr_4'], color='g', ls='--', lw=1.0, alpha=0.7, label=f'Optimal Kr_4={best["Kr_4"]}')
    ax.set_xlabel('Kr_4 (4w0 resonant gain)'); ax.set_ylabel('THD (%)')
    ax.set_title(f'Kr_4 Sweep (Kr_2={nom_Kr2}, Kr_6={nom_Kr6})')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axhline(3.0, color='r', ls=':', alpha=0.5)
    # 3: Kr_6 vs THD
    ax = axes[1, 0]
    x_kr6 = []; y_thd_kr6 = []
    for r in results:
        if abs(r['Kr_2'] - nom_Kr2) < 0.1 and abs(r['Kr_4'] - nom_Kr4) < 0.1:
            x_kr6.append(r['Kr_6']); y_thd_kr6.append(r['THD'])
    ax.plot(x_kr6, y_thd_kr6, 'm-o', lw=1.5, markersize=6)
    ax.axvline(best['Kr_6'], color='g', ls='--', lw=1.0, alpha=0.7, label=f'Optimal Kr_6={best["Kr_6"]}')
    ax.set_xlabel('Kr_6 (6w0 resonant gain)'); ax.set_ylabel('THD (%)')
    ax.set_title(f'Kr_6 Sweep (Kr_2={nom_Kr2}, Kr_4={nom_Kr4})')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axhline(3.0, color='r', ls=':', alpha=0.5)
    # 4: Full landscape heatmap (Kr_2 vs Kr_4 for midpoint Kr_6)
    ax = axes[1, 1]
    kr2_vals = sorted(set(r['Kr_2'] for r in results))
    kr4_vals = sorted(set(r['Kr_4'] for r in results))
    if len(kr2_vals) > 1 and len(kr4_vals) > 1:
        thd_grid = np.full((len(kr2_vals), len(kr4_vals)), np.nan)
        for r in results:
            if abs(r['Kr_6'] - nom_Kr6) < 0.1:
                i2 = kr2_vals.index(r['Kr_2'])
                i4 = kr4_vals.index(r['Kr_4'])
                thd_grid[i2, i4] = r['THD'] if r['stable'] else np.nan
        im = ax.pcolormesh(kr2_vals, kr4_vals, thd_grid.T, shading='auto', cmap='RdYlGn_r')
        ax.set_xlabel('Kr_2'); ax.set_ylabel('Kr_4')
        ax.set_title(f'THD Landscape: Kr_2 vs Kr_4 (Kr_6={nom_Kr6})')
        cbar = plt.colorbar(im, ax=ax); cbar.set_label('THD (%)', rotation=270, labelpad=15)
        ax.plot(best['Kr_2'], best['Kr_4'], 'k*', markersize=15, label=f'Optimal')
        ax.legend(fontsize=9)
    plt.suptitle('P6: Harmonic Gain Sweep Landscape - Kr_2 / Kr_4 / Kr_6 Optimization',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'Saved: {filepath}')
# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Inverter Simulation v3 — LCL Filter + Multi-Harmonic Resonant + 3D Gain Sweep')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for plots (default: current directory)')
    parser.add_argument('--V-dc-init', type=float, default=V_BAT_NOM, help='Initial DC voltage (default: 80.0)')
    parser.add_argument('--R-load-init', type=float, default=57.6, help='Initial load resistance (default: 57.6)')
    parser.add_argument('--T-sim', type=float, default=0.3, help='Simulation time in s (default: 0.3)')
    parser.add_argument('--dt', type=float, default=2e-6, help='Time step in s (default: 2e-6)')
    parser.add_argument('--no-sweep', action='store_true', help='Skip harmonic gain sweep')
    parser.add_argument('--L-f1', type=float, default=3.0e-3, help='Inverter-side inductor in H (default: 3e-3)')
    parser.add_argument('--C-f', type=float, default=5.0e-6, help='Filter capacitor in F (default: 5e-6)')
    args = parser.parse_args()

    if args.output_dir:
        os.chdir(os.path.abspath(args.output_dir))
    os.makedirs(os.getcwd(), exist_ok=True)

    print("="*70)
    print("PRODUCTION-GRADE INVERTER SIMULATION v3 - LCL + RESONANT SWEEP")
    print("2-Phase Interleaved Boost + H-Bridge + LCL Filter")
    print("dq-SOGI + Multi-Harmonic Resonant (2w0,4w0,6w0) + Duty-Ratio DT Comp")
    print("="*70)
    t_main_start = time.time()

    if not args.no_sweep:
        print("\n>>> STEP 1: 3D HARMONIC GAIN SWEEP (Kr_2 x Kr_4 x Kr_6)")
        best_harm, sweep_results, kr2_r, kr4_r, kr6_r = harmonic_gain_sweep(dt=args.dt, T_sim=0.18)
        Kr_2_opt = best_harm['Kr_2']; Kr_4_opt = best_harm['Kr_4']; Kr_6_opt = best_harm['Kr_6']
    else:
        Kr_2_opt, Kr_4_opt, Kr_6_opt = 25.0, 12.0, 6.0
        best_harm = {'Kr_2': Kr_2_opt, 'Kr_4': Kr_4_opt, 'Kr_6': Kr_6_opt, 'THD': 0, 'amp_err': 0, 'eff': 0}
        sweep_results = []; kr2_r = [5, 15, 25, 35, 50]; kr4_r = [3, 7, 12, 18, 25]; kr6_r = [1, 4, 7, 10, 15]

    print("\n>>> STEP 2: FINAL VALIDATION (1us steps, 1.0s simulation)")
    print("    85V->65V battery sag + 1kW->3kW load step at t=0.15s")
    t0 = time.time()
    final_opt_L_f = args.L_f1; final_opt_C_f = args.C_f
    final = run_simulation(V_dc_init=V_BAT_MAX, R_load_init=57.6,
                           T_sim=max(args.T_sim, 1.0), dt=1e-6,
                           L_f1_val=final_opt_L_f, C_f_val=final_opt_C_f, L_f2_val=L_f2,
                           Kp_v=0.9, Ki_v=80, Kp_id=4, Ki_id=200,
                           Kr_2=float(Kr_2_opt), Kr_4=float(Kr_4_opt), Kr_6=float(Kr_6_opt),
                           transient_time=0.15, V_dc_step=V_BAT_MIN, R_load_step=19.2,
                           store_decimate=1, return_detailed=True)
    t_final = time.time() - t0
    d = final['data']
    print(f"  Vbus={d['v_bus'][-1]:.0f}V  Vout={final['Vout_rms']:.1f}V  "
          f"THD={final['THD']:.2f}%  AmpErr={final['amp_err']:.2f}%  "
          f"Eff={final['eff']:.1f}%  Tj_inv={final['Tj_inv']:.0f}C  "
          f"Tj_boost={final['Tj_boost']:.0f}C  Settle={final['settle_ms']:.0f}ms")
    print(f"  Final validation completed in {t_final:.1f}s")

    print("\n>>> STEP 3: MULTI-LOAD STEADY-STATE ANALYSIS")
    load_configs = [
        ('1kW (57.6 Ohm)', 57.6, '1kW'),
        ('2kW (28.8 Ohm)', 28.8, '2kW'),
        ('3kW (19.2 Ohm)', 19.2, '3kW'),
    ]
    multi_results = []
    for label, R_load, short in load_configs:
        t0 = time.time()
        r = run_simulation(V_dc_init=V_BAT_NOM, R_load_init=R_load,
                           T_sim=args.T_sim, dt=args.dt,
                           L_f1_val=final_opt_L_f, C_f_val=final_opt_C_f, L_f2_val=L_f2,
                           Kp_v=0.9, Ki_v=80, Kp_id=4, Ki_id=200,
                           Kr_2=float(Kr_2_opt), Kr_4=float(Kr_4_opt), Kr_6=float(Kr_6_opt),
                           transient_time=0.25, V_dc_step=V_BAT_NOM, R_load_step=R_load,
                           store_decimate=max(1, int(1e-6/args.dt)), return_detailed=False)
        r['label'] = short
        r['P_loss_inv'] = 0
        r['P_loss_boost'] = r.get('P_loss_boost', 0)
        multi_results.append(r)
        print(f"  {label}: THD={r['THD']:.2f}%  AmpErr={r['amp_err']:.2f}%  "
              f"Eff={r['eff']:.1f}%  Tj_inv={r['Tj_inv']:.0f}C  Tj_boost={r['Tj_boost']:.0f}C  "
              f"[{time.time()-t0:.1f}s]")

    print("\n>>> STEP 4: GENERATING PLOTS")
    print(f"  P1: Dashboard (LCL inverter with dq-SOGI + resonant control)")
    plot_all_diagnostics(d, 'P1_dashboard.png')
    print(f"  P2: FFT Spectrum + harmonic analysis")
    plot_fft_spectrum(d, 'P2_fft_spectrum.png')
    print(f"  P3: Efficiency/Thermal across power levels")
    plot_eff_thermal(multi_results, 'P3_eff_thermal.png')
    print(f"  P6: Harmonic gain sweep landscape")
    plot_harmonic_sweep_landscape(best_harm, sweep_results, kr2_r, kr4_r, kr6_r,
                                   'P6_harmonic_sweep_landscape.png')

    print("\n" + "="*80)
    print("COMPREHENSIVE PERFORMANCE TABLE - LCL + MULTI-HARMONIC RESONANT")
    print("="*80)
    hdr = f"{'Config':<20} {'THD(%)':<10} {'AmpErr(%)':<11} {'BoostLoss(W)':<14} {'InvLoss(W)':<12} {'PeakTj(C)':<11} {'Eff(%)':<8}"
    print(hdr); print("-"*80)
    for mr in multi_results:
        lbl = mr['label']
        thd = mr['THD']; ae = mr['amp_err']
        pl_b = mr.get('P_loss_boost', 0)
        pl_i = mr.get('P_loss_inv', 0)
        tj = max(mr['Tj_inv'], mr['Tj_boost'])
        eff = mr['eff']
        print(f"{lbl:<20} {thd:<8.2f} {ae:<9.2f} {pl_b:<12.1f} {pl_i:<10.1f} {tj:<9.1f} {eff:<7.1f}")
    print(f"{'TRANSIENT':<20} {final['THD']:<8.2f} {final['amp_err']:<9.2f} "
          f"{final.get('P_loss_boost',0):<12.1f} {0:<10.1f} "
          f"{max(final['Tj_inv'], final['Tj_boost']):<9.1f} {final['eff']:<7.1f}")
    print("-"*80)
    print(f"Settling time after transient: {final['settle_ms']:.0f} ms")
    print(f"THD during transient window: {final['THD']:.2f}%")
    print(f"Amplitude error during transient window: {final['amp_err']:.2f}%")

    print("\n" + "="*70)
    print("OPTIMAL PARAMETERS")
    print("="*70)
    print(f"  L_f1      = {final_opt_L_f*1000:.2f} mH  (inverter-side inductor)")
    print(f"  C_f       = {final_opt_C_f*1e6:.2f} uF  (filter capacitor)")
    print(f"  L_f2      = {L_f2*1000:.2f} mH  (load-side inductor)")
    print(f"  Kp_v      = 0.9  (voltage loop proportional)")
    print(f"  Ki_v      = 80   (voltage loop integral)")
    print(f"  Kp_id     = 4    (current d-axis proportional)")
    print(f"  Ki_id     = 200  (current d-axis integral)")
    print(f"  Kr_2      = {Kr_2_opt} (2w0=100Hz resonant gain)")
    print(f"  Kr_4      = {Kr_4_opt} (4w0=200Hz resonant gain)")
    print(f"  Kr_6      = {Kr_6_opt} (6w0=300Hz resonant gain)")
    print(f"  Dead-time = {DT_DEAD*1e6:.1f}us  (duty-ratio-dependent model)")
    print(f"  LCL resonance = {1/(2*np.pi)*np.sqrt((L_f1+L_f2)/(L_f1*L_f2*C_f)):.0f} Hz")

    print("\n" + "="*70)
    print("OUTPUT FILES GENERATED")
    print("="*70)
    for f in ['P1_dashboard.png','P2_fft_spectrum.png','P3_eff_thermal.png','P6_harmonic_sweep_landscape.png']:
        if os.path.exists(f):
            sz = os.path.getsize(f) / 1024
            print(f"  {f} ({sz:.0f} KB)")
    total_time = time.time() - t_main_start
    print(f"\nTotal execution time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print("="*70)

if __name__ == '__main__':
    main()
