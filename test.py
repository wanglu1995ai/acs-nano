# clean_pk_model.py
# Clean 7-compartment PK model (no membrane-related terms/functions)
# Units: time in minutes, concentration in μM (unless noted)

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# =========================
# 0) Simulation settings
# =========================
T_END_MIN = 720.0            # simulate 12 h (in minutes)
DT = 0.1                     # integration step (min)
SAVE_CSV = True
CSV_PATH = "pk_output_clean.csv"
PLOT_PNG = "urine_reporter_clean.png"

# =========================
# 1) Model parameters (EDIT HERE)
# =========================
# Initial dose (plasma NP concentration at t=0), μM
DOSE_uM = 4

# Targeting (fractional partition weighting, constant)
# If there is no tumor in your experiment, set B_TUMOR=0, B_LIVER=1
B_TUMOR = 0.597              # example: use a fixed measured value
B_LIVER = 1.0 - B_TUMOR

# Clearing rates (per minute)
L_NP_LIVER_CLEAR = 0.0144   # liver clearance of NP (1/min)
L_R_KIDNEY_CLEAR = 0.108     # kidney clearance of reporter (1/min)

# Urine parameters
A_URINE = 1.6/24/60          # urine generation rate (mL/min)
V_URINE0 = 0.2               # initial urine volume (mL)

# Transport rates (1/min)
K_NP_TUMOR = 5e-03           # blood <-> tumor (NP)
K_R_TUMOR  = 0.1             # tumor -> blood (reporter)
K_NP_LIVER = 1e-03           # blood <-> liver (NP)
K_R_LIVER  = 0.1             # liver -> blood (reporter)

# Enzyme kinetics (Michaelis–Menten) — SE3 set by default
# Tumor
KCAT_TUMOR = 0.166* 60e-3   # min^-1   (converted from 2.267 s^-1)
KM_TUMOR   = 0.04741          # μM
E_TUMOR    = 5.0             # relative enzyme content

# Liver
KCAT_LIVER = 0.03698 * 60e-3   # min^-1
KM_LIVER   = 0.1180           # μM
E_LIVER    = 50.0            # relative enzyme content

# Plasma nonspecific enzymes (fitted)
KCAT_PLASMA = KCAT_LIVER/28.0
KM_PLASMA   = KM_LIVER*12.0
E_PLASMA    = 10.0

# Optional switches to match variants in your paper
USE_LIVER_TRANSPORT = True   # set False to prohibit blood<->liver transport (no hepatic absorption)
USE_LIVER_ENZYME    = True   # set False to disable hepatic enzyme cleavage
USE_PLASMA_ENZYME   = True   # set False to disable plasma nonspecific cleavage

# If disabled, zero-out corresponding params
if not USE_LIVER_TRANSPORT:
    K_NP_LIVER = 0.0
    K_R_LIVER  = 0.0
    B_LIVER    = 0.0
    B_TUMOR    = 1.0 - B_LIVER
if not USE_LIVER_ENZYME:
    KCAT_LIVER = 0.0
    E_LIVER    = 0.0
if not USE_PLASMA_ENZYME:
    KCAT_PLASMA = 0.0
    E_PLASMA    = 0.0

# =========================
# 2) ODE system (Equations S1–S7)
# y = [NP_plasma, NP_tumor, NP_liver, R_tumor, R_liver, R_plasma, R_urine]
# =========================
def mm_rate(kcat, E, S, Km):
    return (kcat*E*S)/(Km + S) if (Km + S) > 0 else 0.0

def rhs(t, y):
    C_NP_plasma, C_NP_tumor, C_NP_liver, C_R_tumor, C_R_liver, C_R_plasma, C_R_urine = y

    v_plasma = mm_rate(KCAT_PLASMA, E_PLASMA, C_NP_plasma, KM_PLASMA)
    v_tumor  = mm_rate(KCAT_TUMOR,  E_TUMOR,  C_NP_tumor,  KM_TUMOR)
    v_liver  = mm_rate(KCAT_LIVER,  E_LIVER,  C_NP_liver,  KM_LIVER)

    # S1: NP in plasma
    dC_NP_plasma = (
        - L_NP_LIVER_CLEAR*C_NP_plasma
        - K_NP_TUMOR*B_TUMOR*(C_NP_plasma - C_NP_tumor)
        - K_NP_LIVER*B_LIVER*(C_NP_plasma - C_NP_liver)
        - v_plasma
    )
    # S2: NP in tumor
    dC_NP_tumor = K_NP_TUMOR*B_TUMOR*(C_NP_plasma - C_NP_tumor) - v_tumor
    # S3: NP in liver
    dC_NP_liver = K_NP_LIVER*B_LIVER*(C_NP_plasma - C_NP_liver) - v_liver

    # S4: Reporter in tumor
    dC_R_tumor = v_tumor - K_R_TUMOR*(C_R_tumor - C_R_plasma)
    # S5: Reporter in liver
    dC_R_liver = v_liver - K_R_LIVER*(C_R_liver - C_R_plasma)
    # S6: Reporter in plasma
    dC_R_plasma = (
        K_R_TUMOR*(C_R_tumor - C_R_plasma)
        + K_R_LIVER*(C_R_liver - C_R_plasma)
        - L_R_KIDNEY_CLEAR*C_R_plasma
        + v_plasma
    )
    # S7: Reporter in urine
    dC_R_urine = L_R_KIDNEY_CLEAR*C_R_plasma - (A_URINE/V_URINE0)*C_R_urine

    return np.array([
        dC_NP_plasma, dC_NP_tumor, dC_NP_liver,
        dC_R_tumor,   dC_R_liver,  dC_R_plasma, dC_R_urine
    ], dtype=float)

# =========================
# 3) Integrate (RK4)
# =========================
t = np.arange(0.0, T_END_MIN + DT, DT)
Y = np.zeros((t.size, 7), dtype=float)
Y[0] = np.array([DOSE_uM, 0, 0, 0, 0, 0, 0], dtype=float)

for i in range(1, t.size):
    y = Y[i-1]
    k1 = rhs(t[i-1], y)
    k2 = rhs(t[i-1] + DT/2, y + DT*k1/2)
    k3 = rhs(t[i-1] + DT/2, y + DT*k2/2)
    k4 = rhs(t[i-1] + DT,   y + DT*k3)
    Y[i] = y + (DT/6)*(k1 + 2*k2 + 2*k3 + k4)

# =========================
# 4) Output & plotting (urine reporter)
# =========================
time_h = t/60.0
urine = Y[:, 6]

plt.figure(figsize=(7,4))
plt.plot(time_h, urine, lw=2)
plt.xlabel("Time (h)")
plt.ylabel("Reporter in urine (μM)")
plt.title("Urine reporter vs time — CLEAN model (no membrane terms)")
plt.tight_layout()
plt.savefig(PLOT_PNG, dpi=150)
# plt.show()  # 打印稿可注释；交互时可打开

if SAVE_CSV:
    cols = ["C_NP_plasma","C_NP_tumor","C_NP_liver",
            "C_R_tumor","C_R_liver","C_R_plasma","C_R_urine"]
    df = pd.DataFrame(Y, columns=cols)
    df.insert(0, "time_min", t)
    df.insert(1, "time_h", time_h)
    df.to_csv(CSV_PATH, index=False)
