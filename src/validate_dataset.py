"""
Physics consistency checks for flame_regimes_dataset.csv
(transcribed from the Appendix of Dubey et al., Combustion and Flame 216 (2020) 326-337)

Any transcription typo in the mole fractions, Tb or densities will break one of
these checks, so run this before you trust the CSV.
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "flame_regimes_dataset.csv"
df = pd.read_csv(DATA)
print(f"Rows: {len(df)}  (expected 137)")
print()

MW = {"CH4": 16.043, "C2H4": 28.054, "C3H8": 44.097,
      "O2": 31.999, "N2": 28.014, "CO2": 44.009}
# stoichiometric fuel/O2 mole ratio
STOICH = {"CH4": 1/2, "C2H4": 1/3, "C3H8": 1/5}
R, P, Tu, g = 8.314462, 101325.0, 298.0, 980.0

fails = 0

# --- Check 1: mole fractions sum to 1 (within rounding of 3 decimals) ---
s = df.X_fuel + df.X_O2 + df.X_dil
bad = df[np.abs(s - 1.0) > 0.0025]
print(f"[1] mole fractions sum to 1 .......... {'PASS' if len(bad)==0 else 'FAIL'}"
      f"  (max dev {np.abs(s-1).max():.4f})")
if len(bad): fails += 1; print(bad[["mixture_id","X_fuel","X_O2","X_dil"]])

# --- Check 2: equivalence ratio consistent with composition ---
phi_calc = (df.X_fuel / df.X_O2) / df.fuel.map(STOICH)
err = np.abs(phi_calc - df.phi)
bad = df[err > 0.035]
print(f"[2] phi = (F/O2)/(F/O2)_st ........... {'PASS' if len(bad)==0 else 'FAIL'}"
      f"  (max dev {err.max():.4f})")
if len(bad): fails += 1; print(bad[["mixture_id","fuel","phi"]].assign(phi_calc=phi_calc[bad.index]))

# --- Check 3: unburnt density from ideal gas law at 298 K, 1 atm ---
mw_mix = (df.X_fuel * df.fuel.map(MW) + df.X_O2 * MW["O2"]
          + df.X_dil * df.diluent.map(MW))
rho_calc = P * (mw_mix / 1000.0) / (R * Tu) / 1000.0   # g/cm^3
rel = np.abs(rho_calc - df.rho_u_g_cm3) / df.rho_u_g_cm3
bad = df[rel > 0.02]
print(f"[3] rho_u matches ideal gas law ...... {'PASS' if len(bad)==0 else 'FAIL'}"
      f"  (max rel dev {rel.max()*100:.2f}%)")
if len(bad): fails += 1; print(bad[["mixture_id","rho_u_g_cm3"]].assign(rho_calc=rho_calc[bad.index]))

# --- Check 4: (rho_b/rho_u)/(Tu/Tb) == MW_b/MW_u, must be physically plausible ---
# At constant pressure rho_b/rho_u = (Tu/Tb)*(MW_b/MW_u). Rich mixtures make CO/H2,
# so MW_b < MW_u; the ratio should sit in a narrow plausible band, never above ~1.03.
mw_ratio = (df.rho_b_g_cm3 / df.rho_u_g_cm3) / (Tu / df.Tb_K)
bad = df[(mw_ratio < 0.80) | (mw_ratio > 1.03)]
print(f"[4] implied MW_b/MW_u plausible ...... {'PASS' if len(bad)==0 else 'FAIL'}"
      f"  (range {mw_ratio.min():.3f}-{mw_ratio.max():.3f})")
if len(bad): fails += 1; print(bad[["mixture_id","Tb_K","rho_u_g_cm3","rho_b_g_cm3"]]
                                 .assign(mw_ratio=mw_ratio[bad.index]))

# --- Check 4b: every numeric column must be SMOOTH in SL within a block ---
# A single-digit transcription typo shows up as a spike in the 2nd difference.
print("[4b] smoothness (typo detector):")
# A single-digit transcription typo shows up as a spike in the second
# DIVIDED difference. Divided differences are used rather than plain second
# differences because the SL sweep is not evenly spaced (e.g. the CH4/N2
# phi=1.2 block steps 35.00, 35.25, 37.50, 55.00), and a plain second
# difference reads uneven spacing as curvature.
n_spikes = 0
for col in ["X_fuel","X_O2","X_dil","D_cm2_s","Tb_K","rho_u_g_cm3","rho_b_g_cm3","Le","beta"]:
    for k, gg in df.groupby(["fuel","diluent","phi"]):
        gg = gg.sort_values("SL_cm_s")
        v = gg[col].to_numpy(dtype=float)
        x = gg.SL_cm_s.to_numpy(dtype=float)
        if len(v) < 4:
            continue
        slope = np.diff(v) / np.diff(x)                 # first divided difference
        curv = np.abs(np.diff(slope) / (x[2:] - x[:-2]))  # second divided difference
        scale = np.median(np.abs(slope)) / np.median(np.diff(x)) + 1e-15
        # The Appendix prints a fixed number of decimals, so a near-constant
        # column varies only at its rounding quantum; require the spike to
        # exceed that resolution as well as the local scale.
        d1 = np.abs(np.diff(v))
        quantum = d1[d1 > 0].min() if (d1 > 0).any() else 0.0
        # The rounding floor must use the LOCAL spacing: where the sweep steps
        # only 0.25 cm/s, one rounding unit already looks like large curvature.
        dx = np.diff(x)
        quantum_curv = 2 * quantum / (dx[:-1] * dx[1:])
        for i, c in enumerate(curv):
            if c > 8 * scale and c > quantum_curv[i] and c > 1e-12:
                print(f"     spike: {col} block={k} mixture_id="
                      f"{gg.mixture_id.iloc[i+1]} value={v[i+1]}")
                n_spikes += 1
print(f"     {'no spikes found' if n_spikes==0 else f'{n_spikes} spike(s) - inspect manually'}")

# --- Check 5: within each (fuel, diluent, phi) block, SL strictly increasing ---
blocks = df.groupby(["fuel", "diluent", "phi"])
nonmono = [k for k, gg in blocks if not gg.SL_cm_s.is_monotonic_increasing]
print(f"[5] SL increasing within each block .. {'PASS' if not nonmono else 'FAIL'} {nonmono}")
if nonmono: fails += 1

# --- Check 6: Le roughly constant within a block (varies <10%) ---
spread = blocks.Le.agg(lambda x: (x.max()-x.min())/x.mean())
print(f"[6] Le ~constant within block ........ {'PASS' if spread.max()<0.10 else 'FAIL'}"
      f"  (max spread {spread.max()*100:.1f}%)")
if spread.max() >= 0.10: fails += 1

# --- Check 7: regime labels valid ---
valid = {"I","II","III","IV","V","VI"}
print(f"[7] regime labels in I..VI ........... {'PASS' if set(df.regime)<=valid else 'FAIL'}")

print("\n" + "="*70)
print(f"{'ALL PHYSICS CHECKS PASSED' if fails==0 else f'{fails} CHECK(S) FAILED'}")
print("="*70)

# ---------------- Descriptive summary ----------------
order = ["I","II","III","IV","V","VI"]
df["regime_idx"] = df.regime.map({r: i+1 for i, r in enumerate(order)})
df["split"] = np.where(df.fuel == "C2H4", "TEST", "TRAIN")

print("\nClass distribution (rows):")
tab = pd.crosstab(df.regime, df.split).reindex(order).fillna(0).astype(int)
tab["TOTAL"] = tab.sum(axis=1)
print(tab.to_string())
print(f"\nTRAIN (CH4+C3H8) = {(df.split=='TRAIN').sum()}   TEST (C2H4) = {(df.split=='TEST').sum()}")

print("\nBlocks (12 experimental series):")
summ = (df.groupby(["fuel","diluent","phi"])
          .agg(n=("SL_cm_s","size"), Le=("Le","mean"),
               SL_min=("SL_cm_s","min"), SL_max=("SL_cm_s","max"),
               regimes=("regime", lambda x: "".join(
                   f"{r}({c}) " for r, c in x.value_counts().reindex(order).dropna().items())))
          .round(3))
print(summ.to_string())

print("\nExperimental critical SL (lowest SL where regime V appears) per block:")
crit = (df[df.regime_idx >= 5].groupby(["fuel","diluent","phi"])
          .agg(critical_SL=("SL_cm_s","min")))
crit["Le"] = df.groupby(["fuel","diluent","phi"]).Le.mean().round(2)
crit["split"] = np.where(crit.index.get_level_values("fuel")=="C2H4","TEST","TRAIN")
print(crit.to_string())

print("\nNon-monotonic blocks (regime index goes DOWN as SL rises) - the hard rows:")
for k, gg in df.groupby(["fuel","diluent","phi"]):
    gg = gg.sort_values("SL_cm_s")
    d = gg.regime_idx.diff()
    if (d < 0).any():
        ids = gg.loc[d < 0, "mixture_id"].tolist()
        print(f"  {k}: mixtures {ids}  seq={'-'.join(gg.regime)}")

print("\nMarkstein number Ma availability:")
print(f"  present {df.Ma.notna().sum()} / {len(df)}  ({df.Ma.notna().mean()*100:.0f}%)")

# NOTE: the dataset file is frozen; this script never writes to it.
