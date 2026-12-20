# Data provenance

`flame_regimes_dataset.csv` — 137 rows × 18 columns.

**Source.** Transcribed by hand from the Appendix table of

> A.K. Dubey, Y. Koyama, S.H. Yoon, N. Hashimoto, O. Fujita,
> *"Range of 'complete' instability of flat flames propagating downward in the
> acoustic field in combustion tube: Lewis number effect"*,
> Combustion and Flame **216** (2020) 326–337.
> DOI [10.1016/j.combustflame.2020.03.003](https://doi.org/10.1016/j.combustflame.2020.03.003)

There is no separate machine-readable dataset; the paper's Appendix table *is*
the dataset. The other CSV that circulated in the group is for Objective 2
(ignition delay) and is not used here.

**Two corrections applied during transcription.** The paper's continuation-page
table headers are wrong:

* mixtures 44–50 are headed `CH4 O2 N2` but are actually CH₄/O₂/**CO₂**;
* mixtures 115–119 are headed `CH4 O2 N2` but are actually **C₃H₈**/O₂/N₂.

Both are corrected in the CSV. They were found by the physics checks below —
the mis-headed rows fail the ideal-gas density check under the printed header
and pass under the corrected one.

## Schema

| Column | Meaning |
|---|---|
| `mixture_id` | 1–137, the paper's row number — identifier only, never a feature |
| `fuel` | CH4 / C2H4 / C3H8 — the split key, never a feature |
| `diluent` | N2 / CO2 |
| `phi` | equivalence ratio, 0.8 or 1.2 |
| `X_fuel`, `X_O2`, `X_dil` | mole fractions — ablation only (fuel-specific scale) |
| `D_cm2_s` | thermal diffusivity of the unburnt mixture, cm²/s |
| `SL_cm_s` | laminar burning velocity, cm/s |
| `Tb_K` | adiabatic flame temperature, K |
| `rho_u_g_cm3`, `rho_b_g_cm3` | unburnt / burnt density, g/cm³ |
| `Le` | Lewis number |
| `regime` | I–VI — **the target** |
| `Ma` | Markstein number — 68/137 present |
| `beta` | Zeldovich number |
| `regime_idx` | 1–6, the ordinal encoding of `regime` |
| `split` | TRAIN (CH₄, C₃H₈) / TEST (C₂H₄) |

## Validation log

`python src/validate_dataset.py` — all seven checks pass:

1. mole fractions sum to 1 — max deviation 0.0010
2. φ recovered from composition matches the stated φ — max deviation 0.022
3. ρ_u matches the ideal gas law at 298 K / 1 atm — max error 0.22 %
4. implied burnt/unburnt molecular-weight ratio physically plausible
   (0.859–1.002; the dip below 1 is genuine rich-mixture CO/H₂ formation)
5. S_L strictly increasing within every block
6. Le near-constant within every block — max spread 6.8 %
7. regime labels all in I–VI, plus a second-difference smoothness scan for
   single-digit typos

Independent cross-checks: the 12 block-mean Le values reproduce the Fig. 5 axis
(0.96, 1.11, 0.76, 0.89, 1.34, 1.06, 1.05, 0.80, 1.86, 1.03, 1.49, 0.78)
exactly, and the extracted critical S_L for lean C₃H₈/O₂/N₂ is 40.0 cm/s against
the paper's stated 38.75 ± 1.25 cm/s.

The same checks are re-asserted as unit tests in `tests/test_data.py`, so a
future edit to the CSV cannot silently break them.

**The file is frozen.** `validate_dataset.py` never writes to it.
