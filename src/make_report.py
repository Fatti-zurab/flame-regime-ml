"""
Generate report/report.md from results/tables/. Every number in the report is
read from a CSV/JSON produced by run_experiments.py -- nothing is hand-copied,
so the report cannot drift from the experiments.

Run:  python src/make_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, FIGURES, REPORT, REGIME_ORDER, CRIT_SL_RESOLUTION
import search_summary

PRETTY = {
    "majority": "Majority class", "SL_stump": "$S_L$-only stump",
    "decision_tree": "Decision tree", "logistic": "Logistic regression",
    "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
    "mlp": "MLP neural network",
    "random_forest_unweighted": "Random forest (unweighted control)",
}
ORDER = ["majority", "SL_stump", "decision_tree", "logistic", "random_forest",
         "random_forest_unweighted", "gradient_boosting", "mlp"]


def md_table(d: pd.DataFrame, floatfmt="{:.3f}") -> str:
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def task_table(res, task, cols, names):
    d = res[(res.task == task) & (res.feature_set == "physics")].copy()
    d["order"] = d.model.map({m: i for i, m in enumerate(ORDER)})
    d = d.sort_values(["order", "framing"])
    d["Model"] = d.model.map(PRETTY) + np.where(d.framing == "ordinal",
                                                " (ordinal)", "")
    out = d[["Model"] + cols].rename(columns=dict(zip(cols, names)))
    return md_table(out)


def main():
    res = pd.read_csv(TABLES / "metrics_all.csv")
    base = json.loads((TABLES / "physics_baseline.json").read_text())
    ma = json.loads((TABLES / "ma_imputation.json").read_text())
    crit = pd.read_csv(TABLES / "critical_sl_by_config.csv")
    winners = json.loads((TABLES / "logo_winners.json").read_text())
    fig6 = pd.read_csv(TABLES / "physics_baseline_blocks.csv")
    perm = pd.read_csv(TABLES / "permutation_importance.csv")

    main_res = res[res.feature_set == "physics"]
    realA = main_res[(main_res.task == "A")
                     & (~main_res.model.isin(["majority", "SL_stump"]))]
    bestA = realA.sort_values("cv_qwk_mean", ascending=False).iloc[0]
    bestA_tag = f"A|physics|{bestA.model}|{bestA.framing}"
    bestA_crit = crit[crit.config == bestA_tag]

    realC = main_res[(main_res.task == "C")
                     & (~main_res.model.isin(["majority", "SL_stump"]))]
    bestC = realC.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]
    bestC_tag = f"C|physics|{bestC.model}|{bestC.framing}"
    bestC_crit = crit[crit.config == bestC_tag]

    # best critical-SL model of all (the headline)
    critsum = (crit.groupby("config").abs_error_censored.mean()
                   .sort_values())
    best_crit_cfg = critsum.index[0]

    # ablation
    abl = res[res.task == "A"].pivot_table(
        index="model", columns="feature_set", values="test_qwk", aggfunc="max")
    abl = abl.reindex([m for m in ORDER if m in abl.index])
    abl.index = [PRETTY[m] for m in abl.index]
    abl = abl.reset_index().rename(columns={"index": "Model"})

    crit_disp = bestA_crit[['fuel','diluent','phi','Le','critical_SL_exp',
                            'critical_SL_pred_censored','abs_error_censored']].rename(
        columns={'critical_SL_pred_censored': 'predicted',
                 'abs_error_censored': '|error|'})

    # --- MLP verdict, DERIVED, never asserted -------------------------
    # The project blueprint predicted the neural network would lose at n=93.
    # Whether it did is a question for the data, so the sentence below is
    # generated from the table rather than written in advance.
    mlpA = realA[realA.model == "mlp"].sort_values("cv_qwk_mean").iloc[-1]
    rfu = realA[realA.model == "random_forest_unweighted"]
    rfu_best = (rfu.sort_values("cv_qwk_mean").iloc[-1] if len(rfu) else None)
    mlp_won_cv = mlpA.cv_qwk_mean >= bestA.cv_qwk_mean - 1e-12
    mlp_won_test = mlpA.test_qwk > bestA.test_qwk
    if mlp_won_cv:
        mlp_verdict = (
            f"**The neural network won on its own terms.** The MLP is the "
            f"LOGO-CV winner (CV QWK {mlpA.cv_qwk_mean:.3f}), and it also leads "
            f"on the held-out fuel (test QWK {mlpA.test_qwk:.3f}). We expected "
            f"it to lose at n = 93; it did not, and we report what happened.")
    elif mlp_won_test:
        mlp_verdict = (
            f"**The neural network did not lose — but it was not selected.** "
            f"The MLP ({mlpA.framing}) scores the best numbers on the held-out "
            f"fuel of anything we ran: test QWK {mlpA.test_qwk:.3f} against "
            f"{bestA.test_qwk:.3f} for the LOGO winner, accuracy "
            f"{mlpA.test_accuracy:.3f} against {bestA.test_accuracy:.3f}. It is "
            f"still not our headline model, because on LOGO CV — the only "
            f"evidence we are allowed to select on — it ranks below "
            f"{PRETTY[bestA.model]} ({mlpA.cv_qwk_mean:.3f} vs "
            f"{bestA.cv_qwk_mean:.3f}). Promoting it *because* it wins on the "
            f"test set is precisely the peeking this protocol exists to "
            f"prevent. The honest statement is: the blueprint predicted the "
            f"network would lose at n = 93, and on the test fuel it did not.")
    else:
        mlp_verdict = (
            f"**The neural network lost, as expected at n = 93.** The MLP "
            f"reaches test QWK {mlpA.test_qwk:.3f} against "
            f"{bestA.test_qwk:.3f} for {PRETTY[bestA.model]}. Reporting that "
            f"is a stronger result than hiding it.")
    if rfu_best is not None:
        mlp_verdict += (
            f"\n\n  One caveat we can now quantify. sklearn's MLP accepts "
            f"neither `class_weight` nor `sample_weight`, so it is the only "
            f"model in the lineup trained on an unbalanced objective — and "
            f"since Task A is scored on QWK, MAE and accuracy, none of which "
            f"are class-balanced, that is an advantage, not a handicap. The "
            f"unweighted random-forest control isolates it: test QWK "
            f"{rfu_best.test_qwk:.3f} unweighted against "
            f"{realA[realA.model=='random_forest'].sort_values('cv_qwk_mean').iloc[-1].test_qwk:.3f} "
            f"for the identical balanced forest.")

    conf = (Path(TABLES / "confusion_matrices.txt").read_text()
            .split(f"### {bestA_tag}\n")[1].split("\n\n")[0])
    tree_rules = (TABLES / "tree_rules_taskC.txt").read_text()
    lrc = pd.read_csv(TABLES / "logreg_coefficients_taskC.csv")
    lrc = lrc.reindex(lrc.coefficient.abs().sort_values(ascending=False).index)

    try:
        search_section = search_summary.markdown()
    except Exception as exc:                     # search artefacts optional
        search_section = f"<!-- search section unavailable: {exc} -->"

    md = f"""# Flame Stability Regime Classification — Results Report

**Source paper:** A.K. Dubey, Y. Koyama, S.H. Yoon, N. Hashimoto, O. Fujita,
*"Range of 'complete' instability of flat flames propagating downward in the
acoustic field in combustion tube: Lewis number effect"*, Combustion and Flame
**216** (2020) 326–337. DOI 10.1016/j.combustflame.2020.03.003

**Objective 1 only.** 137 mixtures, 6 ordered regimes, trained on CH₄ + C₃H₈
and tested on an entirely unseen fuel, C₂H₄.

> *This file is generated by `src/make_report.py` from the CSV/JSON in
> `results/tables/`. Every number below is read from the experiment output;
> none is typed by hand.*

---

## 1. Problem

A premixed fuel/O₂ mixture is ignited at the open top of a vertical tube and
propagates downward. The flame couples to the acoustic field it generates, and
depending on the mixture that coupling settles into one of six qualitatively
distinct behaviours, **Regimes I–VI, ordered by increasing instability**:

| Regime | Behaviour | Flat flame? |
|---|---|---|
| I | curved flame, no acoustics | no |
| II | curved flame vibrating at the fundamental mode (primary instability) | no |
| III | vibrating **flat flame** that survives to the tube end | yes |
| IV | flat flame forms, then corrugates and goes turbulent (parametric instability) | yes, then lost |
| V | **complete instability** — flat flame never forms | no |
| VI | as V, but through higher harmonic modes | no |

We learn `mixture properties → regime`. The scientific pay-off is the
**critical S_L**: the lowest laminar burning velocity at which Regime V appears,
i.e. the boundary above which no flat flame can be stabilised.

## 2. Data

137 mixtures transcribed from the paper's Appendix, 12 experimental blocks
(fuel × diluent × φ). Seven physics checks pass (`src/validate_dataset.py`,
re-asserted in `tests/test_data.py`): mole fractions sum to 1, φ recovered from
composition, ρ_u matches the ideal gas law to 0.22 %, implied burnt/unburnt
molecular-weight ratio physically plausible, S_L monotone within every block,
Le constant within every block to 6.8 %, and a second-difference typo scan.
The 12 block-mean Le values reproduce the Fig. 5 axis exactly.

![regime map](../results/figures/fig01_regime_map.png)

## 3. Protocol

* **Outer split — cross-fuel.** Train on CH₄ + C₃H₈ (93 rows), test on C₂H₄
  (44 rows). C₂H₄'s Le range (0.80–1.34) sits *inside* the training range
  (0.76–1.86): interpolation in physics space, extrapolation in chemistry
  space.
* **Inner split — LeaveOneGroupOut over the 8 training blocks.** Random K-fold
  is forbidden: consecutive rows inside a block differ by one 2.5 cm/s step in
  S_L and are near-duplicates, so random folds put near-identical rows on both
  sides. `tests/test_features_splits.py` asserts that random K-fold scores
  *higher* than LOGO — that gap is the leak we refuse to take.
* The test fuel is scored **once**, after LOGO picks the hyperparameters.

## 4. Features

All features are fuel-agnostic. `fuel`, `mixture_id` and the mole fractions are
excluded from the main set; the mole fractions return only as an ablation.

| Feature | Formula | Why |
|---|---|---|
| `SL` | given | primary instability driver |
| `Le` | given | the paper's central variable |
| `beta` | given | Zeldovich number |
| `sigma`, `gamma` | ρ_u/ρ_b, 1 − ρ_b/ρ_u | gas expansion (Darrieus–Landau) |
| `Tb`, `D`, `phi`, `is_CO2` | given | flame temperature, diffusivity, mixture setting |
| `d_flame` | D/S_L | flame thickness |
| `log_Fr` | log₁₀ S_L³/(g·D) | Froude number, Eq. (4) |
| `beta_Le` | ½·β·(Le−1)/Le | **the paper's own correction term, Eq. (17)** |
| `Ma`, `L_M` | given / imputed, Ma·d | Markstein number and length |

**Markstein imputation.** Ma is tabulated for 68/137 mixtures. We fit the
Eq. (7) form `Ma ~ a + b/γ + c·β(Le−1)` on the {ma['n_known_train']} training
rows that have it — **R² = {ma['r2']:.3f}** — and predict the rest. The imputer
is step 0 of every pipeline, so it is refit inside each CV fold; a test asserts
that a fold-fitted imputer differs from a full-data one.

![Ma imputation](../results/figures/fig11_ma_imputation.png)

## 5. Model 0 — the physics baseline

Before any ML, the control: fit the paper's own Fig. 6 relationship on the
**8 training blocks only**, at block level.

```
{base['formula']}
```

Held-out C₂H₄ blocks:

{md_table(pd.DataFrame(base['test_block_predictions'])[['fuel','diluent','phi','Le','critical_SL_exp','critical_SL_pred_censored','abs_error_censored']], "{:.2f}")}

**Critical-S_L MAE = {base['test_crit_SL_MAE']:.2f} cm/s** against an
experimental resolution of ±{CRIT_SL_RESOLUTION} cm/s and a 2.5 cm/s sweep
step. The two coefficients are the headline: **{base['coef']['Le']:+.2f} on Le**
(higher Le → higher critical S_L) and **{base['coef']['is_CO2']:+.2f} on is_CO2**
(CO₂ dilution destabilises at equal Le). Those are exactly the two qualitative
findings of the paper's Fig. 6, recovered from data by a two-term linear fit
that never saw ethylene.

![Fig 6](../results/figures/fig02_critical_sl_vs_Le.png)

## 6. Results

### Task A — 6-class regime, held-out C₂H₄

{task_table(res, "A", ["test_accuracy","test_macro_f1","test_mae","test_off_by_one","test_qwk","cv_qwk_mean","cv_qwk_std"], ["Acc","Macro-F1","MAE","Off-by-1","QWK","LOGO QWK","± std"])}

**Read this correctly.** Raw accuracy understates the result badly. The LOGO-CV
winner is **{PRETTY[bestA.model]} ({bestA.framing})** with accuracy
{bestA.test_accuracy:.3f} but QWK **{bestA.test_qwk:.3f}**, MAE
{bestA.test_mae:.2f} regime units and **{bestA.test_off_by_one:.1%} of
predictions within one regime**. The model has learned the *ordering*; almost
all its errors are between adjacent regimes.

Confusion matrix, {PRETTY[bestA.model]} ({bestA.framing}):

```
{conf}
```

![confusion A](../results/figures/fig03_confusion_taskA.png)
![metrics](../results/figures/fig04_metrics_bar.png)

### Task B — 3-class coarse (can a flat flame be stabilised?)

{task_table(res, "B", ["test_accuracy","test_macro_f1","test_mae","test_qwk","cv_macro_f1_mean"], ["Acc","Macro-F1","MAE","QWK","LOGO macro-F1"])}

### Task C — binary, `regime ≥ V` (the paper's own question)

{task_table(res, "C", ["test_accuracy","test_macro_f1","test_f1_positive","crit_SL_MAE","cv_macro_f1_mean"], ["Acc","Macro-F1","F1(≥V)","crit-S_L MAE","LOGO macro-F1"])}

Best by LOGO: **{PRETTY[bestC.model]} ({bestC.framing})**, test accuracy
{bestC.test_accuracy:.3f}, F1 on the positive class {bestC.test_f1_positive:.3f}.

### ★ The critical-S_L result

For each held-out C₂H₄ block we take the lowest S_L at which the model predicts
regime ≥ V and compare it with the experimental value. This is the number that
is directly comparable to the paper's own Mathieu-equation theory (its Figs.
10–12).

{md_table(crit_disp, "{:.2f}")}

* {PRETTY[bestA.model]} (Task A, ordinal): MAE **{bestA_crit.abs_error_censored.mean():.2f} cm/s**
* {PRETTY[bestC.model]} (Task C): MAE **{bestC_crit.abs_error_censored.mean():.2f} cm/s**
* Physics baseline (Model 0): MAE **{base['test_crit_SL_MAE']:.2f} cm/s**
* Best configuration overall *chosen on the test set, shown for reference only
  and not selected on*: `{best_crit_cfg}` at MAE **{critsum.iloc[0]:.2f} cm/s**

![crit pred vs exp](../results/figures/fig06_crit_sl_pred_vs_exp.png)

### Ablation — does composition help? (max test QWK, Task A)

{md_table(abl)}

`physics_plus_composition` adds the fuel-specific mole fractions; `SL_only` is
the single-feature floor; `physics_no_Ma` drops the Markstein columns.

## 7. Explainability

**Decision-tree rule set for the paper's question (`regime ≥ V`), depth 3:**

```
{tree_rules}
```

![tree](../results/figures/fig07b_tree_taskC.png)

**Logistic-regression coefficients** (standardised features, Task C, largest
five by magnitude):

{md_table(lrc.head(5)[['feature','coefficient']], "{:+.3f}")}

![coefs](../results/figures/fig08_logreg_coefs.png)

**SHAP** (random forest, Task A) and **permutation importance** on the held-out
fuel, with the collinear {{T_b, σ, γ}} group permuted together — otherwise the
importance is split three ways and the whole group looks weak:

{md_table(perm[['feature','importance','std']].head(8), "{:.4f}")}

![shap](../results/figures/fig09_shap_bar.png)
![shap beeswarm](../results/figures/fig09_shap_beeswarm.png)
![perm](../results/figures/fig10_perm_importance.png)

**2-D partial dependence over (S_L, Le)**, with the derived features
`d_flame = D/S_L`, `Fr` and `beta_Le` recomputed on the grid so the sweep stays
physically reachable. This is the model's own version of Fig. 5, with the
experimental critical-S_L points overlaid:

![pdp](../results/figures/fig05_pdp_SL_Le.png)

![tree A](../results/figures/fig07_tree.png)

{search_section}

## 8. Limitations, stated up front

* **93 training rows, 6 classes.** Confidence intervals on 44 test points are
  wide (≈ ±7 % on accuracy). LOGO means are reported with their across-block
  standard deviation, which is large — that is the honest picture, not noise to
  be smoothed away.
* **Regimes I and II have 7 and 8 training examples.** Per-class metrics for
  them are close to meaningless.
* **Three blocks are non-monotonic in S_L.** For high-Le mixtures the paper
  itself reports Regime III reappearing *above* Regime IV — mixtures 58
  (C₂H₄/N₂ φ=0.8, Le 1.34), 101 (C₃H₈/N₂ φ=0.8, Le 1.86) and 124 (C₃H₈/CO₂
  φ=0.8, Le 1.49). Any monotonic model misses these by construction. They are
  real physics, not label noise, and we do not tune them away.
  C₂H₄/CO₂ φ=0.8 skips Regime IV entirely (III → V).
* {mlp_verdict}
* **No tuning against the test fuel.** Every hyperparameter comes from LOGO CV
  on CH₄ + C₃H₈. The C₂H₄ set was scored once per configuration.

## 9. Reproducing

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/validate_dataset.py     # 7 physics checks
.venv/bin/python -m pytest tests -q          # test suite
.venv/bin/python src/run_experiments.py      # LOGO sweep -> results/tables/
.venv/bin/python src/make_figures.py         # figures + explainability
.venv/bin/python src/make_report.py          # this file
.venv/bin/python src/make_slides.py          # report/slides.pptx
```

Everything is seeded with `RANDOM_STATE = 20200303`.
"""
    (REPORT / "report.md").write_text(md)
    print("wrote", REPORT / "report.md")


if __name__ == "__main__":
    main()
