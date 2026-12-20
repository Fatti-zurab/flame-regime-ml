# Flame Stability Regime Classification

Predicting which of six **ordered** flame–acoustic instability regimes a premixed
mixture will exhibit in a combustion tube — and doing it for **a fuel the model
has never seen**.

> **Source paper.** A.K. Dubey, Y. Koyama, S.H. Yoon, N. Hashimoto, O. Fujita,
> *"Range of 'complete' instability of flat flames propagating downward in the
> acoustic field in combustion tube: Lewis number effect"*, Combustion and Flame
> **216** (2020) 326–337. DOI [10.1016/j.combustflame.2020.03.003](https://doi.org/10.1016/j.combustflame.2020.03.003)

**Scope:** Objective 1 only (regime classification). Objective 2 (ignition-delay
regression) is deliberately untouched.

---

## 1. Read this first — the result in one page

Ignite a premixed fuel/O₂ mixture at the open top of a vertical tube and let the
flame propagate downward. It couples with the sound field its own combustion
generates, and settles into one of six behaviours ordered by increasing
instability (I → VI). We learn `mixture physics → regime`, training on **CH₄ and
C₃H₈ (93 mixtures)** and testing on **C₂H₄ (44 mixtures)**, a fuel absent from
training.

**Four findings, in order of importance:**

**① The paper's central law is recovered from data, and it extrapolates across
chemistry.** Fitting only the 8 training blocks:

```
critical_S_L = 21.30 + 10.04·Le − 12.99·is_CO₂     (in-sample R² = 0.855, 8 blocks)
```

On the held-out ethylene blocks this predicts the critical S_L to **1.88 cm/s** —
inside the experiment's own 2.5 cm/s sweep step, near its ±1.25 cm/s resolution.
The two coefficients *are* the paper's Fig. 6: higher Lewis number needs a higher
burning velocity before a flat flame can no longer be stabilised, and CO₂
dilution destabilises at equal Le. The paper shows this qualitatively; here it is
quantitative and shown to transfer to a fuel it never saw.

**② Cross-fuel transfer works.** On the unseen fuel: **93.2 %** accuracy on the
paper's own binary question (*is the mixture past its critical S_L?*) against a
61.4 % majority floor and 75.0 % for an S_L-only stump. On all six regimes,
QWK **0.825** with **90.9 % of predictions within one regime** — the model
learned the *ordering*, which a critical-S_L formula cannot express at all.

**③ Machine learning did not beat the two-line physics formula.** On both
metrics where they are comparable, the 3-parameter fit ties or wins:

| | Physics rule | Best ML |
|---|---|---|
| critical-S_L MAE | 1.88 cm/s | 1.88 cm/s |
| Task C accuracy | 93.2 % | 93.2 % |
| Task C F1 (≥V) | **0.914** | 0.909 |

The blueprint set this up as the control question. The honest answer is *no* —
ML's contribution here is **breadth** (six ordered regimes) rather than accuracy
on the binary question.

**④ We measured *why*, and it is the sample size.** 768 further configurations
were searched (§6). Configurations that won on cross-validation **lost** on the
held-out fuel, twice. At n = 93 across 8 blocks, cross-validation correlates with
held-out performance at only ρ = +0.26 and its *argmax* is not informative. The
binding constraint is data, not model choice. **Spend the next effort on more
mixtures, not more models.**

---

## 2. Where to look

| If you want… | Open |
|---|---|
| The narrative, with every figure | `report/report.md` — or the web version, `report/artifact.html` |
| Slides for a checkpoint talk | `report/slides.pptx` (11 slides) |
| To see the data and the physics checks | `notebooks/01_eda.ipynb` |
| To see the models and protocol | `notebooks/02_models.ipynb` |
| To see what the model keyed on | `notebooks/03_explainability.ipynb` |
| Raw numbers for every model | `results/tables/metrics_all.csv` |
| The original project brief | `docs/ML_Project_Blueprint.md` |

`report/report.md` and `report/artifact.html` are **generated** from
`results/tables/`; no number in them is typed by hand.

---

## 3. The data

`data/flame_regimes_dataset.csv` — 137 mixtures, transcribed by hand from the
paper's Appendix (there is no machine-readable source). 12 experimental blocks =
fuel × diluent × equivalence ratio. See `data/README.md` for provenance,
including **two corrections to the paper's own printed table headers** that the
physics checks caught.

Because the table was transcribed, it gets seven physics checks before any model
sees it (`src/validate_dataset.py`, re-asserted in `tests/test_data.py`):

1. mole fractions sum to 1 — max deviation 0.0010
2. φ recovered from composition — max deviation 0.022
3. ρ_u matches the ideal gas law at 298 K / 1 atm — max error 0.22 %
4. implied burnt/unburnt molecular weight ratio physically plausible
5. S_L strictly increasing within every block
6. Le constant within every block to 6.8 %
7. a second-divided-difference scan for single-digit typos — clean

Cross-check: the 12 block-mean Le values reproduce the Fig. 5 axis exactly.

---

## 4. The protocol — the part that matters most

**Outer split — cross-fuel.** Train on CH₄ + C₃H₈ (93 rows), test on C₂H₄ (44
rows). Ethylene's Le range (0.80–1.34) sits *inside* the training range
(0.76–1.86): interpolation in physics space, extrapolation in chemistry space.

**Inner split — leave-one-block-out.** Consecutive rows inside a block differ by
one 2.5 cm/s step in S_L and are near-duplicates, so random K-fold puts
near-identical rows on both sides and inflates the score. All model selection
uses `LeaveOneGroupOut` over the 8 training blocks.

> A unit test asserts that random 5-fold scores **higher** than
> leave-one-block-out. That gap is the leak, and the test exists so nobody can
> quietly take it.

**The test fuel is scored once**, after cross-validation has fixed everything.

**Three task framings**, all reported:

| Task | Target | Why |
|---|---|---|
| **A** | 6 classes, I–VI | the headline deliverable; ordinal |
| **B** | 3 classes {I,II}/{III,IV}/{V,VI} | "can a flat flame be stabilised?" |
| **C** | binary, regime ≥ V | **literally the paper's question** |

---

## 5. Models and features

**Features are fuel-agnostic by construction**: S_L, Le, β, σ = ρ_u/ρ_b, γ,
T_b, D, φ, is_CO₂, flame thickness d = D/S_L, Froude number, Markstein number and
length, and — the injected domain knowledge — the paper's own Eq. (17) term
**β_Le = ½β(Le−1)/Le**. `fuel`, `mixture_id` and the mole fractions are excluded;
the mole fractions return only as a labelled ablation.

**Markstein number is 50 % missing.** Rather than median-filling (which would
destroy the Le dependence that matters), it is imputed from the Eq. (7) form
`Ma ~ a + b/γ + c·β(Le−1)`, **R² = 0.970**, fitted as step 0 of every pipeline so
it is re-learned inside each fold.

**Model lineup:** a physics baseline (the critical-S_L rule above), two trivial
floors (majority, S_L stump), decision tree, logistic regression, random forest,
an unweighted random-forest control, gradient boosting and an MLP — each in a
plain and an ordinal (Frank–Hall cumulative) framing.

---

## 6. The wide search, and why we stopped

Full detail in `report/report.md` §10. Summary: **768 further configurations** —
ordinal regression, SVC, k-NN, extra trees, histogram gradient boosting, LDA/QDA,
elastic-net, bagging, calibration, 350 ensembles — plus two new ideas: a
**physics-residual feature** (`S_L − predicted critical S_L`, learned inside each
fold) and **monotonic constraints**.

| Task | Best LOGO CV | Test (C₂H₄) | Optimism |
|---|---|---|---|
| A — 6 regimes | 0.841 | QWK 0.759 | +0.082 |
| A — incumbent | 0.801 | QWK **0.825** | — |
| C — regime ≥ V | 0.955 | acc 0.843 | +0.113 |
| C — incumbent | 0.882 | acc **0.932** | — |

Diagnosis (from `src/cv_diagnostic.py`, run once on all 329 Task-C configs purely
to measure the *procedure*, never to select a model): CV↔test rank correlation
**ρ = +0.26**; CV separates regions (top 5 % average 0.881, bottom 5 % 0.590) but
its maximum scores *below* its own cohort. With 8 folds, the max of hundreds of
noisy scores is selection noise.

The fix — average the top *k* by CV instead of taking the argmax — recovers most
of the loss (0.864 → 0.909 on Task C) but still does not overtake the physics
rule. **Monotonic constraints hurt** (0.773), consistent with the three blocks
where the paper itself reports Regime III reappearing *above* Regime IV.

---

## 7. Reproducing everything

```bash
uv venv .venv                                     # or: python -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python src/validate_dataset.py     # 7 physics checks on the CSV
.venv/bin/python -m pytest tests -q          # 48 tests
.venv/bin/python src/run_experiments.py      # main LOGO sweep  (~23 min, 4 cores)
.venv/bin/python src/make_figures.py         # figures + SHAP + explainability
.venv/bin/python src/make_report.py          # report/report.md
.venv/bin/python src/make_slides.py          # report/slides.pptx
.venv/bin/python src/make_artifact.py        # report/artifact.html
```

`make all` runs the same chain. `run_experiments.py --fast` truncates the grids
for a smoke test. Everything is seeded with `RANDOM_STATE = 20200303`.

The optional wide search (§6) is `src/search_taskC.py`, `src/taskA_final.py`,
`src/cv_diagnostic.py`, `src/topk_ensemble.py`, plus the exploratory sweeps
`src/search_*.py`. These take far longer and are **not** needed to reproduce the
headline results.

---

## 8. Layout

```
├── data/
│   ├── flame_regimes_dataset.csv   137 mixtures from the Appendix (frozen)
│   └── README.md                   provenance, header corrections, validation log
├── src/
│   ├── config.py                   paths, seed, regime ordering, constants
│   ├── validate_dataset.py         the 7 physics checks — run first, always
│   ├── features.py                 derived physics features + explicit name lists
│   ├── impute_ma.py                fold-safe Markstein imputer, Eq. (7) form
│   ├── splits.py                   cross-fuel holdout + LeaveOneGroupOut
│   ├── ordinal.py                  Frank–Hall cumulative decomposition
│   ├── ordinal_regression.py       regress the index, fit cut points
│   ├── physics_features.py         the S_L − critical-S_L residual feature
│   ├── models.py                   model zoo + the physics baseline
│   ├── metrics.py                  acc, macro-F1, MAE, off-by-1, QWK, critical-S_L
│   ├── explain.py                  tree rules, SHAP, permutation importance, PDP
│   ├── figures.py                  all report figures
│   ├── run_experiments.py          the main sweep -> results/tables/
│   ├── make_*.py                   figures / report / slides / artifact / notebooks
│   ├── search_*.py, taskA_final.py the wide search (§6)
│   ├── cv_diagnostic.py            measures whether CV predicts held-out score
│   └── topk_ensemble.py            the top-k-by-CV selector
├── tests/          48 tests: physics, leakage guards, split protocol, metrics
├── notebooks/      01_eda · 02_models · 03_explainability
├── results/
│   ├── tables/     every number in the report
│   ├── figures/    15 figures
│   └── search/     raw output of the wide search
├── report/         report.md · slides.pptx · artifact.html
└── docs/           the original project blueprint
```

---

## 9. Three rules this repository exists to enforce

1. **Never random K-fold.** Rows inside a block are near-duplicates. A test
   asserts random K-fold scores higher than LOGO — that gap is the leak.
2. **Never let fuel identity into the features.** The mole fractions live on
   fuel-specific scales and act as a fingerprint; they appear only as an ablation.
3. **Never fit the Markstein imputer outside the fold.** It is step 0 of every
   pipeline, and a test asserts a fold-fitted imputer differs from a full-data one.

An independent review of this codebase found **no data leakage** and confirmed
that the reported model was never chosen using the test set.

---

## 10. Limitations

* **93 training rows, six classes.** Confidence intervals on 44 test points are
  roughly ±7 % on accuracy. LOGO means are reported with their across-block
  standard deviation, which is large — that is the honest picture.
* **Regimes I and II have 7 and 8 training examples.** Their per-class metrics
  are close to meaningless.
* **Three blocks are non-monotonic in S_L** (mixtures 58, 101, 124): at high Le
  the paper itself reports Regime III reappearing above Regime IV. Any monotonic
  model misses these by construction. They are real physics, not label noise, and
  were not tuned away.
* **The critical-S_L metric is coarse** — four test blocks, 2.5 cm/s steps — so
  it takes only a handful of distinct values and cannot finely rank models.
* **The MLP is the only model that cannot take class weights** (sklearn provides
  no `class_weight` or `sample_weight` for it), which is an *advantage* on Task A's
  unbalanced metrics. An unweighted random-forest control quantifies that effect.

---

## 11. What to do next

1. **More mixtures.** §6 shows the ceiling is the sample size. Additional fuels
   or a finer S_L sweep would move the result; more model families will not.
2. **A second transcription check** of the Appendix against the PDF by a second
   person, to retire the last transcription risk.
3. **Objective 2** — ignition-delay regression on the separate dataset — as
   originally planned.
