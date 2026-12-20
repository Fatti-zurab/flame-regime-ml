# Flame Stability Regime Classification — Project Blueprint (Part 1)

**Source paper:** A.K. Dubey, Y. Koyama, S.H. Yoon, N. Hashimoto, O. Fujita,
*"Range of 'complete' instability of flat flames propagating downward in the acoustic field in combustion tube: Lewis number effect"*, Combustion and Flame **216** (2020) 326–337.
DOI: [10.1016/j.combustflame.2020.03.003](https://doi.org/10.1016/j.combustflame.2020.03.003)

**Scope:** Objective 1 only (multi-class regime classification). Objective 2 (ignition-delay regression on the separate combustion dataset) is explicitly deferred to post-midterm — do not touch that dataset yet.

---

## 1. What the project actually is, in one paragraph

Take a premixed fuel/O₂ mixture, ignite it at the open top of a vertical tube, and let the flame propagate downward toward the closed bottom. The flame couples with the sound waves its own combustion generates. Depending on the mixture, that coupling produces one of **six distinguishable behaviours (Regimes I–VI)**. The paper measured which regime occurs for **137 different mixtures** and tabulated each mixture's thermophysical properties.

**Our job:** learn the mapping

> `mixture properties (Lewis number, laminar burning velocity, density ratio, Zeldovich number, …)` → `Regime ∈ {I, II, III, IV, V, VI}`

and — the part that makes it a real test rather than a curve-fit — **train only on CH₄ and C₃H₈ mixtures and test on C₂H₄ mixtures**, a fuel the model has never seen. If the model generalises to an unseen fuel, it learned the underlying physics rather than memorising fuel identity.

---

## 2. Physics you need to understand (enough to defend the model)

### 2.1 The six regimes

Regimes are **ordered by increasing instability**. This ordering is the single most important structural fact about the target variable.

| Regime | What physically happens | Flat flame observed? |
|---|---|---|
| **I** | Curved flame propagates quietly. No acoustics generated. | no (no acoustics) |
| **II** | Curved flame starts vibrating at the tube's fundamental mode. *Primary acoustic instability.* | no |
| **III** | Curved flame → **vibrating flat flame**, which survives to the end of the tube. Pressure amplitude saturates. | **yes** |
| **IV** | Flat flame forms, then near tube centre corrugations appear and it goes turbulent. *Secondary (parametric) instability.* | **yes**, then lost |
| **V** | **"Complete instability."** Flat flame *never* forms — curved flame goes straight to parametric instability. | **no** |
| **VI** | As V, but with higher harmonic modes: secondary instability of the 1st harmonic followed by the fundamental. | no |

### 2.2 The key quantities

- **S_L — laminar burning velocity (cm/s).** The primary control knob. The authors held equivalence ratio fixed and varied N₂/CO₂ dilution to sweep S_L. Instability generally increases with S_L.
- **Le — Lewis number** (thermal diffusivity / mass diffusivity of the deficient reactant). Range 0.76–1.86 across 12 mixture families. **This is the paper's central variable.** Le < 1 → thermo-diffusively unstable, cells form easily. Le > 1 → more stable flat flames.
- **critical S_L** — the paper's headline invention: *the lowest S_L at which Regime V appears*, i.e. the boundary above which a flat flame can no longer be stabilised at any acoustic amplitude. **Main finding: higher Le → higher critical S_L** (Fig. 6). Also **N₂-diluted mixtures have higher critical S_L than CO₂-diluted ones at the same Le.**
- **β — Zeldovich number** (non-dimensional activation energy).
- **Ma — Markstein number**; σ = ρ_u/ρ_b — **density (expansion) ratio**; **d = D/S_L** — flame thickness; **Fr = S_L²/(g·d)** — Froude number.

### 2.3 The figures that matter

- **Fig. 5** — the regime map: for each of 12 (fuel × diluent × equivalence ratio) families it shows which regime occurs at each S_L, with critical S_L marked by a dashed line. **This is the visual form of our label column.** The Le values printed along its bottom axis (0.96, 1.11, 0.76, 0.89, 1.34, 1.06, 1.05, 0.80, 1.86, 1.03, 1.49, 0.78) are our 12 block-mean Le values — I verified our transcribed table reproduces all twelve exactly.
- **Fig. 6** — critical S_L vs Le, split by N₂/CO₂. **This is the relationship our model must reproduce to prove it learned physics.**
- **Fig. 2, 3** — flame images and pressure traces per regime. Context/presentation material only; not data.
- **Figs. 7–12** — the theoretical Mathieu-equation stability analysis and the SRW correction factor. **Out of scope for the ML model**, but Fig. 10/12 is worth one slide: it is the *physics-based* predictor of critical S_L that our ML model is effectively competing against.

> **Answering the question from the call — "regime kya hai?":** a regime is a qualitative *mode of flame–acoustic behaviour*, not a segment of a plot. Six discrete named behaviours, ordered by severity. Our target is which of the six occurs.

---

## 3. The dataset — where it comes from

**There is no separate dataset file. The Appendix table of the paper IS the dataset.** (The other CSV that was circulated is for Objective 2 — ignition delay — and is not used here.)

I have already transcribed and physics-validated it: **`flame_regimes_dataset.csv`, 137 rows × 16 columns.**

### 3.1 Schema

| Column | Meaning | Use |
|---|---|---|
| `mixture_id` | 1–137, the paper's row number | identifier only |
| `fuel` | CH4 / C2H4 / C3H8 | **split key — never a feature** |
| `diluent` | N2 / CO2 | feature (`is_CO2`) |
| `phi` | equivalence ratio, 0.8 or 1.2 | feature |
| `X_fuel`, `X_O2`, `X_dil` | mole fractions | *excluded* (fuel-specific scale) |
| `D_cm2_s` | thermal diffusivity of unburnt mixture | feature |
| `SL_cm_s` | laminar burning velocity | feature (primary) |
| `Tb_K` | adiabatic flame temperature | feature |
| `rho_u_g_cm3`, `rho_b_g_cm3` | unburnt/burnt density | → σ, γ |
| `Le` | Lewis number | feature (primary) |
| `regime` | I–VI | **TARGET** |
| `Ma` | Markstein number | feature, **50% missing** |
| `beta` | Zeldovich number | feature |

### 3.2 Validation already performed (`validate_dataset.py`)

All pass on the transcribed file:

1. Mole fractions sum to 1 (max deviation 0.0010)
2. φ recovered from composition matches the stated φ (max deviation 0.022)
3. ρ_u matches the ideal gas law at 298 K / 1 atm (max error 0.22 %)
4. Implied burnt/unburnt molecular-weight ratio physically plausible (0.859–1.002; the drop below 1 is genuine rich-mixture CO/H₂ formation, not a typo)
5. S_L strictly increasing within every block
6. Le near-constant within every block (max spread 6.8 %)
7. Second-difference smoothness scan for single-digit typos — clean

Independent cross-checks: the 12 block-mean Le values reproduce Fig. 5 exactly, and the extracted critical S_L for lean C₃H₈/O₂/N₂ is 40.0 cm/s against the paper's stated **38.75 ± 1.25 cm/s**. The table is trustworthy.

### 3.3 Class distribution — note the imbalance

| Regime | TRAIN (CH₄+C₃H₈) | TEST (C₂H₄) | Total |
|---|---|---|---|
| I | 7 | 4 | 11 |
| II | 8 | 5 | 13 |
| III | 13 | 10 | 23 |
| IV | 22 | 8 | 30 |
| V | 21 | 13 | 34 |
| VI | 22 | 4 | 26 |
| **Total** | **93** | **44** | **137** |

**137 rows and 6 classes is a very small problem.** This dictates almost every design decision below: simple models, heavy regularisation, grouped cross-validation, no deep networks, and honest error bars.

### 3.4 The 12 blocks and their experimental critical S_L

| Fuel | Diluent | φ | Le | n | critical S_L (cm/s) | Split |
|---|---|---|---|---|---|---|
| CH₄ | CO₂ | 0.8 | 0.76 | 11 | 17.5 | train |
| CH₄ | CO₂ | 1.2 | 0.89 | 12 | 20.0 | train |
| CH₄ | N₂ | 0.8 | 0.96 | 15 | 32.5 | train |
| CH₄ | N₂ | 1.2 | 1.11 | 12 | 37.5 | train |
| **C₂H₄** | **CO₂** | **1.2** | **0.80** | **10** | **17.5** | **test** |
| **C₂H₄** | **CO₂** | **0.8** | **1.05** | **8** | **22.5** | **test** |
| **C₂H₄** | **N₂** | **1.2** | **1.06** | **16** | **30.0** | **test** |
| **C₂H₄** | **N₂** | **0.8** | **1.34** | **10** | **37.5** | **test** |
| C₃H₈ | CO₂ | 1.2 | 0.78 | 11 | 12.5 | train |
| C₃H₈ | N₂ | 1.2 | 1.03 | 15 | 25.0 | train |
| C₃H₈ | CO₂ | 0.8 | 1.49 | 7 | 22.5 | train |
| C₃H₈ | N₂ | 0.8 | 1.86 | 10 | 40.0 | train |

---

## 4. Train/test protocol

### 4.1 The split (as agreed on the call)

> **Train on CH₄ + C₃H₈ (93 rows). Test on C₂H₄ (44 rows).**

In Fig. 5 the fuels run left-to-right as CH₄ | C₂H₄ | C₃H₈, so "left and right for training, centre for testing" = the outer two fuels train, the middle fuel tests. In block numbering that is **train on blocks 1, 2, 5, 6 and test on blocks 3, 4** — the two statements in the transcript agree.

**Why this split is good, and worth a slide:** C₂H₄'s Le range (0.80–1.34) sits *inside* the training Le range (0.76–1.86), so this is **interpolation in physics space but extrapolation in chemistry space.** Passing it is meaningful evidence that the model keyed on Le/S_L/σ rather than on fuel identity.

### 4.2 Validation inside training — this is the part people get wrong

**Never use plain random K-fold.** Within a block, consecutive mixtures differ by one 2.5 cm/s step in S_L and are near-duplicates. Random folds put near-identical rows on both sides and inflate accuracy by a large margin.

> **Use `LeaveOneGroupOut` over the 8 training blocks** (`group = fuel × diluent × φ`). All hyperparameter selection happens here. The C₂H₄ test set is touched **once**, at the end.

---

## 5. Target framing — treat it as ORDINAL

Regimes I→VI are ordered. Predicting IV when the truth is V is a near-miss; predicting I is a disaster. Standard multi-class accuracy scores both as equally wrong and throws away real information.

Build **three task variants** and report all three. They are increasingly easy and increasingly physically pointed:

- **Task A — 6-class ordinal (the headline deliverable).** Predict I–VI.
- **Task B — 3-class coarse.** {I, II} = no flat flame yet · {III, IV} = flat flame forms · {V, VI} = complete instability. Better balanced (train 15/35/43) and physically clean: the grouping is "can a flat flame be stabilised?"
- **Task C — binary, `regime ≥ V`.** This is *literally the paper's scientific question* (the critical S_L boundary). Well balanced and the strongest result we will have.

**Recommended technique for A:** ordinal decomposition — train 5 binary classifiers for P(regime > k), k = I…V, then combine into class probabilities. Any base learner works, monotonicity is easy to enforce, and the k = IV classifier *is* Task C. Compare against plain multinomial classification as an ablation.

---

## 6. Feature engineering

### 6.1 Features to use (all fuel-agnostic)

| Feature | Formula | Rationale |
|---|---|---|
| `SL` | given | primary instability driver |
| `Le` | given | the paper's central variable |
| `beta` | given | activation energy, enters Ma |
| `sigma` | ρ_u/ρ_b | gas expansion → hydrodynamic (D–L) instability strength |
| `gamma` | 1 − ρ_b/ρ_u | appears throughout Eqs. (2)–(7) |
| `Tb` | given | flame temperature |
| `D` | given | thermal diffusivity |
| `phi` | 0.8 / 1.2 | binary |
| `is_CO2` | 0/1 | diluent; strong effect per Fig. 6 |
| `d_flame` | D / S_L | flame thickness — the paper's length scale |
| `Fr` | S_L² / (g·d) = S_L³/(g·D), g = 980 cm/s² | Eq. (4), buoyancy vs burning |
| `Ma` | given/imputed | Markstein number |
| `L_M` | Ma × d | Markstein length (dimensional) |
| `beta_Le` | ½·β·(Le−1)/Le | **the paper's own correction term, Eq. (17)** |

`beta_Le` is the single best piece of domain knowledge we can inject: the authors derived it as the correction that makes theory match experiment across all Le and all fuels. Handing it to the model as a feature is exactly "physics-informed ML" and is worth explicit mention in the report.

### 6.2 Features to EXCLUDE, and why

- **`fuel`** — the test fuel is unseen; including it guarantees failure and defeats the point of the split.
- **`X_fuel`, `X_O2`, `X_dil`** — mole fractions live on fuel-specific scales (X_fuel ≈ 0.03 for C₃H₈ vs ≈ 0.10 for CH₄ at comparable conditions). The model would use them as a fuel fingerprint. **Run this as an ablation** ("physics-only" vs "physics + composition") — the expected result, that adding composition *hurts* cross-fuel transfer, is itself a good finding.
- **`mixture_id`** — correlates with fuel and with regime through table ordering. Pure leakage.

### 6.3 Multicollinearity warning

ρ_b/ρ_u ≈ T_u/T_b to within a few percent, so **`Tb`, `sigma` and `gamma` are ~one feature in three costumes.** Also `D` almost perfectly encodes the diluent (N₂ ≈ 0.20–0.22, CO₂ ≈ 0.12–0.16 cm²/s). For logistic regression keep **one** of {Tb, sigma, gamma} or the coefficients become uninterpretable and unstable. Trees/forests tolerate it but the importances get diluted across the correlated group — use permutation importance *with grouping*, or report SHAP on a de-correlated subset.

### 6.4 Missing Markstein number (50 % of rows)

Ma is tabulated for only 68/137 mixtures. Three options, in order of preference:

1. **Model-based imputation (recommended).** Eq. (7) gives Ma = J/γ − ½β(Le−1)·I₂, i.e. Ma is essentially a function of γ and β(Le−1). Fit `Ma ~ a + b·(1/γ) + c·β(Le−1)` on the 68 known rows **using training-fuel rows only**, then predict the rest. Physically motivated, explainable, and a nice mini-result for the report. Report the imputation R².
2. **Drop `Ma` entirely** and rely on `beta_Le`, which carries most of the same information. Use this as the safe fallback and as an ablation.
3. Median imputation — mention only to reject it; it destroys the Le dependence that is the whole point.

⚠️ Fit the imputer **inside** each CV fold, on training rows only. Fitting it on all 137 rows leaks test information.

---

## 7. Model lineup

Sir asked for ~3 classifiers with a neural network and decision tree among them. Run **five**, ordered from most to least interpretable:

| # | Model | Role | Key settings |
|---|---|---|---|
| 0 | **Physics baseline: critical-S_L rule** | The "did ML beat a two-line physics formula?" control | fit `critical_SL = a + b·Le + c·is_CO2` on the 8 training blocks; predict regime ≥ V iff S_L > predicted critical S_L |
| 1 | **Decision Tree** | Maximum explainability; produces a readable rule set | `max_depth` 3–4, `class_weight='balanced'`, tuned by LOGO CV |
| 2 | **Logistic Regression** (multinomial + ordinal/proportional-odds) | Linear, signed coefficients you can physically interpret | standardise features; L2; `class_weight='balanced'` |
| 3 | **Random Forest / Gradient Boosting** | Accuracy workhorse + feature importances | RF 300–500 trees, `min_samples_leaf ≥ 2` |
| 4 | **MLP neural network** | Explicitly requested | 1–2 hidden layers, 16–32 units, early stopping. **Expect it to lose** — 93 training rows is far too few. Report that honestly; "we tried it and here is why it underperforms" is a stronger result than hiding it. |

Plus trivial baselines: **majority class** and **S_L-only decision stump**, so every number has a floor to beat.

**On imbalance:** use `class_weight='balanced'`. **Do not use SMOTE** here — synthesising points between blocks means interpolating between different fuels and diluents, which manufactures physically meaningless mixtures.

---

## 8. Metrics

Report all of these for every model on every task. Accuracy alone will badly misrepresent the result.

- **Accuracy** and **macro-F1** (macro matters — regimes I and II are rare)
- **MAE in regime units** (|predicted index − true index|) — the ordinal metric
- **Off-by-one accuracy** (|error| ≤ 1)
- **Quadratic Weighted Kappa (QWK)** — the standard ordinal agreement score
- **Confusion matrix** — must be shown; it is where the story is
- **★ Critical-S_L error (cm/s)** — for each held-out C₂H₄ block, take the lowest S_L at which the model predicts regime ≥ V, compare to the experimental value. **This is our most important number** because it is directly comparable to the paper's own theory (Figs. 10–12) and to its stated experimental resolution of ±1.25 cm/s.

---

## 9. Expected results (measured, not guessed)

I ran an untuned probe with the feature set above, LOGO-free, defaults only. Treat as a **floor**, not a target:

**Task A — 6-class, tested on unseen C₂H₄:**

| Model | Acc | Macro-F1 | MAE | Off-by-1 | QWK |
|---|---|---|---|---|---|
| Majority class | 0.182 | 0.051 | 1.20 | 0.705 | 0.000 |
| S_L-only stump | 0.295 | 0.249 | 1.05 | 0.727 | 0.623 |
| Decision Tree (d=4) | 0.386 | 0.401 | 0.80 | 0.841 | 0.739 |
| Logistic Regression | 0.455 | 0.422 | 0.68 | 0.886 | 0.771 |
| Random Forest | **0.523** | **0.494** | **0.52** | **0.955** | **0.862** |

**Read this correctly.** 52 % accuracy sounds poor; QWK 0.86 with 95.5 % of predictions within one regime is actually strong. The model has essentially learned the ordering and is only confusing adjacent regimes. **Lead with the ordinal metrics and the confusion matrix, not raw accuracy.**

**Task C — binary `regime ≥ V`:** Logistic Regression **0.909 accuracy, F1 0.867**; Random Forest 0.886 / 0.828. The scientifically meaningful question is answered well.

**Model 0 — the physics baseline.** Fitting on the 8 training blocks only gives

```
critical_S_L = 21.30 + 10.04·Le − 12.99·is_CO2      (R² = 0.855 on train blocks)
```

Held-out C₂H₄ predictions: 18.9 vs 22.5 · 16.3 vs 17.5 · 34.8 vs 37.5 · 32.0 vs 30.0 → **MAE 2.38 cm/s**, against an experimental resolution of ±1.25 cm/s and a 2.5 cm/s step size.

Note the coefficient signs: **+10.04 on Le** (higher Le → higher critical S_L) and **−12.99 on CO₂** (CO₂ dilution destabilises at equal Le). Those are precisely the two qualitative findings of Fig. 6, recovered from data by a two-term linear fit that never saw ethylene. **This is your headline slide.**

---

## 10. The hard cases — know them before sir asks

The paper notes that for **high-Le mixtures the regime sequence is not monotonic in S_L**: Regime III reappears at S_L *above* where Regime IV occurred. Confirmed in three blocks:

| Block | Sequence vs increasing S_L | Offending mixture |
|---|---|---|
| C₂H₄/N₂ φ=0.8 (Le 1.34) | I-I-III-III-III-IV-IV-**III**-III-V | 58 |
| C₃H₈/N₂ φ=0.8 (Le 1.86) | I-I-I-II-IV-IV-**III**-III-III-V | 101 |
| C₃H₈/CO₂ φ=0.8 (Le 1.49) | I-III-IV-IV-**III**-V-V | 124 |

Two of these are in the training set and one is in the test set. **Any purely monotonic model is guaranteed to miss them.** Do not tune them away — call them out as a known limitation traceable to real physics (the paper flags the same behaviour), and check whether they dominate the confusion matrix. Also note C₂H₄/CO₂ φ=0.8 skips Regime IV entirely (III → V).

---

## 11. Code architecture

```
flame-regime-ml/
├── data/
│   ├── flame_regimes_dataset.csv      # 137 rows, transcribed from the Appendix
│   └── README.md                      # provenance + validation log
├── src/
│   ├── validate_dataset.py            # the 7 physics checks — run first, always
│   ├── features.py                    # build_features(df) -> X, feature sets A/B
│   ├── impute_ma.py                   # fold-safe Markstein imputer (Eq. 7 form)
│   ├── splits.py                      # fuel holdout + LeaveOneGroupOut over 8 blocks
│   ├── models.py                      # the 5 models + 2 baselines, one factory fn
│   ├── ordinal.py                     # cumulative-binary decomposition wrapper
│   ├── metrics.py                     # acc, macro-F1, MAE, off-by-1, QWK, critical-S_L
│   ├── explain.py                     # SHAP, permutation importance, PDP, tree export
│   └── run_experiments.py             # orchestrates everything -> results/
├── notebooks/
│   ├── 01_eda.ipynb                   # reproduce Fig. 5 and Fig. 6 from our CSV
│   ├── 02_models.ipynb
│   └── 03_explainability.ipynb
├── results/
│   ├── metrics_table.csv
│   └── figures/
└── report/
    ├── report.md
    └── slides.pptx
```

**Contracts between modules:** `features.py` returns a dataframe plus an explicit feature-name list (never `df.drop(...)`, which silently readmits leaky columns). `splits.py` returns index arrays only. Every model is `fit`/`predict` sklearn-compatible so `run_experiments.py` is a single loop over (task, feature-set, model). Set `random_state` everywhere and record it.

---

## 12. Explainability plan (the brief says "as explainable as possible")

1. **Decision tree diagram**, depth 3, exported with `plot_tree` — a human-readable rule set. Expect the top split to land near a S_L threshold modulated by Le. Put this on a slide verbatim.
2. **Logistic regression coefficients** on standardised features, with signs interpreted physically (Le should push toward *lower* regimes, S_L and σ toward higher).
3. **SHAP** (`TreeExplainer` on the Random Forest) — global bar chart plus a beeswarm. Cheap on 137 rows.
4. **Permutation importance** with the correlated {Tb, σ, γ} group permuted together, otherwise the importance is split three ways and all look weak.
5. **2-D partial dependence over (S_L, Le)** — this reproduces the structure of Fig. 5 directly from the model. Overlay the experimental critical-S_L points on it. Likely the best single figure in the report.
6. **Predicted vs experimental critical S_L**, i.e. our version of Fig. 6, with the 4 test blocks highlighted.

---

## 13. Work split (three people)

| Person | Owns |
|---|---|
| **A — Data & features** | Independently re-check the CSV against the PDF (second pair of eyes on the transcription), `features.py`, `impute_ma.py`, EDA notebook, reproduce Figs. 5 & 6 |
| **B — Modelling** | `splits.py`, `models.py`, `ordinal.py`, LOGO hyperparameter search, `run_experiments.py` |
| **C — Evaluation, explainability & report** | `metrics.py` (esp. the critical-S_L metric), `explain.py`, all figures, report and slides |

Freeze the CSV and the split before anyone starts modelling, or you will spend the week comparing numbers computed on different data.

---

## 14. Checkpoint presentation checklist

Roughly 8–10 slides:

1. Problem statement — the tube experiment, one image from Fig. 2
2. The six regimes table, stressing that they are **ordered**
3. Dataset: 137 mixtures from the Appendix + the physics validation checks (shows rigour)
4. The cross-fuel split and why it is a genuine generalisation test
5. Feature table, highlighting `beta_Le` as injected domain knowledge
6. Model lineup including the neural network
7. Results: ordinal metrics table + confusion matrix, with the "accuracy understates this" point made explicitly
8. **The critical-S_L result and the recovered Le / CO₂ coefficients vs Fig. 6** — the headline
9. Explainability: decision tree + SHAP + the (S_L, Le) partial dependence
10. Limitations (137 rows, non-monotonic high-Le blocks) and Objective 2 as next step

Have the confusion matrix ready as a backup slide; it is the most likely question.

---

## 15. Risks and honest expectations

- **Small data.** 93 training rows, 6 classes. Confidence intervals on 44 test points are wide (±~7 % on accuracy). Report LOGO CV mean ± std across the 8 blocks, not a single number.
- **The neural network will probably lose to logistic regression.** That is the correct outcome at this scale. Say so.
- **Do not tune against the C₂H₄ test set.** With only 44 test rows it is trivially easy to overfit it through repeated peeking. All decisions come from LOGO CV on the training fuels.
- **Regimes I and II have 7 and 8 training examples.** Per-class metrics for them are close to meaningless; note this rather than reporting a confident per-class F1.
- **Ma imputation must be fold-safe.** Easiest place to accidentally leak.

---

## 16. Immediate next steps

1. Person A re-verifies `flame_regimes_dataset.csv` against the PDF Appendix, independently. *(Watch out: the paper's continuation-page table headers are wrong — mixtures 44–50 are headed "CH₄ O₂ N₂" but are actually CH₄/O₂/**CO₂**, and 115–119 are headed "CH₄ O₂ N₂" but are **C₃H₈**/O₂/N₂. I have already corrected both in the CSV; confirm you agree.)*
2. Build `features.py` + `splits.py` and lock them.
3. Run baselines (majority, S_L stump, Model 0) to establish the floor.
4. Then the five models across the three tasks.
5. Explainability and figures last.

Objective 2 (ignition-delay regression on the separate combustion dataset) stays untouched until after the midterm, as agreed.
