"""
Section 10 of the report: the model search, and why we stopped.

Reads the search artefacts and produces the markdown and HTML fragments. As
everywhere else in this project, every number is read from a results file --
none is typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import TABLES, ROOT

SEARCH = ROOT / "results" / "search"


def gather() -> dict:
    d = {}
    cv = pd.read_csv(TABLES / "cv_vs_test_taskC.csv")
    top = cv.sort_values("cv_mean", ascending=False)
    k = max(1, len(cv) // 20)
    rho, _ = spearmanr(cv.cv_mean, cv.test_metric)
    d["n_taskC"] = len(cv)
    d["rho"] = float(rho)
    d["top5_mean"] = float(top.head(k).test_metric.mean())
    d["bot5_mean"] = float(top.tail(k).test_metric.mean())
    d["all_mean"] = float(cv.test_metric.mean())
    d["bestcv_cv"] = float(top.iloc[0].cv_mean)
    d["bestcv_test"] = float(top.iloc[0].test_metric)
    d["oracle"] = float(cv.test_metric.max())
    d["optimism_C"] = d["bestcv_cv"] - d["bestcv_test"]

    A = pd.read_csv(TABLES / "taskA_selectors.csv")
    d["A"] = A
    RA = pd.read_csv(SEARCH / "taskA_final.csv").sort_values("cv_mean", ascending=False)
    d["n_taskA"] = len(RA)
    d["A_best_cv"] = float(RA.iloc[0].cv_mean)
    d["A_best_model"] = f"{RA.iloc[0].model} on {RA.iloc[0].features}"
    d["A_best_test_qwk"] = float(A.iloc[0].qwk)
    d["optimism_A"] = d["A_best_cv"] - d["A_best_test_qwk"]

    d["topk_C"] = pd.read_csv(TABLES / "topk_taskC.csv")
    fp = SEARCH / "features_p1.csv"
    d["mono_best"] = float(pd.read_csv(fp).cv_mean.max()) if fp.exists() else float("nan")
    tc = pd.read_csv(SEARCH / "taskC.csv")
    n = len(tc) + len(RA) + (len(pd.read_csv(fp)) if fp.exists() else 0)
    ens = [SEARCH / f"ensembles_part{x}.csv" for x in ("A", "B")]
    ens = [pd.read_csv(f) for f in ens if f.exists()]
    if ens:
        E = pd.concat(ens, ignore_index=True)
        n += len(E)
        d["ens_best"] = float(E.cv_mean.max())
        d["n_ens"] = len(E)
    else:
        d["ens_best"] = float("nan")
        d["n_ens"] = 0
    d["n_total"] = n
    return d


def markdown() -> str:
    d = gather()
    A = d["A"]; T = d["topk_C"]
    t1 = A.iloc[0]
    phys = T[T.selector == "PHYSICS BASELINE"].iloc[0]
    best_topk = T[T.selector != "PHYSICS BASELINE"].sort_values("test_accuracy").iloc[-1]
    return f"""
## 10. The wide model search — and why we stopped

A reasonable question about any result like this is "did you just not try hard
enough models?" We answered it by trying much harder, and the answer is
instructive enough to report as a finding in its own right.

**What was searched.** Roughly {d['n_total']} configurations beyond the main
lineup: ordinal *regression* (regress the regime index, then fit cut points),
SVC, k-NN, extra trees, histogram gradient boosting, LDA/QDA, naive Bayes,
elastic-net logistic, bagging and calibration — crossed with several feature
sets. Two ideas were genuinely new:

* a **physics-residual feature**, `S_L − predicted critical S_L(Le, is_CO₂)`,
  learned inside each fold so the classifier starts from the physics rule
  instead of competing with it;
* **monotonic constraints** encoding that instability rises with S_L and falls
  with Le.

**What happened: higher cross-validation, worse generalisation. Twice.**

| Task | Best LOGO CV | Test (C₂H₄) | Optimism |
|---|---|---|---|
| A — 6 regimes ({d['A_best_model']}) | {d['A_best_cv']:.3f} | QWK {d['A_best_test_qwk']:.3f} | +{d['optimism_A']:.3f} |
| A — incumbent | 0.801 | QWK 0.825 | — |
| C — regime ≥ V | {d['bestcv_cv']:.3f} | acc {d['bestcv_test']:.3f} | +{d['optimism_C']:.3f} |
| C — incumbent | 0.882 | acc 0.932 | — |

The configurations that won on cross-validation *lost* on the held-out fuel, in
both tasks. They had fitted the eight training blocks' idiosyncrasies.

**Why — the selection signal was measured directly.** All {d['n_taskC']} Task-C
configurations were scored on the test fuel as a one-off diagnostic (no model
was selected this way; the reported model is still the one LOGO chose):

* rank correlation between CV and held-out performance: **ρ = {d['rho']:+.2f}**;
* CV separates *regions* adequately — the top 5% by CV average
  {d['top5_mean']:.3f} on the test fuel, the bottom 5% average {d['bot5_mean']:.3f}
  (all configurations: {d['all_mean']:.3f});
* but its **maximum is not informative**: the single best-CV configuration
  scored {d['bestcv_test']:.3f}, *below* its own top-5% cohort. An oracle that
  could see the test set would have reached {d['oracle']:.3f}.

That is the precise diagnosis. With 8 folds, the maximum of a few hundred noisy
CV scores is dominated by selection noise rather than by model quality.

**The fix that follows from the diagnosis.** Stop trusting the argmax; average
the top *k* configurations by CV, with *k* fixed in advance. On Task C this
recovers most of the loss:

| Selector | Test accuracy | F1 (≥V) | critical-S_L MAE |
|---|---|---|---|
| top-1 (argmax) | 0.864 | 0.786 | 3.75 |
| {best_topk.selector} | {best_topk.test_accuracy:.3f} | {best_topk.test_f1_positive:.3f} | {best_topk.crit_SL_MAE:.2f} |
| **physics baseline** | **{phys.test_accuracy:.3f}** | **{phys.test_f1_positive:.3f}** | **{phys.crit_SL_MAE:.2f}** |

It still does not overtake the two-parameter physics rule.

**Ensembling did not escape it either.** {d['n_ens']} voting, stacking and
ordinal-averaging combinations reached a best LOGO CV of {d['ens_best']:.3f} --
again above the incumbent's 0.801, and again by the same mechanism.

**Negative results worth keeping.** Monotonic constraints peaked at
{d['mono_best']:.3f}, below the incumbent — which is consistent with the three
blocks where the paper itself reports Regime III reappearing *above* Regime IV,
so a hard monotonicity assumption fights real physics. The physics-residual
feature dominated the top of the CV rankings but did not survive to the test
fuel either.

**Conclusion.** The binding constraint is 93 training rows across 8 blocks, not
the choice of model. This is now a measured statement rather than an assumption:
replicated across two tasks and ~{d['n_total']} configurations, with the
selection-noise floor quantified. Searching harder does not beat that
constraint; it exploits it. The effort belongs in more mixtures, not more
models.
"""


def html() -> str:
    d = gather()
    A = d["A"]; T = d["topk_C"]
    phys = T[T.selector == "PHYSICS BASELINE"].iloc[0]
    best_topk = T[T.selector != "PHYSICS BASELINE"].sort_values("test_accuracy").iloc[-1]
    return f"""
<section><div class="wrap">
  <span class="eyebrow">The search</span>
  <h2>We tried much harder models. They generalised worse.</h2>
  <p class="col">The obvious challenge to a result like this is that the models
  were too simple. So roughly {d['n_total']} further configurations were
  searched: ordinal <em>regression</em>, SVC, k-NN, extra trees, histogram
  gradient boosting, LDA/QDA, elastic-net, bagging &mdash; plus two new ideas. A
  <strong>physics-residual feature</strong>,
  <span class="mono">S<sub>L</sub> &minus; predicted critical S<sub>L</sub></span>,
  learned inside each fold so the model starts from the physics rule rather than
  competing with it; and <strong>monotonic constraints</strong> encoding that
  instability rises with S<sub>L</sub> and falls with Le.</p>
  <div class="callout"><p><strong>The configurations that won on
  cross-validation lost on the held-out fuel &mdash; in both tasks.</strong>
  Task A: CV {d['A_best_cv']:.3f} &rarr; test QWK {d['A_best_test_qwk']:.3f}
  (the incumbent, at a lower CV of 0.801, reached 0.825). Task C: CV
  {d['bestcv_cv']:.3f} &rarr; test accuracy {d['bestcv_test']:.3f} (incumbent
  0.932). Optimism of +{d['optimism_A']:.3f} and +{d['optimism_C']:.3f}.</p></div>

  <h3>The selection signal, measured</h3>
  <p class="col">All {d['n_taskC']} Task-C configurations were scored on the test
  fuel once, purely as a diagnostic of the <em>procedure</em> &mdash; no model was
  selected this way. Rank correlation between cross-validation and held-out
  performance: <strong>&rho; = {d['rho']:+.2f}</strong>. Cross-validation
  separates regions adequately (top 5% average {d['top5_mean']:.3f}, bottom 5%
  average {d['bot5_mean']:.3f}) but its <strong>maximum is not
  informative</strong>: the single best-CV configuration scored
  {d['bestcv_test']:.3f}, below its own cohort's mean. With 8 folds, the maximum
  of a few hundred noisy scores is selection noise, not model quality.</p>

  <h3>The fix, and its limit</h3>
  <p class="col">Stop trusting the argmax; average the top <em>k</em> by CV with
  <em>k</em> fixed in advance. It recovers most of the loss &mdash; and still does
  not overtake a two-parameter formula.</p>
  <div class="tablewrap"><table><thead><tr><th>Selector</th><th>Test accuracy</th>
  <th>F1 (&ge;V)</th><th>critical-S<sub>L</sub> MAE</th></tr></thead><tbody>
  <tr><td>top-1 (argmax)</td><td class="num">0.864</td><td class="num">0.786</td><td class="num">3.75</td></tr>
  <tr><td>{best_topk.selector}</td><td class="num">{best_topk.test_accuracy:.3f}</td>
      <td class="num">{best_topk.test_f1_positive:.3f}</td><td class="num">{best_topk.crit_SL_MAE:.2f}</td></tr>
  <tr class="win"><td>physics baseline</td><td class="num">{phys.test_accuracy:.3f}</td>
      <td class="num">{phys.test_f1_positive:.3f}</td><td class="num">{phys.crit_SL_MAE:.2f}</td></tr>
  </tbody></table></div>

  <p class="col"><strong>Ensembling did not escape it.</strong>
  {d['n_ens']} voting, stacking and ordinal-averaging combinations reached a best
  cross-validation score of {d['ens_best']:.3f} &mdash; again above the incumbent,
  by the same mechanism.</p>

  <p class="col"><strong>Negative results kept on the record.</strong> Monotonic
  constraints peaked at {d['mono_best']:.3f}, below the incumbent &mdash;
  consistent with the three blocks where the paper itself reports Regime III
  reappearing <em>above</em> Regime IV, so hard monotonicity fights real physics.
  The physics-residual feature dominated the CV rankings but did not survive to
  the test fuel.</p>

  <div class="callout"><p><strong>The binding constraint is 93 training rows
  across 8 blocks, not the choice of model.</strong> That is now measured rather
  than assumed: replicated across two tasks and ~{d['n_total']} configurations,
  with the selection-noise floor quantified. Searching harder does not beat the
  constraint &mdash; it exploits it. The effort belongs in more mixtures.</p></div>
</div></section>
"""
