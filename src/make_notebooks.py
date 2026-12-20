"""
Generate the three notebooks from source-of-truth cell lists, so the notebooks
never drift from the modules. They are light: they load results/tables/ and
refit only cheap models.

Run:  python src/make_notebooks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

HEADER = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from config import *
from features import load_raw, build_features, FEATURE_SETS
from splits import fuel_holdout, block_groups, logo_splits, describe_split
pd.set_option("display.width", 140)"""


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md"
                else nbf.v4.new_code_cell(c[1]) for c in cells]
    nb.metadata = {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    return nb


eda = notebook([
    ("md", "# 01 — EDA: the dataset, and Figs. 5 and 6 reproduced\n\n"
           "137 mixtures from the Appendix of Dubey et al. (2020). We check the "
           "physics, look at the class imbalance, and reproduce the paper's two "
           "key figures from our own CSV."),
    ("code", HEADER),
    ("code", "df = build_features(load_raw())\nprint(df.shape)\n"
             "df.head()[['mixture_id','fuel','diluent','phi','SL','Le','beta',"
             "'regime','y_A','split']]"),
    ("md", "## Physics validation — all seven checks"),
    ("code", "import subprocess\nprint(subprocess.run([sys.executable, str(ROOT/'src'/'validate_dataset.py')],\n"
             "      capture_output=True, text=True).stdout[:2600])"),
    ("md", "## Class distribution and the cross-fuel split"),
    ("code", "print(describe_split(df).to_string())\n\n"
             "tab = pd.crosstab(df.regime, df.split).reindex(REGIME_ORDER)\n"
             "tab['TOTAL'] = tab.sum(1)\ntab"),
    ("md", "**137 rows and 6 classes is a very small problem.** This dictates "
           "every later design decision: simple models, heavy regularisation, "
           "grouped CV, no deep networks, honest error bars."),
    ("md", "## The 12 blocks and their experimental critical S_L"),
    ("code", "blocks = (df.groupby(['fuel','diluent','phi'])\n"
             "            .agg(n=('SL','size'), Le=('Le','mean'),\n"
             "                 SL_min=('SL','min'), SL_max=('SL','max'),\n"
             "                 split=('split','first'))\n"
             "            .round(3))\n"
             "crit = (df[df.y_A>=5].groupby(['fuel','diluent','phi']).SL.min()\n"
             "          .rename('critical_SL'))\n"
             "blocks.join(crit)"),
    ("md", "## Fig. 5 — the regime map, from our CSV"),
    ("code", "import figures as F\nF.fig_regime_map(df)\n"
             "from IPython.display import Image\nImage(str(FIGURES/'fig01_regime_map.png'))"),
    ("md", "## Fig. 6 — critical S_L vs Le, split by diluent\n\n"
           "The two qualitative findings of the paper: critical S_L rises with "
           "Le, and CO₂-diluted mixtures sit below N₂-diluted ones at the same Le."),
    ("code", "F.fig_critical_sl_vs_Le()\nImage(str(FIGURES/'fig02_critical_sl_vs_Le.png'))"),
    ("md", "## Correlation structure — the multicollinearity warning\n\n"
           "`Tb`, `sigma` and `gamma` are ~one feature in three costumes, and "
           "`D` almost perfectly encodes the diluent."),
    ("code", "cols = ['SL','Le','beta','sigma','gamma','Tb','D','d_flame','log_Fr','beta_Le']\n"
             "C = df[cols].corr()\nfig, ax = plt.subplots(figsize=(6,5))\n"
             "im = ax.imshow(C, cmap='coolwarm', vmin=-1, vmax=1)\n"
             "ax.set_xticks(range(len(cols)), cols, rotation=90); ax.set_yticks(range(len(cols)), cols)\n"
             "fig.colorbar(im); ax.set_title('feature correlation'); ax.grid(False); plt.show()"),
    ("md", "## The hard cases: non-monotonic blocks\n\n"
           "For high-Le mixtures Regime III reappears *above* Regime IV. The "
           "paper flags the same behaviour. Any monotonic model misses these."),
    ("code", "for k, g in df.groupby(['fuel','diluent','phi']):\n"
             "    g = g.sort_values('SL')\n"
             "    d = g.y_A.diff()\n"
             "    if (d < 0).any():\n"
             "        print(k, 'mixtures', g.loc[d<0,'mixture_id'].tolist(), '|',\n"
             "              '-'.join(g.regime))"),
    ("md", "## Markstein number: 50 % missing, imputed from Eq. (7)"),
    ("code", "from impute_ma import MarksteinImputer\n"
             "tr, te = fuel_holdout(df)\n"
             "cols_all = sorted(set(sum(FEATURE_SETS.values(), [])) | {'gamma','beta','Le','d_flame'})\n"
             "imp = MarksteinImputer().fit(df.iloc[tr][cols_all])\n"
             "print(f'fitted on {imp.n_known_} training rows, R2 = {imp.r2_:.3f}')\n"
             "print(imp.coef_, imp.intercept_)"),
])

models = notebook([
    ("md", "# 02 — Models\n\nEvery hyperparameter comes from LeaveOneGroupOut CV "
           "over the 8 **training** blocks. The C₂H₄ test fuel is scored once. "
           "This notebook reads the sweep that `src/run_experiments.py` already "
           "ran and reproduces the headline numbers."),
    ("code", HEADER),
    ("code", "res = pd.read_csv(TABLES/'metrics_all.csv')\n"
             "main = res[res.feature_set=='physics']\nprint(res.shape)\n"
             "main[main.task=='A'][['model','framing','cv_qwk_mean','cv_qwk_std',\n"
             "  'test_accuracy','test_macro_f1','test_mae','test_off_by_one','test_qwk']]\n"
             "  .sort_values('test_qwk', ascending=False)"),
    ("md", "## Why LOGO and not random K-fold\n\n"
           "Consecutive rows inside a block differ by one 2.5 cm/s step in S_L "
           "and are near-duplicates. Random folds put near-identical rows on "
           "both sides. The gap below is the optimism we refuse to take."),
    ("code", "from sklearn.ensemble import RandomForestClassifier\n"
             "from sklearn.model_selection import cross_val_score, KFold\n"
             "df = build_features(load_raw()); tr, te = fuel_holdout(df)\n"
             "d = df.iloc[tr].reset_index(drop=True)\n"
             "feat = [f for f in FEATURE_SETS['physics'] if f not in ('Ma','L_M')]\n"
             "X, y = d[feat], d.y_A\n"
             "rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)\n"
             "kf = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE)).mean()\n"
             "logo = np.mean([rf.fit(X.iloc[a],y.iloc[a]).score(X.iloc[b],y.iloc[b])\n"
             "                for a,b in logo_splits(d)])\n"
             "print(f'random 5-fold accuracy {kf:.3f}   LOGO accuracy {logo:.3f}   optimism {kf-logo:+.3f}')"),
    ("md", "## Model 0 — the physics baseline\n\n"
           "Fit `critical_SL = a + b·Le + c·is_CO2` on the 8 training blocks and "
           "predict `regime ≥ V` iff S_L is above the predicted critical S_L."),
    ("code", "from models import CriticalSLRule\n"
             "rule = CriticalSLRule().fit(df.iloc[tr])\nprint(rule.formula())\n"
             "print(json.loads((TABLES/'physics_baseline.json').read_text())['test_crit_SL_MAE'],\n"
             "      'cm/s MAE on the held-out C2H4 blocks')"),
    ("md", "## The ordinal decomposition\n\n"
           "5 binary classifiers for P(regime > k), recombined with a monotone "
           "cumulative. The k = IV sub-model *is* the Task C model."),
    ("code", "from ordinal import OrdinalClassifier\nfrom models import make_pipeline\n"
             "from sklearn.tree import DecisionTreeClassifier\n"
             "cols_all = sorted(set(sum(FEATURE_SETS.values(), [])) | {'gamma','beta','Le','d_flame'})\n"
             "te_df = df.iloc[te].reset_index(drop=True)\n"
             "pipe = make_pipeline(OrdinalClassifier(DecisionTreeClassifier(max_depth=3,\n"
             "        class_weight='balanced', random_state=RANDOM_STATE)), 'physics', False)\n"
             "pipe.fit(d[cols_all], d.y_A)\n"
             "P = pipe.predict_proba(te_df[cols_all])\n"
             "pd.DataFrame(P, columns=REGIME_ORDER).round(3).head()"),
    ("md", "## Task-by-task results"),
    ("code", "for t in ['A','B','C']:\n"
             "    print('='*30, 'Task', t)\n"
             "    cols = [c for c in ['model','framing','test_accuracy','test_macro_f1',\n"
             "            'test_qwk','test_f1_positive','crit_SL_MAE'] if c in main.columns]\n"
             "    print(main[main.task==t][cols].sort_values('test_macro_f1', ascending=False).to_string(index=False))"),
    ("md", "## Ablation: does composition help? (it should not)"),
    ("code", "res[res.task=='A'].pivot_table(index='model', columns='feature_set',\n"
             "    values='test_qwk', aggfunc='max').round(3)"),
    ("md", "## Confusion matrix of the LOGO winner"),
    ("code", "print((TABLES/'confusion_matrices.txt').read_text().split('### ')[1][:800])"),
])

expl = notebook([
    ("md", "# 03 — Explainability\n\nThe brief asks for the model to be as "
           "explainable as possible, so every physical claim below has a figure "
           "behind it."),
    ("code", HEADER),
    ("code", "from IPython.display import Image\n"
             "import figures as F, explain as E\n"
             "res = pd.read_csv(TABLES/'metrics_all.csv')\n"
             "df = build_features(load_raw()); tr, te = fuel_holdout(df)"),
    ("md", "## 1. Decision-tree rule set for the paper's own question"),
    ("code", "print((TABLES/'tree_rules_taskC.txt').read_text())"),
    ("code", "Image(str(FIGURES/'fig07b_tree_taskC.png'))"),
    ("md", "## 2. Logistic-regression coefficients, signed\n\n"
           "Physical reading: S_L and σ should push toward higher regimes, Le "
           "toward lower ones."),
    ("code", "pd.read_csv(TABLES/'logreg_coefficients_taskC.csv')\\\n"
             "  .assign(abs_=lambda x: x.coefficient.abs())\\\n"
             "  .sort_values('abs_', ascending=False).drop(columns='abs_').round(3)"),
    ("code", "Image(str(FIGURES/'fig08_logreg_coefs.png'))"),
    ("md", "## 3. SHAP on the random forest"),
    ("code", "Image(str(FIGURES/'fig09_shap_bar.png'))"),
    ("code", "Image(str(FIGURES/'fig09_shap_beeswarm.png'))"),
    ("md", "## 4. Permutation importance, collinear group permuted together\n\n"
           "`Tb`, `sigma` and `gamma` are one feature in three costumes; "
           "permuting them individually splits the importance three ways and "
           "makes the whole group look weak."),
    ("code", "pd.read_csv(TABLES/'permutation_importance.csv').round(4)"),
    ("code", "Image(str(FIGURES/'fig10_perm_importance.png'))"),
    ("md", "## 5. The (S_L, Le) regime surface — the model's own Fig. 5\n\n"
           "Derived features (`d_flame`, `Fr`, `beta_Le`) are recomputed on the "
           "grid, so the sweep stays physically reachable. Markers are the "
           "experimental critical-S_L points."),
    ("code", "Image(str(FIGURES/'fig05_pdp_SL_Le.png'))"),
    ("md", "## 6. Predicted vs experimental critical S_L"),
    ("code", "pd.read_csv(TABLES/'critical_sl_by_config.csv')\\\n"
             "  .groupby('config').abs_error_censored.mean().sort_values().head(12).round(2)"),
    ("code", "Image(str(FIGURES/'fig06_crit_sl_pred_vs_exp.png'))"),
    ("code", "Image(str(FIGURES/'fig02_critical_sl_vs_Le.png'))"),
])

for name, nb in [("01_eda.ipynb", eda), ("02_models.ipynb", models),
                 ("03_explainability.ipynb", expl)]:
    nbf.write(nb, NB / name)
    print("wrote", NB / name)
