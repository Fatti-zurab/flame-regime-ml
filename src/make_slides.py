"""
Build report/slides.pptx -- the ~10-slide checkpoint deck. Numbers come from
results/tables/, figures from results/figures/.

Run:  python src/make_slides.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, FIGURES, REPORT

ACCENT = RGBColor(0x1C, 0x7E, 0xD6)
DARK = RGBColor(0x21, 0x25, 0x29)
W, H = Inches(13.333), Inches(7.5)

PRETTY = {"majority": "Majority", "SL_stump": "S_L stump",
          "decision_tree": "Decision tree", "logistic": "Logistic regression",
          "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
          "mlp": "MLP neural net",
          "random_forest_unweighted": "Random forest (unweighted)"}


def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def title_bar(slide, text, sub=None):
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), W - Inches(1.1), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(28), True, DARK
    if sub:
        q = tb.text_frame.add_paragraph()
        q.text = sub
        q.font.size, q.font.color.rgb = Pt(13), ACCENT


def bullets(slide, items, left=0.6, top=1.5, width=6.0, size=15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width),
                                  H - Inches(top + 0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (txt, lvl) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " if lvl == 0 else "– ") + txt
        p.level = lvl
        p.font.size = Pt(size if lvl == 0 else size - 2)
        p.font.color.rgb = DARK if lvl == 0 else RGBColor(0x55, 0x5B, 0x62)
        p.space_after = Pt(7)


def picture(slide, name, left, top, width):
    p = FIGURES / name
    if p.exists():
        slide.shapes.add_picture(str(p), Inches(left), Inches(top), width=Inches(width))


def table(slide, df, left, top, width, height, fontsize=10):
    rows, cols = df.shape[0] + 1, df.shape[1]
    shp = slide.shapes.add_table(rows, cols, Inches(left), Inches(top),
                                 Inches(width), Inches(height)).table
    for j, c in enumerate(df.columns):
        cell = shp.cell(0, j)
        cell.text = str(c)
        cell.text_frame.paragraphs[0].font.size = Pt(fontsize)
        cell.text_frame.paragraphs[0].font.bold = True
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            cell = shp.cell(i, j)
            cell.text = f"{v:.3f}" if isinstance(v, float) else str(v)
            cell.text_frame.paragraphs[0].font.size = Pt(fontsize)


def main():
    res = pd.read_csv(TABLES / "metrics_all.csv")
    base = json.loads((TABLES / "physics_baseline.json").read_text())
    crit = pd.read_csv(TABLES / "critical_sl_by_config.csv")
    ma = json.loads((TABLES / "ma_imputation.json").read_text())

    main_res = res[res.feature_set == "physics"]
    realA = main_res[(main_res.task == "A")
                     & (~main_res.model.isin(["majority", "SL_stump"]))]
    bestA = realA.sort_values("cv_qwk_mean", ascending=False).iloc[0]
    mlpA = realA[realA.model == "mlp"].sort_values("cv_qwk_mean").iloc[-1]
    # Derived, never asserted: the blueprint predicted the network would lose.
    if mlpA.test_qwk > bestA.test_qwk:
        mlp_line = (f"The MLP posts the best held-out numbers (QWK "
                    f"{mlpA.test_qwk:.3f} vs {bestA.test_qwk:.3f}) but is NOT "
                    f"the LOGO winner \u2014 selecting it on the test set "
                    f"would be peeking")
    else:
        mlp_line = (f"The MLP loses (QWK {mlpA.test_qwk:.3f} vs "
                    f"{bestA.test_qwk:.3f}). At n = 93 that is the correct "
                    f"outcome and we report it as measured")
    bestA_crit = crit[crit.config == f"A|physics|{bestA.model}|{bestA.framing}"]
    realC = main_res[(main_res.task == "C")
                     & (~main_res.model.isin(["majority", "SL_stump"]))]
    bestC = realC.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 title
    s = _blank(prs)
    title_bar(s, "Flame Stability Regime Classification",
              "Dubey et al., Combustion and Flame 216 (2020) 326–337  ·  "
              "Objective 1: 6-class regime prediction across an unseen fuel")
    bullets(s, [
        ("137 mixtures, 12 experimental blocks, 6 ordered instability regimes", 0),
        ("Train on CH₄ + C₃H₈ (93 rows) — test on C₂H₄ (44 rows), never seen", 0),
        ("Headline: the model reproduces the paper's critical-Sₔ law on the "
         "held-out fuel", 0),
    ], top=2.4, width=11.5, size=17)

    # 2 the six regimes
    s = _blank(prs)
    title_bar(s, "Six regimes, and they are ORDERED",
              "predicting IV when the truth is V is a near-miss; predicting I is a disaster")
    table(s, pd.DataFrame({
        "Regime": ["I", "II", "III", "IV", "V", "VI"],
        "Behaviour": ["curved flame, no acoustics",
                      "curved flame vibrating (primary instability)",
                      "vibrating FLAT flame, survives to tube end",
                      "flat flame forms, then corrugates → turbulent",
                      "complete instability — flat flame never forms",
                      "as V, via higher harmonic modes"],
        "Flat flame?": ["no", "no", "yes", "yes, then lost", "no", "no"]}),
        0.7, 1.7, 12.0, 3.4, fontsize=13)
    bullets(s, [("The ordering is the single most important structural fact "
                 "about the target — every metric we report respects it", 0)],
            top=5.5, width=12.0, size=14)

    # 3 dataset + validation
    s = _blank(prs)
    title_bar(s, "The dataset is the paper's Appendix — and it is validated",
              "7 physics checks, all passing, re-asserted as unit tests")
    bullets(s, [
        ("mole fractions sum to 1 (max dev 0.0010)", 0),
        ("φ recovered from composition (max dev 0.022)", 0),
        ("ρ_u matches ideal gas law at 298 K / 1 atm (max 0.22 %)", 0),
        ("S_L strictly increasing in every block; Le constant to 6.8 %", 0),
        ("second-difference typo scan; 12 block-mean Le values reproduce "
         "the Fig. 5 axis exactly", 0),
        ("Markstein number imputed from Eq. (7): R² = %.3f" % ma["r2"], 0),
    ], top=1.6, width=5.6, size=14)
    picture(s, "fig01_regime_map.png", 5.9, 1.5, 7.1)

    # 4 the split
    s = _blank(prs)
    title_bar(s, "Cross-fuel split: a genuine generalisation test",
              "interpolation in physics space, extrapolation in chemistry space")
    bullets(s, [
        ("Train CH₄ + C₃H₈ (93) · Test C₂H₄ (44)", 0),
        ("C₂H₄'s Le range 0.80–1.34 sits INSIDE the training range 0.76–1.86", 1),
        ("Passing it means the model keyed on Le / S_L / σ, not on fuel identity", 1),
        ("Inside training: LeaveOneGroupOut over the 8 blocks", 0),
        ("Random K-fold is forbidden — rows inside a block differ by one "
         "2.5 cm/s step and are near-duplicates", 1),
        ("A unit test asserts random K-fold scores HIGHER than LOGO: that gap "
         "is the leak we refuse to take", 1),
        ("The test fuel is scored once, after LOGO fixes every hyperparameter", 0),
    ], top=1.6, width=12.0, size=15)

    # 5 features
    s = _blank(prs)
    title_bar(s, "Features: fuel-agnostic by construction",
              "physics in, fuel fingerprints out")
    table(s, pd.DataFrame({
        "Feature": ["S_L", "Le", "β", "σ, γ", "d = D/S_L", "Fr = S_L³/(gD)",
                    "β_Le = ½β(Le−1)/Le", "Ma, L_M", "φ, is_CO2"],
        "Why": ["primary instability driver", "the paper's central variable",
                "Zeldovich number", "gas expansion → Darrieus–Landau",
                "flame thickness", "buoyancy vs burning, Eq. (4)",
                "the paper's OWN correction term, Eq. (17) ← injected domain knowledge",
                "Markstein number/length (50 % imputed via Eq. 7)",
                "mixture setting; CO₂ has a strong effect per Fig. 6"]}),
        0.7, 1.7, 12.0, 4.0, fontsize=12)
    bullets(s, [("Excluded: fuel, mixture_id, mole fractions — the last return "
                 "only as an ablation, and they hurt transfer", 0)],
            top=6.1, width=12.0, size=13)

    # 6 model lineup + Task A results
    s = _blank(prs)
    title_bar(s, "Task A — 6-class regime on the held-out fuel",
              "accuracy understates this badly; lead with the ordinal metrics")
    d = main_res[main_res.task == "A"].copy()
    d["Model"] = d.model.map(PRETTY) + d.framing.map(
        {"ordinal": " (ord)", "plain": ""})
    d = d.sort_values("test_qwk", ascending=False)[
        ["Model", "test_accuracy", "test_macro_f1", "test_mae",
         "test_off_by_one", "test_qwk"]]
    d.columns = ["Model", "Acc", "Macro-F1", "MAE", "Off-by-1", "QWK"]
    table(s, d.head(9), 0.6, 1.6, 6.6, 4.6, fontsize=10)
    picture(s, "fig03_confusion_taskA.png", 7.6, 1.7, 5.2)
    bullets(s, [(f"Winner {PRETTY[bestA.model]} ({bestA.framing}): QWK "
                 f"{bestA.test_qwk:.3f}, MAE {bestA.test_mae:.2f} regimes, "
                 f"{bestA.test_off_by_one:.0%} within one regime", 0)],
            top=6.4, width=12.0, size=14)

    # 7 THE headline
    s = _blank(prs)
    title_bar(s, "★ The critical-S_L result — our version of Fig. 6",
              "the number that is directly comparable to the paper's own theory")
    bullets(s, [
        (base["formula"], 0),
        (f"+{base['coef']['Le']:.2f} on Le → higher Le needs a higher S_L to "
         f"destabilise (Fig. 6, finding 1)", 1),
        (f"{base['coef']['is_CO2']:.2f} on is_CO2 → CO₂ destabilises at equal Le "
         f"(Fig. 6, finding 2)", 1),
        ("Both recovered from data by a fit that never saw ethylene", 1),
        (f"Held-out C₂H₄ critical-S_L MAE: physics rule "
         f"{base['test_crit_SL_MAE']:.2f} cm/s · "
         f"{PRETTY[bestA.model]} {bestA_crit.abs_error_censored.mean():.2f} cm/s", 0),
        ("Experimental resolution is ±1.25 cm/s on a 2.5 cm/s sweep", 1),
    ], top=1.6, width=6.4, size=14)
    picture(s, "fig02_critical_sl_vs_Le.png", 7.0, 1.6, 5.9)

    # 8 tasks B and C
    s = _blank(prs)
    title_bar(s, "Tasks B and C — the physically clean questions",
              "B: can a flat flame be stabilised?   C: is the mixture past critical S_L?")
    for task, left, cols in [("B", 0.6, ["test_accuracy", "test_macro_f1", "test_qwk"]),
                             ("C", 6.9, ["test_accuracy", "test_macro_f1",
                                         "test_f1_positive"])]:
        t = main_res[main_res.task == task].copy()
        t["Model"] = t.model.map(PRETTY) + t.framing.map(
            {"ordinal": " (ord)", "plain": ""})
        t = t.sort_values(cols[1], ascending=False)[["Model"] + cols]
        t.columns = ["Model"] + [c.replace("test_", "") for c in cols]
        table(s, t.head(8), left, 1.9, 5.9, 4.0, fontsize=10)
    bullets(s, [(f"Task C best: {PRETTY[bestC.model]} — accuracy "
                 f"{bestC.test_accuracy:.3f}, F1(≥V) {bestC.test_f1_positive:.3f}. "
                 f"This is literally the paper's scientific question.", 0)],
            top=6.2, width=12.0, size=14)

    # 9 explainability
    s = _blank(prs)
    title_bar(s, "Explainability", "every physical claim has a figure behind it")
    picture(s, "fig07b_tree_taskC.png", 0.4, 1.5, 6.3)
    picture(s, "fig05_pdp_SL_Le.png", 7.0, 1.5, 5.9)
    bullets(s, [("Left: depth-3 rule set for 'regime ≥ V'.  "
                 "Right: the model's own (S_L, Le) regime surface with the "
                 "experimental critical-S_L points overlaid.", 0)],
            top=5.9, width=12.4, size=13)

    s = _blank(prs)
    title_bar(s, "Explainability — what the model keyed on")
    picture(s, "fig09_shap_bar.png", 0.5, 1.5, 6.1)
    picture(s, "fig10_perm_importance.png", 6.9, 1.5, 6.0)
    bullets(s, [("The collinear {T_b, σ, γ} trio is permuted TOGETHER — "
                 "otherwise its importance is split three ways and the whole "
                 "group looks weak.", 0)], top=5.9, width=12.4, size=13)

    # 10 limitations
    s = _blank(prs)
    title_bar(s, "Limitations, stated up front", "and what comes next")
    bullets(s, [
        ("93 training rows, 6 classes — ±~7 % on test accuracy; we report LOGO "
         "mean ± std across blocks, and the std is large", 0),
        ("Regimes I and II have 7 and 8 training rows; their per-class metrics "
         "are close to meaningless", 0),
        ("Three blocks are non-monotonic in S_L (mixtures 58, 101, 124) — "
         "Regime III reappears above Regime IV at high Le", 0),
        ("The paper reports the same behaviour; it is real physics, not label "
         "noise, and we did not tune it away", 1),
        (mlp_line, 0),
        ("sklearn's MLP cannot take class weights, so it is the only model on "
         "an unbalanced objective \u2014 an advantage on QWK/MAE/accuracy. "
         "The unweighted random-forest control quantifies it", 1),
        ("Next: Objective 2 — ignition-delay regression on the separate dataset", 0),
    ], top=1.6, width=12.2, size=15)

    out = REPORT / "slides.pptx"
    prs.save(out)
    print("wrote", out, f"({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
