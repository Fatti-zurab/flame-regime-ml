"""
Task C search: "is this mixture past its critical S_L?" -- the paper's own
question, and the one place a two-line physics formula currently ties every
classifier we have (93.2% accuracy, F1 0.914). This sweep asks whether ANY
configuration, given the physics-residual feature, can beat that.

Selection is by LeaveOneGroupOut over the 8 training blocks. The test fuel is
not touched here.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE as RS
from search_common import get_data, logo_evaluate, make_pipeline, FEATURE_VARIANTS, save


def main():
    d, X, y = get_data("C")
    rows = []

    def add(fam, clf, feats, scale, params):
        r = logo_evaluate(lambda: make_pipeline(clf, FEATURE_VARIANTS[feats], "C",
                                                scale=scale), d, X, y, "C")
        if r.get("ok"):
            rows.append(dict(family=fam, params=json.dumps(params),
                             features=feats, scale=scale, **r))

    for feats in FEATURE_VARIANTS:
        for dep in [1, 2, 3, 4]:
            for msl in [1, 2, 4]:
                add("tree", DecisionTreeClassifier(max_depth=dep, min_samples_leaf=msl,
                    class_weight="balanced", random_state=RS), feats, False,
                    dict(depth=dep, leaf=msl))
        for C in [0.03, 0.1, 0.3, 1, 3, 10, 30]:
            add("logreg", LogisticRegression(C=C, max_iter=5000,
                class_weight="balanced", random_state=RS), feats, True, dict(C=C))
            add("svc_rbf", SVC(C=C, gamma="scale", class_weight="balanced",
                random_state=RS), feats, True, dict(C=C))
            add("svc_lin", SVC(C=C, kernel="linear", class_weight="balanced",
                random_state=RS), feats, True, dict(C=C))
        for k in [3, 5, 7]:
            add("knn", KNeighborsClassifier(n_neighbors=k, weights="distance"),
                feats, True, dict(k=k))
        for dep in [3, 6, None]:
            add("rf", RandomForestClassifier(n_estimators=200, max_depth=dep,
                class_weight="balanced_subsample", random_state=RS, n_jobs=1),
                feats, False, dict(depth=dep))
            add("et", ExtraTreesClassifier(n_estimators=200, max_depth=dep,
                class_weight="balanced", random_state=RS, n_jobs=1),
                feats, False, dict(depth=dep))
        for lr in [0.05, 0.1]:
            for leaf in [3, 5]:
                add("histgb", HistGradientBoostingClassifier(learning_rate=lr,
                    max_leaf_nodes=leaf, min_samples_leaf=5, random_state=RS),
                    feats, False, dict(lr=lr, leaf=leaf))
        add("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            feats, True, dict(shrinkage="auto"))

    R = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
    save("taskC", rows)
    print(f"scored {len(R)} Task C configs")
    print(R.head(15)[["family", "features", "params", "cv_mean", "cv_std",
                      "cv_accuracy"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
