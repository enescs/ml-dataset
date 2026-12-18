"""Leakage check: re-select the decision tree's depth / class_weight by group CV on the development folds only."""
import os, sys, json, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare.py")).read().split("# ---------------- sklearn methods")[0]
exec(src)
from sklearn.tree import DecisionTreeClassifier
grid = []
for d in (2, 3, 4, 5, 6, 8, 10, 12, None):
    for cw in (None, "balanced"):
        mu, sd = cv_dev(lambda d=d, cw=cw: DecisionTreeClassifier(max_depth=d, class_weight=cw, random_state=SEED))
        grid.append({"max_depth": d, "class_weight": str(cw), "cv_macro_f1": mu, "cv_std": sd})
best = max(grid, key=lambda r: r["cv_macro_f1"])
m = DecisionTreeClassifier(max_depth=best["max_depth"], class_weight=None if best["class_weight"] == "None" else "balanced", random_state=SEED).fit(EMB[DEV], y[DEV])
res = metrics(y[TE], m.predict(EMB[TE]), m.predict_proba(EMB[TE])[:, 1])
for r in sorted(grid, key=lambda r: -r["cv_macro_f1"])[:6]: print(r)
print("selected", best, "test", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
json.dump({"grid": grid, "selected": best, "test": res}, open(OUT / "tree_dev_cv.json", "w"), indent=2, default=float)
