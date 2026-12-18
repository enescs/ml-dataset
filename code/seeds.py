"""Seed study: how much do the stochastic models move with the random seed alone (same split, same settings)?"""
import os, sys, json, numpy as np, sklearn
sys.argv = [sys.argv[0]]
os.environ["SKIP_MAIN"] = "1"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare.py")).read()
src = src.split("# ---------------- sklearn methods")[0] + src.split("# ---------------- MLP (U7 main setting, identical training loop) ----------------")[1].split("cv = []")[0]
exec(src)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
res = {"sklearn": sklearn.__version__, "torch": torch.__version__, "device": str(device), "rf": [], "mlp": []}
for s in range(10):
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=s).fit(EMB[DEV], y[DEV])
    res["rf"].append(f1_score(y[TE], m.predict(EMB[TE]), average="macro"))
    SEED = s
    tr, va = np.where(DEV & (fold != 1))[0], np.where(fold == 1)[0]
    mm, T, _, thr, _, _ = fit_mlp(tr, va)
    res["mlp"].append(f1_score(y[TE], (mlp_probs(mm, T, EMB[TE]) >= thr).astype(int), average="macro"))
    print(s, round(res["rf"][-1], 4), round(res["mlp"][-1], 4))
for k in ("rf", "mlp"): print(k, "mean %.4f std %.4f min %.4f max %.4f" % (np.mean(res[k]), np.std(res[k]), min(res[k]), max(res[k])))
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", os.environ.get("SEEDS_NAME", "seeds.json")), "w"), indent=2)
