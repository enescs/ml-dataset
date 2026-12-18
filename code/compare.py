"""Part B summary: every weekly method (U2-U7) on the same group-aware split, same features, same metric.

Rebuilds the U2/U6/U7 split (pHash pseudo-videos, StratifiedGroupKFold(5, random_state=470), fold 0 = test),
re-runs each method with the hyperparameters from its weekly part_b_form.json, adds the missing linear model
(no U3 form exists), and writes results.json + figures for the report.
Run with the main environment (requirements-main.txt):  python compare.py
"""
import os, json, time, copy, random
from pathlib import Path
import numpy as np
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, recall_score
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SEED = 470
OUT = Path(__file__).resolve().parent.parent / "output"; OUT.mkdir(exist_ok=True)
PROJECT_DIR = Path(os.environ.get("PROJECT_DATA_DIR", Path(__file__).resolve().parent.parent / "data")); U2_CACHE = Path(os.environ.get("U2_CACHE", Path(__file__).resolve().parent.parent / "cache"))

# ---------------- data + split (identical to U6/U7 Part B) ----------------
paths = [p for s in ("valid", "test") for p in sorted((PROJECT_DIR / s / "images").glob("*.jpg"))]
y = np.array([int(p.name[0] == "D") for p in paths])
EMB = np.load(U2_CACHE / "resnet18_raw32.npz")["emb"].astype(np.float32); hashes = np.load(U2_CACHE / "phash.npy")
assert len(paths) == len(EMB) == len(hashes) == 2629
group, offset = np.full(len(y), -1), 0
for c in (0, 1):
    idx = np.where(y == c)[0]
    n_comp, lab = connected_components(np.bitwise_count(hashes[idx][:, None] ^ hashes[idx][None, :]) <= 12, directed=False)
    group[idx] = lab + offset; offset += n_comp
fold = np.zeros(len(y), dtype=int)
for f, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(EMB, y, group)):
    fold[idx] = f
for f in range(5):
    assert not set(group[fold == f]) & set(group[fold != f]), "pseudo-video crosses folds"
TE, DEV = fold == 0, fold != 0
split_info = {"frames": int(len(y)), "bird": int((y == 0).sum()), "drone": int(y.sum()), "pseudo_videos": int(len(set(group))),
              "dev": int(DEV.sum()), "test": int(TE.sum()), "test_videos": int(len(set(group[TE]))),
              "fold_sizes": [int((fold == f).sum()) for f in range(5)]}
print(split_info)

def scores(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]

def metrics(yt, pred, score):
    return {"macro_f1": f1_score(yt, pred, average="macro"), "accuracy": accuracy_score(yt, pred),
            "auc": roc_auc_score(yt, score), "drone_recall": recall_score(yt, pred, pos_label=1),
            "bird_recall": recall_score(yt, pred, pos_label=0), "errors": int((pred != yt).sum()),
            "missed_drones": int(((pred == 0) & (yt == 1)).sum()), "false_alarms": int(((pred == 1) & (yt == 0)).sum())}

def cv_dev(make, select_by="macro_f1"):
    f1s = []
    for f in (1, 2, 3, 4):
        tr, va = np.where(DEV & (fold != f))[0], np.where(fold == f)[0]
        m = make().fit(EMB[tr], y[tr]); f1s.append(f1_score(y[va], m.predict(EMB[va]), average="macro"))
    return float(np.mean(f1s)), float(np.std(f1s))

# ---------------- sklearn methods, weekly settings ----------------
SK = {
    "kNN (U2)": lambda: Pipeline([("s", StandardScaler()), ("p", PCA(32, random_state=SEED)), ("m", KNeighborsClassifier(9))]),
    "Decision tree (U4)": lambda: DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED),
    "Random forest (U5)": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "Gradient boosting (U5)": lambda: HistGradientBoostingClassifier(random_state=SEED),
    "SVM, RBF (U6)": lambda: Pipeline([("s", StandardScaler()), ("m", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=SEED))]),
}

# Linear model (U3): no weekly form exists, so select C / class_weight here by the same 4-fold group CV on dev
lr_grid = []
for C in (0.001, 0.01, 0.1, 1, 10):
    for cw in (None, "balanced"):
        mk = lambda C=C, cw=cw: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=C, class_weight=cw, max_iter=5000))])
        mu, sd = cv_dev(mk); lr_grid.append({"C": C, "class_weight": str(cw), "cv_macro_f1": mu, "cv_std": sd})
best_lr = max(lr_grid, key=lambda r: r["cv_macro_f1"])
print("LR grid best:", best_lr)
LR_C, LR_CW = best_lr["C"], (None if best_lr["class_weight"] == "None" else "balanced")
SK = {"kNN (U2)": SK["kNN (U2)"],
      "Logistic regression (U3)": lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=LR_C, class_weight=LR_CW, max_iter=5000))]),
      **{k: v for k, v in SK.items() if k != "kNN (U2)"}}

rows, preds, test_scores = {}, {}, {}
for name, mk in SK.items():
    cv_mu, cv_sd = cv_dev(mk)
    t0 = time.time(); m = mk().fit(EMB[DEV], y[DEV]); fit_s = time.time() - t0
    s = scores(m, EMB[TE]); p = m.predict(EMB[TE])
    rows[name] = {**metrics(y[TE], p, s), "cv_macro_f1": cv_mu, "cv_std": cv_sd, "fit_s": fit_s, "rule": "default (0.5 / margin 0)"}
    preds[name] = p; test_scores[name] = np.asarray(s, dtype=float)
    if name == "kNN (U2)":   # U2's own decision rule: threshold 0.56 chosen on pooled out-of-fold predictions
        p2 = (m.predict_proba(EMB[TE])[:, 1] >= 0.56).astype(int)
        rows["kNN (U2), OOF threshold 0.56"] = {**metrics(y[TE], p2, s), "cv_macro_f1": cv_mu, "cv_std": cv_sd, "fit_s": fit_s, "rule": "threshold 0.56 (U2 form)"}

# ---------------- MLP (U7 main setting, identical training loop) ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class MLP(nn.Module):
    def __init__(self, d, hidden=(128, 64), dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden[1], 1))
    def forward(self, x): return self.net(x).squeeze(1)

def loader(Z, yy, shuffle, batch=64):
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(torch.tensor(Z), torch.tensor(yy, dtype=torch.float32)), batch_size=batch, shuffle=shuffle, generator=g if shuffle else None)

def evaluate(model, dl, pw):
    model.eval(); total, probs = 0.0, []
    lf = nn.BCEWithLogitsLoss(pos_weight=pw.to(device), reduction="sum")
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device); lo = model(xb); total += lf(lo, yb).item(); probs.append(torch.sigmoid(lo).cpu())
    return total / len(dl.dataset), torch.cat(probs).numpy()

def train(model, tdl, vdl, pw, lr=1e-3, n_epoch=200, patience=4):
    model.to(device); opt = torch.optim.Adam(model.parameters(), lr=lr); lf = nn.BCEWithLogitsLoss(pos_weight=pw.to(device))
    best, wait, bw, be, hist = float("inf"), 0, None, 0, {"train": [], "val": []}
    for ep in range(n_epoch):
        model.train(); tot = 0.0
        for xb, yb in tdl:
            xb, yb = xb.to(device), yb.to(device); opt.zero_grad(); loss = lf(model(xb), yb); loss.backward(); opt.step(); tot += loss.item() * len(xb)
        vl, _ = evaluate(model, vdl, pw); hist["train"].append(tot / len(tdl.dataset)); hist["val"].append(vl)
        if vl < best: best, wait, bw, be = vl, 0, copy.deepcopy(model.state_dict()), ep + 1
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(bw); return be, hist

def fit_mlp(tr, va):
    sc = StandardScaler().fit(EMB[tr]); T = lambda X: sc.transform(X).astype(np.float32)
    pw = torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(), dtype=torch.float32)
    set_seed(SEED); m = MLP(EMB.shape[1])   # SEED read at call time, so seeds.py varies the initialisation too
    be, hist = train(m, loader(T(EMB[tr]), y[tr], True), loader(T(EMB[va]), y[va], False), pw)
    _, pv = evaluate(m, loader(T(EMB[va]), y[va], False), pw)
    ths = np.arange(0.05, 0.96, 0.01)
    thr = float(np.round(ths[int(np.argmax([f1_score(y[va], (pv >= t).astype(int), average="macro") for t in ths]))], 2))
    return m, T, pw, thr, be, hist

def mlp_probs(m, T, X):
    m.eval()
    with torch.no_grad(): return torch.sigmoid(m(torch.tensor(T(X)).to(device))).cpu().numpy().astype(float)

cv = []
for f in (1, 2, 3, 4):
    tr, va = np.where(DEV & (fold != f))[0], np.where(fold == f)[0]
    m, T, pw, thr, be, _ = fit_mlp(tr, va); cv.append(f1_score(y[va], (mlp_probs(m, T, EMB[va]) >= 0.5).astype(int), average="macro"))
tr, va = np.where(DEV & (fold != 1))[0], np.where(fold == 1)[0]
t0 = time.time(); m, T, pw, thr, be, mlp_hist = fit_mlp(tr, va); fit_s = time.time() - t0
pt = mlp_probs(m, T, EMB[TE]); p = (pt >= thr).astype(int)
rows["MLP 512-128-64 (U7)"] = {**metrics(y[TE], p, pt), "cv_macro_f1": float(np.mean(cv)), "cv_std": float(np.std(cv)), "fit_s": fit_s,
                               "rule": f"threshold {thr:.2f} (tuned on fold 1)", "best_epoch": be,
                               "macro_f1_at_0.5": f1_score(y[TE], (pt >= 0.5).astype(int), average="macro")}
preds["MLP 512-128-64 (U7)"] = p; test_scores["MLP 512-128-64 (U7)"] = pt
for k, r in rows.items():
    print(f"{k:34s} F1 {r['macro_f1']:.4f} acc {r['accuracy']:.4f} AUC {r['auc']:.4f} err {r['errors']:3d} "
          f"(missed drones {r['missed_drones']}, false alarms {r['false_alarms']}) CV {r['cv_macro_f1']:.4f}±{r['cv_std']:.4f}")

# ---------------- group bootstrap over the 19 test pseudo-videos ----------------
rng = np.random.default_rng(SEED); te_idx = np.where(TE)[0]; te_groups = np.unique(group[TE])
by_g = {g: te_idx[group[te_idx] == g] for g in te_groups}
B = 2000; boots = {k: [] for k in preds}; diff_vs = {k: [] for k in preds}
for _ in range(B):
    ids = np.concatenate([by_g[g] for g in rng.choice(te_groups, len(te_groups), replace=True)])
    yt = y[ids]
    if yt.min() == yt.max(): continue
    pos = np.searchsorted(te_idx, ids)
    vals = {k: f1_score(yt, preds[k][pos], average="macro") for k in preds}
    for k in preds: boots[k].append(vals[k]); diff_vs[k].append(vals["MLP 512-128-64 (U7)"] - vals[k])
for k in preds:
    rows[k]["ci95"] = [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]
    d = np.array(diff_vs[k]); rows[k]["mlp_minus_this_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

# ---------------- robustness: rotate the test fold (hyperparameters kept fixed) ----------------
rot = {k: [] for k in preds}
for t in range(5):
    dv, ts = fold != t, fold == t
    for name, mk in SK.items():
        mm = mk().fit(EMB[dv], y[dv]); rot[name].append(f1_score(y[ts], mm.predict(EMB[ts]), average="macro"))
    sf = (t + 1) % 5
    tr, va = np.where(dv & (fold != sf))[0], np.where(fold == sf)[0]
    mm, TT, _, th, _, _ = fit_mlp(tr, va); rot["MLP 512-128-64 (U7)"].append(f1_score(y[ts], (mlp_probs(mm, TT, EMB[ts]) >= th).astype(int), average="macro"))
for k in rot:
    rows[k]["rotated_folds"] = [float(v) for v in rot[k]]
    print(f"{k:34s} rotated folds {np.round(rot[k], 3)} mean {np.mean(rot[k]):.3f} ± {np.std(rot[k]):.3f}")

json.dump({"split": split_info, "lr_grid": lr_grid, "lr_selected": best_lr, "rows": rows,
           "mlp_history": mlp_hist, "device": str(device)},
          open(OUT / os.environ.get("RESULTS_NAME", "results.json"), "w"), indent=2, default=float)
# final report: per-frame test-fold scores and predictions, for error analysis and recall at a fixed false-alarm rate
np.savez(OUT / os.environ.get("RESULTS_NAME", "results.json").replace(".json", "_testscores.npz"), test_idx=np.where(TE)[0],
         **{"pred__" + k: v for k, v in preds.items()}, **{"score__" + k: v for k, v in test_scores.items()})
print("written", os.environ.get("RESULTS_NAME", "results.json"))
