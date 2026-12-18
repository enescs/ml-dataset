"""Final report: merge classical (compare.py, seeds.py) and deep (deep.py) outputs, compute the shared statistics,
and draw the paper's figures.

Inputs (output/): results_u2venv_sklearn18.json (+ _testscores.npz)   sklearn rows, U6 environment
                  results_py311_sklearn191_cpu.json (+ _testscores.npz) MLP row, U7 environment (CPU)
                  seeds_u2venv_cpu.json, seeds_py311_cpu.json            seed study of RF / MLP
                  deep_results.json, deep_testscores.npz, cam_examples.npz, deep_variants.json, deep_variants_probs.npz
Outputs: output/final_summary.json, paper/fig_*.pdf
Run with the main environment (requirements-main.txt):  python analysis.py
"""
import json, os
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent; OUT, PAPER = ROOT / "output", ROOT / "paper"
PROJECT_DIR = Path(os.environ.get("PROJECT_DATA_DIR", ROOT / "data"))
SEED = 470
SK = json.load(open(OUT / "results_u2venv_sklearn18.json")); MLPJ = json.load(open(OUT / "results_py311_sklearn191_cpu.json"))
D = json.load(open(OUT / "deep_results.json"))
sk_npz, mlp_npz, deep_npz = (np.load(OUT / n, allow_pickle=False) for n in
                             ("results_u2venv_sklearn18_testscores.npz", "results_py311_sklearn191_cpu_testscores.npz", "deep_testscores.npz"))
y, group, box_area, te = deep_npz["y"], deep_npz["group"], deep_npz["box_area"], deep_npz["test_idx"]
paths = deep_npz["paths"]
assert (sk_npz["test_idx"] == te).all() and (mlp_npz["test_idx"] == te).all()
yt = y[te]

# ---------------- one table: method -> (week, predictions, scores, row) ----------------
FT = "Fine-tuned ResNet18 (lr 1e-4, 2 epochs)"
M = {}   # display name -> dict
for name, week in (("kNN (U2)", "U2"), ("Logistic regression (U3)", "U3*"), ("Decision tree (U4)", "U4"), ("Random forest (U5)", "U5"),
                   ("Gradient boosting (U5)", "U5"), ("SVM, RBF (U6)", "U6")):
    M[name.split(" (")[0]] = {"week": week, "pred": sk_npz["pred__" + name], "score": sk_npz["score__" + name], "row": SK["rows"][name]}
M["MLP"] = {"week": "U7", "pred": mlp_npz["pred__MLP 512-128-64 (U7)"], "score": mlp_npz["score__MLP 512-128-64 (U7)"],
            "row": MLPJ["rows"]["MLP 512-128-64 (U7)"]}
ft_score = deep_npz["score__" + FT]
M["Fine-tuned ResNet18"] = {"week": "U9", "pred": (ft_score >= 0.5).astype(int), "score": ft_score, "row": D["u9_rows"][FT]}
REF = {}  # reference rows (not part of the 8-method comparison)
for k, lab in (("Frozen ResNet18 embedding + LR", "Frozen ResNet18 + LR (U9)"), ("Raw pixels 32x32 + LR", "Raw 32x32 pixels + LR (U9)"),
               ("Oracle crop, fine-tuned ResNet18", "Oracle crop + fine-tuned ResNet18")):
    s = deep_npz["score__" + k]; REF[lab] = {"pred": (s >= 0.5).astype(int), "score": s}
for d in list(M.values()) + list(REF.values()):
    d["f1"] = f1_score(yt, d["pred"], average="macro")
assert abs(M["SVM, RBF"]["f1"] - 0.9824) < 1e-4 and abs(M["MLP"]["f1"] - 0.9901) < 1e-4 and abs(M["Fine-tuned ResNet18"]["f1"] - 0.9960) < 1e-4

# ---------------- group bootstrap over the 19 test videos (same draws as the progress report) ----------------
rng = np.random.default_rng(SEED); te_groups = np.unique(group[te]); by_g = {g: np.where(group[te] == g)[0] for g in te_groups}
ALL = {**M, **REF}; boots = {k: [] for k in ALL}; diff = {k: [] for k in ALL}
for _ in range(2000):
    pos = np.concatenate([by_g[g] for g in rng.choice(te_groups, len(te_groups), replace=True)])
    if yt[pos].min() == yt[pos].max(): continue
    v = {k: f1_score(yt[pos], ALL[k]["pred"][pos], average="macro") for k in ALL}
    for k in ALL: boots[k].append(v[k]); diff[k].append(v["Fine-tuned ResNet18"] - v[k])
for k in ALL:
    ALL[k]["ci95"] = np.percentile(boots[k], [2.5, 97.5]).tolist()
    ALL[k]["ft_minus_ci95"] = np.percentile(diff[k], [2.5, 97.5]).tolist()
    ALL[k]["p_ft_better"] = float(np.mean(np.array(diff[k]) > 0)); ALL[k]["p_tie"] = float(np.mean(np.array(diff[k]) == 0))

# ---------------- drone recall at a fixed false-alarm rate (read off the test ROC; threshold-free like AUC) ----------------
def tpr_at(score, fpr_max):
    fpr, tpr, _ = roc_curve(yt, score); return float(tpr[fpr <= fpr_max + 1e-12].max())
for k, d in ALL.items():
    d["tpr_at_fpr1"], d["tpr_at_fpr5"] = tpr_at(d["score"], 0.01), tpr_at(d["score"], 0.05)

# ---------------- rotation and seeds ----------------
rot_classical = {k.split(" (")[0]: SK["rows"][k]["rotated_folds"] for k in SK["rows"] if "rotated_folds" in SK["rows"][k] and "MLP" not in k}
rot_classical["MLP"] = MLPJ["rows"]["MLP 512-128-64 (U7)"]["rotated_folds"]
def rot_summary(runs):
    f = np.array([[r["macro_f1"] for r in runs if r["test_fold"] == t] for t in range(5)])   # 5 folds x 3 seeds
    return {"per_fold_mean": f.mean(1).tolist(), "per_fold_seed470": f[:, 0].tolist(), "mean": float(f.mean()), "sd_all_runs": float(f.std()),
            "sd_fold_means": float(f.mean(1).std()), "worst_fold_mean": float(f.mean(1).min()), "all": f.tolist()}
ROT_FT, ROT_CROP = rot_summary(D["rotation"]["whole"]), rot_summary(D["rotation"]["crop"])
for k in M:
    M[k]["rot"] = ROT_FT["per_fold_seed470"] if k == "Fine-tuned ResNet18" else rot_classical[k]
seeds = {"Random forest": json.load(open(OUT / "seeds_u2venv_cpu.json"))["rf"], "MLP": json.load(open(OUT / "seeds_py311_cpu.json"))["mlp"],
         "Fine-tuned ResNet18": [r["macro_f1"] for r in D["seeds_fold0"]]}

# ---------------- error analysis: per test video, and by object size ----------------
vid_ids = sorted(te_groups, key=lambda g: (-y[te][group[te] == g][0], -np.sum(group[te] == g)))   # drone videos first, largest first
VID = {"ids": [int(g) for g in vid_ids], "n": [int(np.sum(group[te] == g)) for g in vid_ids], "cls": [int(yt[group[te] == g][0]) for g in vid_ids]}
err_by_video = {k: [int((ALL[k]["pred"][group[te] == g] != yt[group[te] == g]).sum()) for g in vid_ids] for k in ALL}
ba = box_area[te]; q = np.nanquantile(ba, [1 / 3, 2 / 3])
size_bin = np.where(np.isnan(ba), -1, np.digitize(ba, q))   # 0 small, 1 medium, 2 large, -1 no box
err_by_size = {k: [float((ALL[k]["pred"][size_bin == b] != yt[size_bin == b]).mean()) for b in (0, 1, 2)] for k in ALL}
for k in ALL:
    ALL[k]["videos_with_errors"] = int(np.sum(np.array(err_by_video[k]) > 0))
    e = np.array(err_by_video[k]); ALL[k]["share_errors_top2_videos"] = float(np.sort(e)[-2:].sum() / max(e.sum(), 1))

summary = {"methods": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in d.items() if kk not in ("pred", "score")} for k, d in ALL.items()},
           "rotation_ft": ROT_FT, "rotation_crop": ROT_CROP, "rotation_classical": rot_classical,
           "seeds": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v))} for k, v in seeds.items()},
           "videos": VID, "err_by_video": err_by_video, "size_terciles": q.tolist(), "err_by_size": err_by_size,
           "size_bin_counts": [int((size_bin == b).sum()) for b in (0, 1, 2)],
           "deep": {k: D[k] for k in ("u9_rows", "pointing_game", "env", "boxes", "u9_reproduced")}}
summary["errors_ft"] = [{"path": str(paths[te[i]]), "y": int(yt[i]), "p_drone": float(ft_score[i]), "box_area": float(ba[i]), "video": int(group[te][i])}
                        for i in np.where(M["Fine-tuned ResNet18"]["pred"] != yt)[0]]
json.dump(summary, open(OUT / "final_summary.json", "w"), indent=2, default=float)

for k, d in ALL.items():
    r = d.get("row", {})
    print(f"{k:34s} F1 {d['f1']:.4f} CI [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] FT-this [{d['ft_minus_ci95'][0]:+.3f}, {d['ft_minus_ci95'][1]:+.3f}] "
          f"TPR@1% {d['tpr_at_fpr1']:.3f} @5% {d['tpr_at_fpr5']:.3f} | videos w/ err {d['videos_with_errors']} | err by size {np.round(err_by_size[k], 3)}")
print("rotation FT", np.round(ROT_FT["per_fold_mean"], 4), ROT_FT["mean"], "crop", np.round(ROT_CROP["per_fold_mean"], 4), ROT_CROP["mean"])

# ---------------- rotation: deep variants (deep_variants.py) + threshold-free view for the frozen-feature models ----------------
from scipy.sparse.csgraph import connected_components   # noqa: F401  (split itself comes from deep_testscores.npz)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
EMB = np.load(Path(os.environ.get("U2_CACHE", ROOT / "cache")) / "resnet18_raw32.npz")["emb"].astype(np.float32)
fold = deep_npz["fold"]
lr_sel = SK["lr_selected"]
FROZEN = {"SVM, RBF": lambda: Pipeline([("s", StandardScaler()), ("m", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=SEED))]),
          "Logistic regression": lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=lr_sel["C"], class_weight=None if lr_sel["class_weight"] == "None" else "balanced", max_iter=5000))]),
          "Random forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED)}
ROT_FROZEN = {}
for k, mk in FROZEN.items():
    res = []
    for t in range(5):
        m = mk().fit(EMB[fold != t], y[fold != t]); ts = fold == t
        s = m.decision_function(EMB[ts]) if hasattr(m, "decision_function") else m.predict_proba(EMB[ts])[:, 1]
        res.append({"macro_f1": float(f1_score(y[ts], m.predict(EMB[ts]), average="macro")), "auc": float(roc_auc_score(y[ts], s))})
    ROT_FROZEN[k] = res
    assert np.allclose([r["macro_f1"] for r in res], rot_classical[k]), k        # same numbers as compare.py's rotation
V = json.load(open(OUT / "deep_variants.json")); VP = np.load(OUT / "deep_variants_probs.npz")
assert V["full_matches_deep_py"]
def worst_video_share(t, prob):
    ts = np.where(fold == t)[0]; err = (prob >= 0.5).astype(int) != y[ts]
    if err.sum() == 0: return None
    return float(max(err[group[ts] == g].sum() for g in np.unique(group[ts])) / err.sum())
ROT_DEEP = {}
for k in ("full", "partial", "ens3"):
    runs = V[k]
    for r in runs:
        key = f"{k}_f{r['test_fold']}" + (f"_s{r['seed']}" if k != "ens3" else "")
        r["worst_video_share"] = worst_video_share(r["test_fold"], VP[key])
    f1 = np.array([r["macro_f1"] for r in runs]); auc = np.array([r["auc"] for r in runs])
    per_fold = [[r for r in runs if r["test_fold"] == t] for t in range(5)]
    ROT_DEEP[k] = {"mean": float(f1.mean()), "sd": float(f1.std()), "min": float(f1.min()), "auc_mean": float(auc.mean()), "auc_min": float(auc.min()),
                   "n_auc_ge_099": int((auc >= 0.99).sum()), "n_runs": len(runs),
                   "per_fold_f1": [[q["macro_f1"] for q in pf] for pf in per_fold], "per_fold_auc": [[q["auc"] for q in pf] for pf in per_fold],
                   "per_fold_mean": [float(np.mean([q["macro_f1"] for q in pf])) for pf in per_fold],
                   "worst_fold_mean": float(min(np.mean([q["macro_f1"] for q in pf]) for pf in per_fold)),
                   "worst_video_share_median": float(np.median([r["worst_video_share"] for r in runs if r["worst_video_share"] is not None])),
                   "big_failures": [{kk: r[kk] for kk in ("test_fold", "seed", "macro_f1", "auc", "missed_drones", "false_alarms", "worst_video_share")}
                                    for r in runs if r["macro_f1"] < 0.9]}
crop_runs = D["rotation"]["crop"]
ROT_DEEP["crop"] = {"mean": float(np.mean([r["macro_f1"] for r in crop_runs])), "sd": float(np.std([r["macro_f1"] for r in crop_runs])),
                    "auc_mean": float(np.mean([r["auc"] for r in crop_runs])),
                    "per_fold_f1": [[r["macro_f1"] for r in crop_runs if r["test_fold"] == t] for t in range(5)],
                    "per_fold_auc": [[r["auc"] for r in crop_runs if r["test_fold"] == t] for t in range(5)]}
for k in ROT_FROZEN:
    ROT_DEEP["frozen " + k] = {"mean": float(np.mean([r["macro_f1"] for r in ROT_FROZEN[k]])), "sd": float(np.std([r["macro_f1"] for r in ROT_FROZEN[k]])),
                               "auc_mean": float(np.mean([r["auc"] for r in ROT_FROZEN[k]])), "auc_min": float(np.min([r["auc"] for r in ROT_FROZEN[k]])),
                               "per_fold_f1": [r["macro_f1"] for r in ROT_FROZEN[k]], "per_fold_auc": [r["auc"] for r in ROT_FROZEN[k]]}
summary["rotation_deep_variants"] = ROT_DEEP
for k, v in ROT_DEEP.items():
    print(f"rotation {k:26s} F1 {v['mean']:.4f} ± {v['sd']:.4f} | AUC mean {v['auc_mean']:.4f}" + (f" | AUC>=0.99 in {v['n_auc_ge_099']}/{v['n_runs']} | worst-video share {v['worst_video_share_median']:.2f}" if "n_runs" in v else ""))

# ======================= figures =======================
BLUE, ORANGE, GRAY, LGRAY, INK, INK2 = "#257de0", "#f47230", "#8d8c87", "#d9d8d3", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.edgecolor": "#b9b8b2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
COLW, FULLW = 3.5, 7.16

def thumb(i, size=160):
    return np.asarray(Image.open(PROJECT_DIR / paths[i]).convert("RGB").resize((size, size), Image.BILINEAR))

def box_of(i):
    lp = (PROJECT_DIR / paths[i]).parent.parent / "labels" / (Path(paths[i]).stem + ".txt"); bs = []
    for line in open(lp):
        v = line.split()
        if len(v) < 5: continue
        v = np.array(v[1:], float)
        bs.append([v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2] if len(v) == 4 else [v[0::2].min(), v[1::2].min(), v[0::2].max(), v[1::2].max()])
    if not bs: return None
    b = np.array(bs); return [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()]

# ---- Fig. 1: sample frames (one per pseudo-video), annotated box drawn ----
rs = np.random.default_rng(SEED); picks = []
for c in (1, 0):
    gs = rs.choice(np.unique(group[y == c]), 4, replace=False)
    for g in gs:
        cand = np.where((group == g))[0]; picks.append(cand[len(cand) // 2])
fig, axs = plt.subplots(2, 4, figsize=(COLW, 1.95), dpi=300)
for ax, i in zip(axs.ravel(), picks):
    ax.imshow(thumb(i, 200)); b = box_of(i)
    if b is not None: ax.add_patch(Rectangle((b[0] * 200, b[1] * 200), (b[2] - b[0]) * 200, (b[3] - b[1]) * 200, fill=False, ec="#ffd400", lw=0.8))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
axs[0, 0].set_ylabel("drone", fontsize=8); axs[1, 0].set_ylabel("bird", fontsize=8)
fig.subplots_adjust(left=0.06, right=0.995, top=0.995, bottom=0.005, wspace=0.04, hspace=0.04); fig.savefig(PAPER / "fig_samples.pdf"); plt.close(fig)

# ---- Fig. 2: comparison on the held-out fold, CI over videos, rotation, seeds ----
order = sorted(M, key=lambda k: M[k]["f1"])
fig, ax = plt.subplots(figsize=(COLW, 2.9), dpi=300)
for i, k in enumerate(order):
    d = M[k]; col = ORANGE if k == "Fine-tuned ResNet18" else BLUE
    ax.plot(d["ci95"], [i, i], color=col, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter(d["rot"], np.full(5, i + 0.27), s=9, facecolor="none", edgecolor=GRAY, lw=0.7, zorder=3)
    if k in seeds: ax.scatter(seeds[k], np.full(len(seeds[k]), i - 0.27), s=12, marker="|", color=INK2, lw=0.7, zorder=3)
    ax.scatter([d["f1"]], [i], s=26, color=col, edgecolor="white", lw=1, zorder=4)
    ax.text(1.008, i, f"{d['f1']:.3f}", va="center", ha="left", fontsize=7.5, color=INK)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{k} ({M[k]['week']})" for k in order], fontsize=7.5)
ax.set_xlim(0.45, 1.0); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_xlabel("macro F1 (drone vs bird)")
ax.grid(axis="x", color="#ecebe6", lw=0.6); ax.set_axisbelow(True)
H = [ax.scatter([], [], s=26, color=BLUE, label="held-out fold 0"), plt.Line2D([], [], color=BLUE, lw=1.6, label="95% CI (videos)"),
     ax.scatter([], [], s=9, facecolor="none", edgecolor=GRAY, lw=0.7, label="each fold as test"),
     ax.scatter([], [], s=12, marker="|", color=INK2, lw=0.7, label="10 seeds, fold 0")]
ax.legend(handles=H, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=6.8, frameon=False, handletextpad=0.4, columnspacing=1)
fig.tight_layout(pad=0.3); fig.savefig(PAPER / "fig_comparison.pdf"); plt.close(fig)

# ---- Fig. 3: errors per test video (rows = methods, columns = the 19 test videos) ----
rows_v = [k for k in sorted(M, key=lambda k: -M[k]["f1"])]
E = np.array([[err_by_video[k][j] / VID["n"][j] for j in range(len(vid_ids))] for k in rows_v])
fig, ax = plt.subplots(figsize=(COLW, 2.15), dpi=300)
im = ax.imshow(E, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for r in range(E.shape[0]):
    for c in range(E.shape[1]):
        n = err_by_video[rows_v[r]][c]
        if n: ax.text(c, r, str(n), ha="center", va="center", fontsize=6.3, color="white" if E[r, c] > 0.55 else INK)
ax.set_yticks(range(len(rows_v))); ax.set_yticklabels(rows_v, fontsize=7.3)
ax.set_xticks(range(len(vid_ids))); ax.set_xticklabels([str(n) for n in VID["n"]], fontsize=6.2, rotation=90)
nd = sum(1 for c in VID["cls"] if c == 1)
ax.axvline(nd - 0.5, color=INK, lw=0.8)
ax.set_xlabel(f"test pseudo-videos (frames per video); left {nd}: drone, right {len(vid_ids) - nd}: bird", fontsize=7.2)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015); cb.ax.tick_params(labelsize=6.5); cb.set_label("error rate", fontsize=7); cb.outline.set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(PAPER / "fig_videos.pdf"); plt.close(fig)

# ---- Fig. 4: error examples with class activation maps (frozen embedding + LR vs fine-tuned) ----
C = np.load(OUT / "cam_examples.npz"); cam_ft, cam_fr = C["cam_ft"], C["cam_frozen"]
pos_of = {int(i): j for j, i in enumerate(te)}
ft_err = list(np.where(M["Fine-tuned ResNet18"]["pred"] != yt)[0])
svm_miss = [j for j in np.where((M["SVM, RBF"]["pred"] == 0) & (yt == 1))[0] if j not in ft_err]
svm_miss = sorted(svm_miss, key=lambda j: M["SVM, RBF"]["score"][j])[:2]
lr_fa = [j for j in np.where((ALL["Frozen ResNet18 + LR (U9)"]["pred"] == 1) & (yt == 0))[0] if j not in ft_err][:1]
correct_small = [j for j in np.argsort(np.nan_to_num(ba, nan=9)) if M["Fine-tuned ResNet18"]["pred"][j] == yt[j] and yt[j] == 1][:1]
cols = [(j, "FT error") for j in ft_err] + [(j, "SVM miss") for j in svm_miss] + [(j, "frozen-LR false alarm") for j in lr_fa] + [(j, "smallest drone, correct") for j in correct_small]
cols = cols[:6]
fig, axs = plt.subplots(3, len(cols), figsize=(FULLW, 3.75), dpi=300)
def overlay(ax, img, cam, sign):
    import torch, torch.nn.functional as Fn
    up = Fn.interpolate(torch.tensor(sign * cam)[None, None], size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    up = np.clip(up, 0, None); up = up / (up.max() + 1e-9)
    ax.imshow(img); ax.imshow(np.dstack([np.ones_like(up), 0.84 * np.ones_like(up), np.zeros_like(up), 0.75 * up ** 1.2]))   # yellow, opacity = CAM
for c, (j, tag) in enumerate(cols):
    i = te[j]; img = thumb(i, 224); b = box_of(i); sg = 1.0 if yt[j] == 1 else -1.0
    axs[0, c].imshow(img); overlay(axs[1, c], img, cam_fr[j], sg); overlay(axs[2, c], img, cam_ft[j], sg)
    for r in range(3):
        ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if b is not None: ax.add_patch(Rectangle((b[0] * 224, b[1] * 224), (b[2] - b[0]) * 224, (b[3] - b[1]) * 224, fill=False, ec="#00e0ff", lw=0.8, ls=(0, (3, 1.5))))
    p_svm = 1 / (1 + np.exp(-M["SVM, RBF"]["score"][j]))
    axs[0, c].set_title(f"({'abcdef'[c]}) {tag}\ntrue {'drone' if yt[j] else 'bird'}, FT p = {ft_score[j]:.2f}\nSVM m = {M['SVM, RBF']['score'][j]:+.2f}, " + (f"box {ba[j] * 100:.0f}%" if np.isfinite(ba[j]) else "no box"), fontsize=6.6, color=INK)
axs[0, 0].set_ylabel("frame", fontsize=7.5); axs[1, 0].set_ylabel("CAM, frozen + LR", fontsize=7.5); axs[2, 0].set_ylabel("CAM, fine-tuned", fontsize=7.5)
fig.subplots_adjust(left=0.035, right=0.995, top=0.88, bottom=0.005, wspace=0.04, hspace=0.04); fig.savefig(PAPER / "fig_errors.pdf"); plt.close(fig)
summary["fig_errors_columns"] = [{"test_pos": int(j), "tag": t, "path": str(paths[te[j]]), "y": int(yt[j]), "ft_p": float(ft_score[j]),
                                  "svm_margin": float(M["SVM, RBF"]["score"][j]), "box_area": float(ba[j]),
                                  "pointing_ft": float(C["pointing_ft"][j]), "pointing_frozen": float(C["pointing_frozen"][j])} for j, t in cols]

# ---- Fig. 5: the split change (weekly forms under the dataset's own split vs the group split) ----
own = {"kNN": 0.9977, "Logistic regression": 0.986, "Random forest": 0.9502, "Gradient boosting": 0.9114, "Decision tree": 0.7308}
grp = {k: M[k]["f1"] for k in own}
names = list(own)[::-1]
fig, ax = plt.subplots(figsize=(COLW, 1.75), dpi=300)
for i, n in enumerate(names):
    ax.annotate("", xy=(grp[n], i), xytext=(own[n], i), arrowprops=dict(arrowstyle="-|>", color="#b9b8b2", lw=1.1, shrinkA=4, shrinkB=4))
    ax.scatter([own[n]], [i], s=22, color=GRAY, edgecolor="white", lw=1, zorder=3); ax.scatter([grp[n]], [i], s=26, color=BLUE, edgecolor="white", lw=1, zorder=4)
    ax.text(1.008, i, f"{own[n]:.3f} \u2192 {grp[n]:.3f}", va="center", ha="left", fontsize=7, color=INK)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5); ax.set_xlim(0.7, 1.0); ax.set_ylim(-0.6, len(names) - 0.4)
ax.set_xlabel("test macro F1"); ax.grid(axis="x", color="#ecebe6", lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[ax.scatter([], [], s=22, color=GRAY, label="dataset's own split (U4/U5)"), ax.scatter([], [], s=26, color=BLUE, label="group split (this paper)")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.8, frameon=False)
fig.tight_layout(pad=0.3); fig.savefig(PAPER / "fig_split.pdf"); plt.close(fig)

# ---- Fig. 6: rotation per test fold, macro F1 (top) and ROC-AUC (bottom): frozen SVM vs the deep variants ----
AQUA = "#00b894"
SER = [("SVM on frozen embedding", BLUE, "o", lambda m: [[v] for v in ROT_DEEP["frozen SVM, RBF"]["per_fold_" + m]]),
       ("fine-tuned, all layers (U9)", ORANGE, "s", lambda m: ROT_DEEP["full"]["per_fold_" + m]),
       ("fine-tuned, layer4 + aug.", AQUA, "D", lambda m: ROT_DEEP["partial"]["per_fold_" + m]),
       ("oracle crop (upper bound)", GRAY, "^", lambda m: ROT_DEEP["crop"]["per_fold_" + m])]
fig, axs = plt.subplots(2, 1, figsize=(COLW, 3.1), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
for ax, metric, lo in ((axs[0], "f1", 0.58), (axs[1], "auc", 0.90)):
    for j, (lab, col, mk, get) in enumerate(SER):
        vals = get(metric); off = (j - 1.5) * 0.14
        for t, vs in enumerate(vals):
            ax.scatter(np.full(len(vs), t + off), vs, s=7, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot(np.arange(5) + off, [np.mean(vs) for vs in vals], color=col, lw=1.2, marker=mk, ms=3.2, mec="white", mew=0.5, zorder=3,
                ls=(0, (3, 1.5)) if "oracle" in lab else "-", label=lab)
    ax.set_ylim(lo, 1.005); ax.grid(axis="y", color="#ecebe6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("macro F1"); axs[1].set_ylabel("ROC-AUC")
axs[1].set_xticks(range(5)); axs[1].set_xticklabels([f"fold {t}" for t in range(5)]); axs[1].set_xlabel("test fold (rotation); dots = seeds 470, 0, 1, line = mean")
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.6, frameon=False, handlelength=2.2, columnspacing=1)
fig.tight_layout(pad=0.3, h_pad=0.4); fig.savefig(PAPER / "fig_rotation.pdf"); plt.close(fig)

json.dump(summary, open(OUT / "final_summary.json", "w"), indent=2, default=float)
print("figures written to", PAPER)
