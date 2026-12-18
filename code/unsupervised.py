"""Final report: the U10 clustering of the project data, as a stand-alone script (same code path as the U10 notebook Part B).

All 2629 frames, L2-normalised 512-d ResNet18 embedding (U2 cache); labels and the pseudo-video id are used only to judge.
k-means (n_init=10, random_state=470) sweep k = 2..15 with silhouette; k = 2: k-means and Ward; raw 32x32 pixels as a control.
Writes output/unsupervised.json.   Run with the main environment (requirements-main.txt):  python unsupervised.py
"""
import os, json
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score as ari, normalized_mutual_info_score as nmi

SEED = 470
OUT = Path(__file__).resolve().parent.parent / "output"
PROJECT_DIR = Path(os.environ.get("PROJECT_DATA_DIR", Path(__file__).resolve().parent.parent / "data")); U2_CACHE = Path(os.environ.get("U2_CACHE", Path(__file__).resolve().parent.parent / "cache"))
paths = [p for s in ("valid", "test") for p in sorted((PROJECT_DIR / s / "images").glob("*.jpg"))]
y = np.array([int(p.name[0] == "D") for p in paths])
cache = np.load(U2_CACHE / "resnet18_raw32.npz"); hashes = np.load(U2_CACHE / "phash.npy")
EMB, PIX = cache["emb"].astype(np.float32), cache["pix"].astype(np.float32)
group, offset = np.full(len(y), -1), 0
for c in (0, 1):
    idx = np.where(y == c)[0]
    n_comp, lab = connected_components(np.bitwise_count(hashes[idx][:, None] ^ hashes[idx][None, :]) <= 12, directed=False)
    group[idx] = lab + offset; offset += n_comp
assert len(set(group)) == 89
Z = normalize(EMB)

def purity(cl):
    return sum(np.bincount(y[cl == c]).max() for c in np.unique(cl)) / len(y)

sweep = []
for k in range(2, 16):
    lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z)
    sweep.append({"k": k, "silhouette": float(silhouette_score(Z, lab)), "ARI_class": float(ari(y, lab)), "ARI_video": float(ari(group, lab))})
best = max(sweep, key=lambda r: r["silhouette"])
res = {"sweep": sweep, "silhouette_best": best, "k2": {}}
for name, alg in (("k-means", KMeans(n_clusters=2, n_init=10, random_state=SEED)), ("ward", AgglomerativeClustering(n_clusters=2, linkage="ward"))):
    lab = alg.fit_predict(Z)
    res["k2"][name] = {"ARI": float(ari(y, lab)), "NMI": float(nmi(y, lab)), "silhouette": float(silhouette_score(Z, lab)), "purity": float(purity(lab))}
pl = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(PIX)
res["raw_pixels_k2"] = {"ARI": float(ari(y, pl)), "NMI": float(nmi(y, pl))}
for k, v in res["k2"].items(): print(k, {kk: round(vv, 4) for kk, vv in v.items()})
print("silhouette best", best, "| raw pixels", res["raw_pixels_k2"])
json.dump(res, open(OUT / "unsupervised.json", "w"), indent=2)
