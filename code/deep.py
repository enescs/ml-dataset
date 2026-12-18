"""Final report, deep stage: fine-tuned ResNet18 on the Drone vs Bird frames, on the same group split as compare.py.

What it runs (all on the GPU of the U2 venv: python 3.12, torch 2.6.0+cu124, torchvision 0.21, sklearn 1.8.0):
  1. U9 main setting (AdamW lr 1e-4, wd 0.01, batch 32, 2 epochs, h-flip), train folds 2-4, select on fold 1,
     score fold 0 once, seed 470 -> must reproduce the U9 form (macro F1 0.996, 2 errors).
  2. The U9 alternatives (lr 1e-3, 5 epochs, 300 training frames) and the two U9 reference rows
     (raw 32x32 pixels + LR, frozen ResNet18 embedding + LR).
  3. Seed study: seeds 0-9 on fold 0 (same as the progress-report seed study for RF / MLP).
  4. Rotation: every fold t in turn is the test set, fold (t+1) % 5 the validation fold, the other 3 train; seeds 470, 0, 1.
  5. Oracle-crop variant (promised in the progress report): the annotated box (union, padded 25 %) is cut out of the
     640x640 frame and resized to 224x224. It uses the label boxes at test time, so it is an upper bound, not a deployable model.
  6. Class activation maps (CAM = Grad-CAM for a GAP + linear head) of the main model and of the frozen embedding + LR
     on the fold-0 frames, and the pointing game: is the CAM maximum inside the annotated box?
Writes output/deep_results.json, output/deep_testscores.npz, output/cam_examples.npz.
Run with the main environment (requirements-main.txt):  python deep.py
"""
import os, json, time, random
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize as l2_normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

SEED = 470
OUT = Path(__file__).resolve().parent.parent / "output"; OUT.mkdir(exist_ok=True)
PROJECT_DIR = Path(os.environ.get("PROJECT_DATA_DIR", Path(__file__).resolve().parent.parent / "data")); U2_CACHE = Path(os.environ.get("U2_CACHE", Path(__file__).resolve().parent.parent / "cache"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=SEED):                       # identical to the U9 notebook
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# ---------------- data + split (identical to compare.py / U2 / U6 / U7 / U9) ----------------
paths = [p for s in ("valid", "test") for p in sorted((PROJECT_DIR / s / "images").glob("*.jpg"))]
y = np.array([int(p.name[0] == "D") for p in paths])
cache = np.load(U2_CACHE / "resnet18_raw32.npz"); PIX = cache["pix"].astype(np.float32); hashes = np.load(U2_CACHE / "phash.npy")
assert len(paths) == len(PIX) == len(hashes) == 2629
group, offset = np.full(len(y), -1), 0
for c in (0, 1):
    idx = np.where(y == c)[0]
    n_comp, lab = connected_components(np.bitwise_count(hashes[idx][:, None] ^ hashes[idx][None, :]) <= 12, directed=False)
    group[idx] = lab + offset; offset += n_comp
fold = np.zeros(len(y), dtype=int)
for f, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(PIX, y, group)):
    fold[idx] = f
for f in range(5):
    assert not set(group[fold == f]) & set(group[fold != f]), "pseudo-video crosses folds"
assert len(set(group)) == 89 and (fold == 0).sum() == 526
print(f"frames {len(y)} | pseudo-videos {len(set(group))} | fold sizes {np.bincount(fold).tolist()} | device {device}")

# ---------------- annotated boxes (YOLO: class cx cy w h, or a polygon x1 y1 x2 y2 ...); the class id is not used ----------------
def union_box(label_path):
    boxes = []
    for line in open(label_path):
        v = line.split()
        if len(v) < 5: continue
        v = np.array(v[1:], float)
        if len(v) == 4: boxes.append([v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2])
        else: boxes.append([v[0::2].min(), v[1::2].min(), v[0::2].max(), v[1::2].max()])
    if not boxes: return None
    b = np.array(boxes); return np.clip([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()], 0, 1)
BOX = [union_box(p.parent.parent / "labels" / (p.stem + ".txt")) for p in paths]
has_box = np.array([b is not None for b in BOX])
box_area = np.array([(b[2] - b[0]) * (b[3] - b[1]) if b is not None else np.nan for b in BOX])
print(f"frames with a box {has_box.sum()} | median box area {np.nanmedian(box_area):.3f} of the frame")

# ---------------- images: whole frame and oracle crop, 224x224 uint8 in memory ----------------
IMG = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
to_input = lambda xb: ((xb.float() / 255) - MEAN) / STD
def crop(im, b, pad=0.25):
    if b is None: return im
    W, H = im.size; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(b[2] - b[0], b[3] - b[1]) * (1 + 2 * pad); s = max(s, 32 / W)          # square, at least 32 px
    return im.crop((int((cx - s / 2) * W), int((cy - s / 2) * H), int(np.ceil((cx + s / 2) * W)), int(np.ceil((cy + s / 2) * H))))
t0 = time.time(); whole, crops = [], []
for p, b in zip(paths, BOX):
    im = Image.open(p).convert("RGB")
    whole.append(np.asarray(im.resize((IMG, IMG), Image.BILINEAR))); crops.append(np.asarray(crop(im, b).resize((IMG, IMG), Image.BILINEAR)))
IMGS = torch.from_numpy(np.stack(whole)).permute(0, 3, 1, 2).contiguous()
CROPS = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous(); del whole, crops
LOAD_S = time.time() - t0; print(f"images loaded {tuple(IMGS.shape)} + crops in {LOAD_S:.1f} s")

def resnet18_imagenet(n_out=None):
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity() if n_out is None else nn.Linear(512, n_out)
    return m.to(device)

@torch.no_grad()
def run_cnn(m, X, idx, batch=128):
    m.eval(); out = []
    for i in range(0, len(idx), batch):
        out.append(m(to_input(X[idx[i:i + batch]]).to(device)).float().cpu())
    return torch.cat(out)

def finetune_cnn(train_idx, X=IMGS, lr=1e-4, epochs=2, batch=32, seed=SEED):      # the U9 loop, seed made a parameter
    set_seed(seed); m = resnet18_imagenet(n_out=2); n_param = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    yt, g, losses = torch.tensor(y, dtype=torch.long), torch.Generator().manual_seed(seed), []
    for epoch in range(epochs):
        m.train(); perm = torch.from_numpy(train_idx)[torch.randperm(len(train_idx), generator=g)]; total = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]; xb = to_input(X[b])
            flip = torch.rand(len(b), generator=g) < 0.5; xb[flip] = xb[flip].flip(-1)
            opt.zero_grad(); loss = F.cross_entropy(m(xb.to(device)), yt[b].to(device)); loss.backward(); opt.step()
            total += loss.item() * len(b)
        losses.append(round(total / len(train_idx), 4))
    return m, n_param, losses

def metrics(idx, prob):
    yt, pred = y[idx], (prob >= 0.5).astype(int)
    return {"macro_f1": float(f1_score(yt, pred, average="macro")), "accuracy": float(accuracy_score(yt, pred)),
            "auc": float(roc_auc_score(yt, prob)), "errors": int((pred != yt).sum()),
            "missed_drones": int(((pred == 0) & (yt == 1)).sum()), "false_alarms": int(((pred == 1) & (yt == 0)).sum())}

def split_for(test_fold):
    val_fold = (test_fold + 1) % 5
    return np.where((fold != test_fold) & (fold != val_fold))[0], np.where(fold == val_fold)[0], np.where(fold == test_fold)[0]

def ft_run(test_fold=0, seed=SEED, X=IMGS, **cfg):
    tr, va, te = split_for(test_fold); tr = cfg.pop("train_idx", tr)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.time(); m, n_param, losses = finetune_cnn(tr, X=X, seed=seed, **cfg)
    pv, pt = (torch.softmax(run_cnn(m, X, idx), 1)[:, 1].numpy().astype(float) for idx in (va, te))
    secs = time.time() - t0
    r = {"test_fold": test_fold, "seed": seed, "val_macro_f1": float(f1_score(y[va], (pv >= 0.5).astype(int), average="macro")),
         **metrics(te, pt), "time_s": round(secs, 1), "train_loss": losses, "n_parameters": n_param}
    return r, pt, m

R = {"env": {"torch": torch.__version__, "torchvision": torchvision.__version__, "device": str(device),
             "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "load_s": LOAD_S},
     "boxes": {"frames_with_box": int(has_box.sum()), "median_area": float(np.nanmedian(box_area))}}
TR0, VA0, TE0 = split_for(0)
assert (fold[VA0] == 1).all() and (fold[TR0] >= 2).all()          # fold 0 test, fold 1 validation = the U9 protocol

# ---------------- 1 + 2: U9 main setting, alternatives and reference rows on fold 0 ----------------
U9 = {"Fine-tuned ResNet18 (lr 1e-4, 2 epochs)": dict(lr=1e-4, epochs=2),
      "Fine-tuned ResNet18 (lr 1e-3, 2 epochs)": dict(lr=1e-3, epochs=2),
      "Fine-tuned ResNet18 (lr 1e-4, 5 epochs)": dict(lr=1e-4, epochs=5),
      "Fine-tuned ResNet18 (lr 1e-4, 2 epochs, 300 frames)": dict(lr=1e-4, epochs=2, train_idx=np.sort(np.random.default_rng(SEED).choice(TR0, 300, replace=False)))}
R["u9_rows"], SCORES = {}, {}
t0 = time.time(); sc = StandardScaler().fit(PIX[TR0])
lr_pix = LogisticRegression(max_iter=2000, C=10, random_state=SEED).fit(sc.transform(PIX[TR0]), y[TR0])
pv, pt = (lr_pix.predict_proba(sc.transform(PIX[i]))[:, 1] for i in (VA0, TE0))
R["u9_rows"]["Raw pixels 32x32 + LR"] = {"val_macro_f1": float(f1_score(y[VA0], (pv >= .5).astype(int), average="macro")), **metrics(TE0, pt), "time_s": round(time.time() - t0, 1)}
SCORES["Raw pixels 32x32 + LR"] = pt
set_seed(); t0 = time.time(); backbone = resnet18_imagenet()
E = l2_normalize(run_cnn(backbone, IMGS, np.arange(len(paths))).numpy())
lr_emb = LogisticRegression(max_iter=2000, C=10, random_state=SEED).fit(E[TR0], y[TR0])
pv, pt = (lr_emb.predict_proba(E[i])[:, 1] for i in (VA0, TE0))
R["u9_rows"]["Frozen ResNet18 embedding + LR"] = {"val_macro_f1": float(f1_score(y[VA0], (pv >= .5).astype(int), average="macro")), **metrics(TE0, pt), "time_s": round(time.time() - t0, 1)}
SCORES["Frozen ResNet18 embedding + LR"] = pt
for name, cfg in U9.items():
    r, pt, m = ft_run(0, SEED, **dict(cfg)); R["u9_rows"][name] = r; SCORES[name] = pt
    if name == "Fine-tuned ResNet18 (lr 1e-4, 2 epochs)": MAIN = m
    else: del m
    torch.cuda.empty_cache(); print(f"{name:52s} val {r['val_macro_f1']:.4f} | test F1 {r['macro_f1']:.4f} ({r['errors']} err) | {r['time_s']} s | loss {r['train_loss']}")
main = R["u9_rows"]["Fine-tuned ResNet18 (lr 1e-4, 2 epochs)"]
R["u9_reproduced"] = bool(round(main["macro_f1"], 3) == 0.996 and main["errors"] == 2)
print("U9 form reproduced (F1 0.996, 2 errors):", R["u9_reproduced"])

# ---------------- 3: seed study on fold 0 ----------------
R["seeds_fold0"] = []
for s in range(10):
    r, pt, m = ft_run(0, s); del m; torch.cuda.empty_cache(); R["seeds_fold0"].append(r)
    print(f"seed {s} test F1 {r['macro_f1']:.4f} ({r['errors']} err)")

# ---------------- 4 + 5: rotation over folds x 3 seeds, whole frame and oracle crop ----------------
R["rotation"] = {"whole": [], "crop": []}
for variant, X in (("whole", IMGS), ("crop", CROPS)):
    for t in range(5):
        for s in (SEED, 0, 1):
            if variant == "whole" and t == 0 and s == SEED: r = dict(main)
            elif variant == "whole" and t == 0: r = dict(next(q for q in R["seeds_fold0"] if q["seed"] == s))
            else:
                r, pt, m = ft_run(t, s, X=X); del m; torch.cuda.empty_cache()
                if variant == "crop" and t == 0 and s == SEED: SCORES["Oracle crop, fine-tuned ResNet18"] = pt
            R["rotation"][variant].append(r)
            print(f"{variant:5s} test fold {t} seed {s:3d} | val {r['val_macro_f1']:.4f} | test F1 {r['macro_f1']:.4f} ({r['errors']} err)")

# ---------------- 6: class activation maps + pointing game on fold 0 ----------------
feat = {}
def cam_maps(model, fc_w, idx, X=IMGS, batch=64):
    """CAM for the logit difference drone - bird (fc_w: 512-vector); returns (n, 7, 7) maps."""
    h = model.layer4.register_forward_hook(lambda mod, i, o: feat.__setitem__("A", o.detach()))
    out = []
    with torch.no_grad():
        model.eval()
        for i in range(0, len(idx), batch):
            model(to_input(X[idx[i:i + batch]]).to(device)); out.append(torch.einsum("bchw,c->bhw", feat["A"].float(), fc_w).cpu())
    h.remove(); return torch.cat(out).numpy()

def pointing(cams, idx, sign):
    """Is the maximum of the CAM toward the true class (upsampled to 224) inside the annotated box?"""
    hits = []
    for c, i, sg in zip(cams, idx, sign):
        if BOX[i] is None: hits.append(np.nan); continue
        up = F.interpolate(torch.tensor(sg * c)[None, None], size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0].numpy()
        r_, c_ = np.unravel_index(up.argmax(), up.shape); b = np.array(BOX[i]) * IMG
        hits.append(float(b[0] - 8 <= c_ <= b[2] + 8 and b[1] - 8 <= r_ <= b[3] + 8))   # 8 px tolerance (about 1/4 cell)
    return np.array(hits)

sign = np.where(y[TE0] == 1, 1.0, -1.0)                       # map toward the true class
w_ft = (MAIN.fc.weight[1] - MAIN.fc.weight[0]).detach().float()
cam_ft = cam_maps(MAIN, w_ft, TE0)
w_lr = torch.tensor(lr_emb.coef_[0], dtype=torch.float32, device=device)  # L2 norm = positive per-image scale: map shape unchanged
cam_fr = cam_maps(backbone, w_lr, TE0)
pg_ft, pg_fr = pointing(cam_ft, TE0, sign), pointing(cam_fr, TE0, sign)
R["pointing_game"] = {"n_frames": int(np.isfinite(pg_ft).sum()),
                      "fine_tuned": float(np.nanmean(pg_ft)), "frozen_embedding_lr": float(np.nanmean(pg_fr)),
                      "fine_tuned_drone": float(np.nanmean(pg_ft[y[TE0] == 1])), "fine_tuned_bird": float(np.nanmean(pg_ft[y[TE0] == 0])),
                      "frozen_drone": float(np.nanmean(pg_fr[y[TE0] == 1])), "frozen_bird": float(np.nanmean(pg_fr[y[TE0] == 0]))}
# chance level: the share of the frame covered by the (tolerance-padded) box
R["pointing_game"]["chance"] = float(np.nanmean([min(1, (b[2] - b[0] + 16 / IMG)) * min(1, (b[3] - b[1] + 16 / IMG)) if b is not None else np.nan for b in (BOX[i] for i in TE0)]))
print("pointing game", R["pointing_game"])

np.savez_compressed(OUT / "cam_examples.npz", test_idx=TE0, cam_ft=cam_ft.astype(np.float32), cam_frozen=cam_fr.astype(np.float32),
                    pointing_ft=pg_ft, pointing_frozen=pg_fr)
np.savez(OUT / "deep_testscores.npz", test_idx=TE0, group=group, fold=fold, y=y, box_area=box_area,
         paths=np.array([str(p.relative_to(PROJECT_DIR)) for p in paths]), **{"score__" + k: v for k, v in SCORES.items()})
json.dump(R, open(OUT / "deep_results.json", "w"), indent=2)
print("written deep_results.json, deep_testscores.npz, cam_examples.npz")
