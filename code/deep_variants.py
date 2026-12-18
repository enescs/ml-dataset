"""Final report, deep stage part 2: the stabilising variants planned in the progress report, run after deep.py showed that
the U9 fine-tuning is seed-sensitive (fold 0, seeds 0-9) and fails on folds 3-4 of the rotation.

Variants (settings fixed in advance from the progress report plan, NOT tuned on any test fold; all are reported):
  full   = the U9 setting again (all layers, lr 1e-4, 2 epochs, h-flip); rerun only to keep the per-run probabilities
  ens3   = mean probability of the 3 'full' seeds (470, 0, 1) for each test fold
  partial= ImageNet ResNet18 with conv1..layer3 frozen (BatchNorm statistics frozen too), layer4 + new head trained,
           AdamW lr 1e-4, wd 0.01, 5 epochs, batch 32; augmentation: h-flip, rotation +-10 deg, brightness/contrast +-20 %,
           Gaussian blur (p 0.3)
Protocol as in deep.py: test fold t, validation fold (t+1) % 5 (reported only), training on the other 3 folds, seeds 470, 0, 1.
Writes output/deep_variants.json and output/deep_variants_probs.npz.
Run with the main environment (requirements-main.txt):  python deep_variants.py
"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = open(HERE / "deep.py", encoding="utf-8").read().split('R = {"env"')[0]   # data, split, boxes, images, helpers
exec(compile(src, str(HERE / "deep.py"), "exec"))
import torchvision.transforms.v2.functional as TF

def augment(xb, g):
    """xb: normalised batch on the CPU; per-image random rotation, brightness/contrast, blur (h-flip is done by the caller)."""
    out = []
    for x in xb:
        ang = float(torch.empty(1).uniform_(-10, 10, generator=g)); x = TF.rotate(x, ang)
        b, c = (float(v) for v in torch.empty(2).uniform_(-0.2, 0.2, generator=g))
        m = x.mean(); x = (x - m) * (1 + c) + m + b / 0.226          # contrast around the mean, brightness in normalised units
        if float(torch.rand(1, generator=g)) < 0.3: x = TF.gaussian_blur(x, kernel_size=[5, 5], sigma=[1.0, 1.0])
        out.append(x)
    return torch.stack(out)

def finetune_partial(train_idx, X=IMGS, lr=1e-4, epochs=5, batch=32, seed=SEED):
    set_seed(seed); m = resnet18_imagenet(n_out=2)
    for name, p in m.named_parameters():
        p.requires_grad = name.startswith("layer4") or name.startswith("fc")
    frozen = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3]
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    yt, g, losses = torch.tensor(y, dtype=torch.long), torch.Generator().manual_seed(seed), []
    for epoch in range(epochs):
        m.train()
        for mod in frozen: mod.eval()                                  # keep ImageNet BatchNorm statistics
        perm = torch.from_numpy(train_idx)[torch.randperm(len(train_idx), generator=g)]; total = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]; xb = to_input(X[b])
            flip = torch.rand(len(b), generator=g) < 0.5; xb[flip] = xb[flip].flip(-1)
            xb = augment(xb, g)
            opt.zero_grad(); loss = F.cross_entropy(m(xb.to(device)), yt[b].to(device)); loss.backward(); opt.step()
            total += loss.item() * len(b)
        losses.append(round(total / len(train_idx), 4))
    return m, n_train, losses

V = {"full": [], "partial": [], "ens3": []}; PROBS = {}
for t in range(5):
    tr, va, te = split_for(t); fold_probs = []
    for s in (SEED, 0, 1):
        for variant in ("full", "partial"):
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.time()
            m, n_param, losses = (finetune_cnn(tr, seed=s) if variant == "full" else finetune_partial(tr, seed=s))
            pv, pt = (torch.softmax(run_cnn(m, IMGS, idx), 1)[:, 1].numpy().astype(float) for idx in (va, te))
            r = {"test_fold": t, "seed": s, "val_macro_f1": float(f1_score(y[va], (pv >= 0.5).astype(int), average="macro")),
                 **metrics(te, pt), "time_s": round(time.time() - t0, 1), "train_loss": losses, "n_trained_parameters": n_param}
            V[variant].append(r); PROBS[f"{variant}_f{t}_s{s}"] = pt
            if variant == "full": fold_probs.append(pt)
            del m; torch.cuda.empty_cache()
            print(f"{variant:7s} test fold {t} seed {s:3d} | val {r['val_macro_f1']:.4f} | test F1 {r['macro_f1']:.4f} ({r['errors']} err) | {r['time_s']} s")
    pe = np.mean(fold_probs, 0); r = {"test_fold": t, "seed": "mean of 470, 0, 1", **metrics(te, pe)}; V["ens3"].append(r); PROBS[f"ens3_f{t}"] = pe
    print(f"ens3    test fold {t}          | test F1 {r['macro_f1']:.4f} ({r['errors']} err)")

# consistency with deep.py: the rerun 'full' runs must give the same scores
D0 = json.load(open(OUT / "deep_results.json"))
same = [abs(a["macro_f1"] - b["macro_f1"]) < 1e-9 for a, b in zip(V["full"], D0["rotation"]["whole"])]
V["full_matches_deep_py"] = bool(all(same)); print("full runs identical to deep.py:", all(same), sum(same), "/", len(same))
for k in ("full", "partial", "ens3"):
    f1 = np.array([r["macro_f1"] for r in V[k]]); print(f"{k:7s} mean {f1.mean():.4f} sd {f1.std():.4f} min {f1.min():.4f}")
json.dump(V, open(OUT / "deep_variants.json", "w"), indent=2)
np.savez(OUT / "deep_variants_probs.npz", **PROBS)
print("written deep_variants.json")
