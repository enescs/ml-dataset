"""Step 0: build the feature cache that every other script reads, from the raw images (same code path as the U2 notebook).

For the 2,629 frames of valid/images and test/images (sorted by file name, valid first):
  phash.npy           64-bit perceptual hash per frame (32x32 grey, LANCZOS -> 2-D DCT -> top-left 8x8 > median;
                      same algorithm as imagehash.phash); used to build the pseudo-videos
  resnet18_raw32.npz  emb = 512-d ResNet18 (torchvision IMAGENET1K_V1, fc removed) global-average-pooled embedding of the
                      whole frame resized to 224x224 with ImageNet normalisation; pix = 32x32 grey pixels / 255 (1024-d)
Run:  python make_cache.py [output_dir]      (default: $U2_CACHE or <repo>/cache)
"""
import os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fftpack import dct
import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

SEED = 470
ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = Path(os.environ.get("PROJECT_DATA_DIR", ROOT / "data"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("U2_CACHE", ROOT / "cache"))
OUT.mkdir(parents=True, exist_ok=True)

paths = [p for s in ("valid", "test") for p in sorted((PROJECT_DIR / s / "images").glob("*.jpg"))]
assert len(paths) == 2629 and {p.name[0] for p in paths} == {"B", "D"}, f"expected 2629 frames in {PROJECT_DIR}, found {len(paths)}"

def phash64(path):
    g = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low = dct(dct(g, axis=0), axis=1)[:8, :8]
    return int("".join("1" if b else "0" for b in (low > np.median(low)).ravel()), 2)

t0 = time.time()
hashes = np.array([phash64(p) for p in paths], dtype=np.uint64)
np.save(OUT / "phash.npy", hashes)
print(f"pHash: {len(hashes)} frames in {time.time() - t0:.0f} s")

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
net.fc = torch.nn.Identity()
net.eval().to(device)
prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                           transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
emb, pix = [], []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(paths), 64):
        batch = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
        emb.append(net(torch.stack([prep(im) for im in batch]).to(device)).cpu().numpy())
        pix.append(np.stack([np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32).ravel() / 255 for im in batch]))
EMB, PIX = np.vstack(emb).astype(np.float32), np.vstack(pix)
np.savez_compressed(OUT / "resnet18_raw32.npz", emb=EMB, pix=PIX)
print(f"ResNet18 embeddings {EMB.shape} + pixels {PIX.shape} on {device} in {time.time() - t0:.0f} s -> {OUT}")
