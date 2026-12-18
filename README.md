# Drone or Bird? Group-aware comparison of classical classifiers and fine-tuned CNNs

Code, results and paper for the BIL/YAP 470 Machine Learning term project (final report:
`241101008_final_report.pdf`, LaTeX source in `paper/`). Every number, table and figure in the paper is produced by the
scripts in `code/`. Random state 470 is used throughout.

## Layout
```
code/      scripts (run order below)
cache/     feature cache built by code/make_cache.py (committed, so step 0 can be skipped)
output/    JSON / NPZ results and run logs written by the scripts
paper/     main.tex, refs.bib and the figures (fig_*.pdf, written by code/analysis.py)
data/      raw images, not in the repository (see Data)
```

## Data
Kaggle dataset "Bird vs Drone" (`stealthknight/bird-vs-drone`, listed under the MIT licence):
<https://www.kaggle.com/datasets/stealthknight/bird-vs-drone>. Its bundled README identifies it as the Roboflow Universe
export "Drone, Birds" v3 (<https://universe.roboflow.com/drone-3doih/drone-76w4q>, CC BY 4.0). Download it and put its `valid/` and `test/` folders
under `data/` (or set `PROJECT_DATA_DIR` to the folder that contains them). Only these two folders are used
(2,629 clean 640x640 video frames); the augmented `train/` folder is discarded (see the paper, Section III).
Labels come from the file-name prefix (`D...` = drone, `B...` = bird); the YOLO label files are used only for the
object's location.

## Split (identical in every script)
Frames of the same class whose 64-bit pHash differs in at most 12 bits are linked; the connected components are 89
pseudo-videos. `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=470)` over the pseudo-videos; fold 0
(526 frames, 19 videos) is the held-out test set. Every script asserts that no pseudo-video appears in two folds.

## Environments
| file | used for | versions |
|---|---|---|
| `requirements-main.txt` | everything except the MLP row | Python 3.12.9, scikit-learn 1.8.0, PyTorch 2.6.0+cu124, torchvision 0.21.0; NVIDIA RTX 4060 Laptop GPU |
| `requirements-mlp-cpu.txt` | MLP row (`compare.py`, `seeds.py`) | Python 3.11.6, scikit-learn 1.9.1, PyTorch 2.15.0 CPU |

Two results depend on the environment and are reported that way in the paper: the MLP gives 0.9901 on the CPU
(as in the U7 assignment) and 0.9941 on the GPU; the random forest with seed 470 gives 0.988 with scikit-learn 1.8.0
and 0.914 with 1.9.1.

## Run order
`reproduce.bat` runs the whole sequence (about 35 min on one RTX 4060 Laptop GPU). Set `PY_MAIN` and `PY_MLP` to the
two interpreters first if `python` / `py -3.11` are not them.
```
cd code
python make_cache.py                                                  # 0. pHash + ResNet18 embeddings (cache/; ~1 min)
set RESULTS_NAME=results_u2venv_sklearn18.json      & python compare.py  # 1. classical methods, bootstrap, rotation
set RESULTS_NAME=results_py311_sklearn191_cpu.json  & <py3.11> compare.py   #    the MLP row (CPU environment)
set SEEDS_NAME=seeds_u2venv_cpu.json & python seeds.py                 # 2. RF seed study
set SEEDS_NAME=seeds_py311_cpu.json  & <py3.11> seeds.py                  #    MLP seed study
python tree_cv.py                                                     # 3. decision-tree depth re-selection
python deep.py                                                        # 4. fine-tuned ResNet18: U9 setting, seeds, rotation, oracle crop, CAM
python deep_variants.py                                               # 5. layer4-only fine-tuning + 3-seed ensemble, rotation
python unsupervised.py                                                # 6. clustering (k-means, Ward)
python analysis.py                                                    # 7. merged statistics + paper/fig_*.pdf
```
`code/demo.ipynb` is a short live demo (about 1 min on the GPU): it rebuilds the split, retrains the classical models and one
U9 fine-tuning run, and loads the slow robustness results from `output/`. Use the main environment as its kernel.

Then build the paper in `paper/` with any LaTeX distribution (IEEEtran class), e.g. `tectonic -X compile main.tex`.

## Outputs (`output/`)
`results_*.json` (+ `_testscores.npz`), `seeds_*.json`, `tree_dev_cv.json`, `deep_results.json`,
`deep_testscores.npz`, `cam_examples.npz`, `deep_variants.json`, `deep_variants_probs.npz`, `unsupervised.json`,
`final_summary.json` (all statistics quoted in the paper), `log_*.txt`.

## Checks built into the scripts
* `make_cache.py` reproduces the cache of the U2 assignment bit for bit (pHash, pixels and embeddings).
* `deep.py` asserts the U9 result (macro F1 0.996, 2 errors) is reproduced; `deep_variants.py` asserts that its
  re-run of the U9 setting matches `deep.py` run for run; `analysis.py` asserts the weekly SVM, MLP and CNN numbers.
