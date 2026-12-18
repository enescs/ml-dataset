@echo off
rem Reproduces every number and figure of the final report (about 35 min on one RTX 4060 Laptop GPU).
rem Override these with environment variables if your setup differs:
rem   PY_MAIN  = python of the main environment (requirements-main.txt, Python 3.12, CUDA PyTorch)
rem   PY_MLP   = python of the MLP environment  (requirements-mlp-cpu.txt, Python 3.11, CPU PyTorch)
rem   PROJECT_DATA_DIR = folder with valid\images and test\images (default: data\ in this repository)
if not defined PY_MAIN set PY_MAIN=python
if not defined PY_MLP set PY_MLP=py -3.11
cd /d %~dp0code
if exist ..\cache\resnet18_raw32.npz (echo cache found, skipping make_cache.py) else (%PY_MAIN% make_cache.py || exit /b 1)
set RESULTS_NAME=results_u2venv_sklearn18.json
%PY_MAIN% compare.py || exit /b 1
set RESULTS_NAME=results_py311_sklearn191_cpu.json
%PY_MLP% compare.py || exit /b 1
set SEEDS_NAME=seeds_u2venv_cpu.json
%PY_MAIN% seeds.py || exit /b 1
set SEEDS_NAME=seeds_py311_cpu.json
%PY_MLP% seeds.py || exit /b 1
%PY_MAIN% tree_cv.py || exit /b 1
%PY_MAIN% deep.py || exit /b 1
%PY_MAIN% deep_variants.py || exit /b 1
%PY_MAIN% unsupervised.py || exit /b 1
%PY_MAIN% analysis.py || exit /b 1
echo done: results in output\, figures in paper\
