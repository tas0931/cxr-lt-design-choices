# Evidence-Based Design Choices for Rare and Unseen Chest Radiograph Findings

Code for the MIDL 2027 submission *Evidence-Based Design Choices for Rare and Unseen Chest Radiograph Findings: A Controlled Factorial Study* (under review).

Roza Akter\*, Tasbir Ahmed\*, Shimla Aktar\*, Afra Musarrat Diya\*, Shafin Imtiaz Ratul\*, Shoaib Ahmed Dipu, Md. Golam Rabiul Alam
Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh. \*Equal contribution.

The study freezes five image encoders, caches their embeddings once, and then trains small heads on top of them. Because the expensive steps run only once, the full factorial grid takes hours on a single GPU.

**Experiment 1 (long tail, 20 findings).** It crosses five encoders (ResNet50, DenseNet121, DINOv2, CLIP, BiomedCLIP) with two heads (linear, MLP), five losses (BCE, weighted BCE, focal, asymmetric, logit adjusted) and three seeds, giving 150 runs. Every run is then post-processed with per class thresholds, temperature scaling and Platt scaling, all tuned on validation data.

**Experiment 2 (zero shot, 6 unseen findings).** The six unseen findings are never used for training. The scripts compare a single prompt, a prompt ensemble, positive and negative prompt pairs, and a residual adapter trained on the 14 seen findings.

**Statistics and external test.** Confidence intervals come from a patient level paired bootstrap against DenseNet121 with a linear head and BCE. The external test uses the Indiana University Chest X-ray Collection (IU X-ray).

Every "best" configuration is selected on validation mAP and never on the test set.

## Data

The repository contains no images, labels or model weights. All datasets are public.

| Dataset | Source |
|---|---|
| NIH ChestX-ray14 images and `Data_Entry_2017.csv` | https://nihcc.app.box.com/v/ChestXray-NIHCC (also on Kaggle as `nih-chest-xrays/data`) |
| NIH-CXR-LT multi label split (20 classes, train/val/test 78,506 / 12,533 / 21,081) | LongTailCXR folder of the NIH Box link above; see https://github.com/VITA-Group/PruneCXR |
| IU X-ray (external test) | Kaggle dataset `raddar/chest-xrays-indiana-university` |

Use the multi label NIH-CXR-LT files from the MICCAI 2023 release, not the older single label ones.

## Setup

```bash
pip install -r requirements.txt
export NIH_ROOT=/path/to/nih            # PNGs and Data_Entry_2017.csv
export LABELS_ROOT=/path/to/labels      # NIH-CXR-LT label CSVs
export INDIANA_ROOT=/path/to/indiana    # optional, for the external test
export WORK_DIR=/path/to/work           # all outputs are written here
```

The scripts search these folders recursively, so the exact subfolder names do not matter. Encoder weights are downloaded on the first run. On Windows PowerShell, set the same variables with `$env:NAME="..."`. On Kaggle, `run_kaggle.ipynb` runs the same steps in order.

## Run order

| Step | Command | Output |
|---|---|---|
| 0 | `python 00_check_encoders.py` | checks that every encoder loads |
| 1 | `python 01_make_index.py` | metadata, labels and class counts (should report 0 patients shared across splits) |
| 2 | `python 02_preprocess.py --dataset nih --workers 4` | 224 px image cache (resumable) |
| 3 | `python 03_extract_features.py --dataset nih` | frozen embeddings and prompt banks |
| 4 | `python 04_train_probes.py` | Experiment 1 grid, 150 runs (resumable) |
| 5 | `python 05_evaluate_lt.py --n_boot 1000` | Experiment 1 metrics, calibration, bootstrap, subgroups |
| 6 | `python 06_zeroshot.py --n_boot 1000` | Experiment 2 results and prompt sensitivity |
| 7 | `python 09_leakage_check.py --n_boot 1000` | adapter leakage ablation (Experiment 2) |
| 8 | `python 10_extra_task1.py --n_boot 1000` | LDAM-DRW and DB losses, linear head convergence check (Experiment 1) |
| 9 | `python 08_paper_figures.py` | paper figures and tables in `$WORK_DIR/paper_final` |
| 10 | `python 12_design_figure.py` | study design schematic (Figure 1) in `figures/` |

For the external test, run `python 01b_make_index_indiana.py`, `python 02_preprocess.py --dataset indiana`, `python 03_extract_features.py --dataset indiana`, and then step 5 again, which adds `external_indiana.csv`. `python 11_external_detail.py --n_boot 1000` gives per finding external results with confidence intervals.

Before running the full grid, you can try a smaller slice: `python 04_train_probes.py --encoders densenet121_in biomedclip --seeds 0`.

## Reproducing the paper figures without a GPU

`paper_results/` contains the aggregate result tables behind the paper's figures and tables. These are metrics only, with no images or per image predictions. To regenerate the figures and LaTeX tables from them:

```bash
WORK_DIR=paper_results python 08_paper_figures.py
```

## Files

| File | Purpose |
|---|---|
| `config.py` | paths, findings, seen and unseen split, factor grid, prompts |
| `common.py` | heads, losses, metrics, thresholds, calibration, bootstrap |
| `encoders.py` | the frozen encoders |
| `extra_losses.py` | LDAM-DRW and distribution balanced losses |
| `check_alignment.py` | checks that images and labels line up |
| `check_xrv.py` | diagnostic run behind the exclusion of TorchXRayVision |
| `07_figures_tables.py` | earlier figure and table script, superseded by `08_paper_figures.py` |

`config.py` also lists CheXzero as an optional encoder. It is skipped unless a weights file is given, and it is not part of the reported results.

## License

Code is released under the MIT License. The datasets keep their own licenses and terms of use.
