# DL-rock-paper-scissor

## Data splits

Raw images live in `data/raw/` (git-ignored). Split files live in `splits/` and are committed so everyone trains and tests on the same images.

1. HaGRID Sample 30K 384p: download `hagrid-sample-30k-384p.zip` from https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p and unzip it into `data/raw/hagrid/`.
2. Kaggle Rock-Paper-Scissors: download from https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors (Kaggle login needed) and unzip it so that `data/raw/kaggle_rps/` contains `rock/`, `paper/` and `scissors/`.
3. Run `python data_prep/make_splits.py` (add `--no-kaggle` to skip the Kaggle set).

How the split works:
- HaGRID `fist` → rock, `palm` → paper, `peace` → scissors. HaGRID's own `rock` class (the horns sign) is not used.
- HaGRID images are split 70/15/15 **by participant** (`user_id`), so no person appears in two splits. Each gesture is capped at 1,500 images (1,050 / 225 / 225).
- Dropped: images whose hand box is under 16 px, images that show two different target gestures, and images with no target-gesture label. Every dropped image is listed with its reason in `splits/excluded.csv`.
- The Kaggle images have no person IDs, so all of them go to **train only**. Validation and test are HaGRID only.
- The script stops with an error if any participant, file hash or path appears in more than one split. Seed 4343 makes the output identical on every run.

Outputs: `manifest.csv` (one row per image, with split, gesture, participant and normalized `[x, y, w, h]` hand box; the box is empty for Kaggle), `summary.csv`, `excluded.csv` and `config.json`.
