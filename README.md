# PAOA: Fish Freshness from Eye Photos for New Species and Capture Conditions

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c.svg)](https://pytorch.org/)

**Xuan Tu Nguyen** · supervisor: **Dr. Huu Du Nguyen**<br>
Faculty of Mathematics and Informatics, Hanoi University of Science and Technology

Official code of the graduation thesis *"Đánh giá độ tươi cá từ ảnh mắt cho loài cá và điều kiện chụp
mới bằng phương pháp thích nghi theo ngữ cảnh"* (Assessing fish freshness from eye photos for new
species and capture conditions with a context-adaptive method). It contains the method, the eye-box
annotations, the exact evaluation episodes and the scripts behind the main results (Chapter 4 of the
thesis). The data analysis of Chapter 3, the backbone comparison, the fine-tuned baselines and the
training of the eye detector will be added here.

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#results">Results</a> •
  <a href="#installation">Installation</a> •
  <a href="#data">Data</a> •
  <a href="#reproducing-the-results">Reproduction</a> •
  <a href="#using-paoa">Usage</a> •
  <a href="#citation">Citation</a>
</p>

## Overview

Models trained on the public **Freshness of the Fish Eyes (FFE)** benchmark reach about 90 % accuracy
on its own test split, yet fail on other species and capture conditions: our earlier FocalCORN-Swin
model ([focalcorn-swin-ffe](https://github.com/xuan-tu-ai/focalcorn-swin-ffe), 90.01 % on FFE) scores
**26.4 %** on the independent Figshare set and calls every Not Fresh photo Highly Fresh. In FFE the
grade of a photo is fixed by its capture day, so a model can grade the capture session instead of the
eye.

**PAOA** (Prior-Anchored Ordinal Adaptation) keeps what transfers, the *order* of freshness, and
re-estimates the scale at every new capture setting:

1. **Eye features.** A Faster R-CNN detector finds the eye; a frozen backbone (DINOv2) reads the
   grayscale crop, and the patch tokens inside the eye box and a 1.5x box are averaged.
2. **Source model.** On FFE, a ridge regression of the storage day gives a score direction
   (after PCA and per-campaign centring), and a cumulative logit gives two thresholds.
3. **Adaptation.** At a new setting, a feature shift is estimated from the photos at hand, and the
   score direction and thresholds are re-estimated by maximum a posteriori estimation with a Gaussian
   prior anchored at the source model. When only Highly Fresh references are labelled, the
   unlabelled photos get pseudo-labels from the tertiles of their scores.

Three scenarios model how the app is used: **C**, a calibration set of 9 labelled photos (3 per
grade) prepared once per species; **R**, a rolling selling session with 3 Highly Fresh reference
photos and the unlabelled photos of the fish graded before; **D**, no context. A fish is graded as the
median grade of its photos. The **light** version uses DINOv2-L only; the **full** version averages
the margins of four backbones (three without context) and, in R, refits the score direction on the
nearest source setting.

## Results

**Figshare** (independent test set, 2,342 eye photos of 3 species, never used to design the method),
per photo, mean of two seeds:

| Method | Scenario | Accuracy (%) | QWK | Not Fresh called Highly Fresh (%) |
|---|---|---|---|---|
| FocalCORN-Swin (earlier model) | D | 26.4 | −0.076 | 100.0 |
| PAOA light | C | 68.9 | 0.649 | 6.0 |
| PAOA light | R | **44.9** | **0.284** | 21.8 |
| PAOA light | D | **29.4** | **0.100** | 61.1 |
| PAOA full | C | **70.5** | **0.662** | 9.4 |
| PAOA full | R | 38.3 | 0.258 | 10.1 |
| PAOA full | D | 26.8 | 0.027 | 61.8 |

Random guessing gives 33.3 %; always predicting Not Fresh gives 43.0 % on all photos and 43.9 % on
the photos graded in R. The gain comes from the calibration set: without context PAOA is no better
than the earlier model.

<p align="center">
  <img src="figures/figshare_accuracy.png" alt="Accuracy on Figshare by scenario" width="620">
</p>

**MFED development set** (2,400 photos, 480 fish), mean of two seeds. The method was selected on this
set, so these numbers are optimistic:

| Method | Scenario | Accuracy per photo (%) | Accuracy per fish (%) | QWK per fish |
|---|---|---|---|---|
| FocalCORN-Swin (earlier model) | D | 39.5 | 40.4 | 0.099 |
| PAOA light | R / C / D | 54.4 / 59.5 / 44.2 | 56.4 / 63.9 / 42.8 | 0.546 / 0.648 / 0.212 |
| PAOA full | R / C / D | 55.7 / 62.4 / 51.9 | **58.8 / 66.5 / 54.8** | **0.597 / 0.686 / 0.465** |

`scripts/report.py` writes every table of these experiments, per species and the component
analysis included, to [`results/tables.md`](results/tables.md), and the figures to
[`figures/`](figures/).

## Installation

Tested with Python 3.12, PyTorch 2.12 (CUDA 13.0) and timm 1.0.27 on one NVIDIA GeForce RTX 4060 Ti
(16 GB).

```bash
git clone https://github.com/xuan-tu-ai/paoa-fish-freshness.git
cd paoa-fish-freshness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The backbones are downloaded from the Hugging Face Hub on first use. DINOv3, Perception Encoder and
C-RADIOv3 come with their own licences, and some of their Hub pages ask you to accept the terms first.

## Data

None of the datasets is redistributed here. Download them and keep the original layout:

| Dataset | Role | Photos | Source |
|---|---|---|---|
| FFE (Prasetyo et al., 2022) | source (training) | 4,390 | [doi:10.17632/xzyx7pbr3w.1](https://doi.org/10.17632/xzyx7pbr3w.1) |
| MFED (Yan, 2026) | development | 2,400 of 4,800 | [doi:10.17632/67nmx3mhwh.2](https://doi.org/10.17632/67nmx3mhwh.2) |
| Figshare (Rahman et al., 2026) | independent test | 2,342 | [doi:10.6084/m9.figshare.33087308.v1](https://doi.org/10.6084/m9.figshare.33087308.v1) |

```
data/raw/
├── FFE/                                  # 24 folders "<Species> - <Grade>"
├── Multistage Fish Eye Dataset/          # Highly Fresh/, Fresh/, Not Fresh/ with 1.png ... 1600.png
└── Dataset Of Fish Freshness.zip         # read in place; only the eye close-up folders are used
```

The MFED development set is the first and the third block of 400 consecutive photos of each grade
(photos 1–400 and 801–1200). In MFED and Figshare a capture session is 25 consecutive photos of one
grade; in MFED a fish is 5 consecutive photos.

[`annotations/`](annotations/) holds the eye boxes in pixels of the original photos: FFE (1,239
checked by a person, 3,149 detector proposals, 2 photos without a visible eye), MFED (4,799 checked by
a person, 1 without an eye) and Figshare (detector, after EXIF rotation and shrinking to at most
1280 px). [`episodes/`](episodes/) holds the evaluation episodes behind the reported numbers: the
context photos of each scenario, draw and group, as row numbers of the prepared `index.csv`.

```bash
python scripts/prepare_data.py ffe --src data/raw/FFE --out data/ffe
python scripts/prepare_data.py mfed --src "data/raw/Multistage Fish Eye Dataset" --out data/mfed
python scripts/prepare_data.py figshare --src "data/raw/Dataset Of Fish Freshness.zip" --out data/figshare
python scripts/extract_features.py data/ffe data/mfed data/figshare
```

The FFE photos are already eye close-ups and are only resized to 448 px; MFED and Figshare photos are
cut to a square of 1.8 times the longer side of the eye box first.

## Reproducing the results

`sh scripts/reproduce.sh` runs every step, from the raw datasets in `data/raw/` to
`results/tables.md` and `figures/`. After the data preparation above, the steps are:

```bash
# earlier model: focalcorn_swin_seed7.pth of the focalcorn-swin-ffe v1.0 release
curl -L --create-dirs -o weights/focalcorn_swin_seed7.pth \
    https://github.com/xuan-tu-ai/focalcorn-swin-ffe/releases/download/v1.0/focalcorn_swin_seed7.pth
python scripts/baseline_focalcorn.py --checkpoint weights/focalcorn_swin_seed7.pth \
    --targets data/figshare data/mfed

# PAOA, light and full, on both target sets (seeds 0 and 1)
for m in light full; do
  python scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json --method $m
  python scripts/evaluate.py --target data/mfed --episodes episodes/mfed_dev.json --method $m
done

# component analysis of the light version on Figshare
for v in no_adapt shift_only no_shift no_anchor no_pseudo nearest_mean; do
  python scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json --variant $v
done

python scripts/report.py    # results/tables.md and figures/
```

Seed 0 fits the source model on every FFE photo, seed 1 on a bootstrap resample. The predictions of
every photo are saved in `results/predictions/`. `scripts/make_episodes.py` draws new episodes with
the same procedure, and `scripts/detect_eyes.py` recomputes the Figshare eye boxes with the eye
detector of the [v1.0 release](https://github.com/xuan-tu-ai/paoa-fish-freshness/releases/tag/v1.0)
(`eye_detector.pth`, Faster R-CNN with a MobileNetV3-Large FPN, trained on eye boxes of FFE and
MFED checked by a person).

## Using PAOA

```python
from paoa import PAOA, Context

model = PAOA.light().fit(ffe_features, labels, days, campaigns, species, seed=0)

calibration = Context(shots=shot_features, shot_labels=shot_grades)        # scenario C
grades = model.predict(calibration, item_features)                         # 0 Highly Fresh, 1 Fresh, 2 Not Fresh
```

Features are dictionaries `{backbone: array (n, 2d)}` as returned by `Dataset.features` after
`scripts/extract_features.py`. Every item is graded on its own given the context.

## Repository structure

```
paoa/
├── data.py          # dataset indices, eye crops, prepared arrays
├── detector.py      # Faster R-CNN eye detector
├── features.py      # frozen backbones on grayscale eye crops
├── model.py         # source model and the adaptation (PAOA)
└── protocols.py     # scenarios C, R, D as episodes; scores
scripts/             # data preparation, features, evaluation, baseline, report
annotations/         # eye boxes of FFE, MFED and Figshare
episodes/            # evaluation episodes behind the thesis numbers
results/             # scores, per-photo predictions and tables
figures/             # figures written by scripts/report.py
tests/               # synthetic check of per-item grading
```

## Citation

```bibtex
@thesis{nguyen2026paoa,
  author = {Nguyen, Xuan Tu},
  title  = {Đánh giá độ tươi cá từ ảnh mắt cho loài cá và điều kiện chụp mới bằng phương pháp
            thích nghi theo ngữ cảnh},
  type   = {Graduation thesis},
  school = {Hanoi University of Science and Technology},
  year   = {2026}
}
```

Please also cite the datasets: FFE (Prasetyo et al., 2022), MFED (Yan, 2026) and the Figshare fish
freshness dataset (Rahman et al., 2026).

## Acknowledgements

The features come from [DINOv2](https://github.com/facebookresearch/dinov2),
[DINOv3](https://github.com/facebookresearch/dinov3),
[Perception Encoder](https://github.com/facebookresearch/perception_models) and
[C-RADIOv3](https://github.com/NVlabs/RADIO), loaded through
[timm](https://github.com/huggingface/pytorch-image-models) and
[transformers](https://github.com/huggingface/transformers).

## License

Code and annotations are released under the MIT License, see [LICENSE](LICENSE). The datasets and the
pretrained backbones keep their own licences.
