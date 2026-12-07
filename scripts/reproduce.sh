#!/bin/sh
# Every result of the experiments, from the raw datasets in $RAW (see the Data section of the README).
set -e
PY=${PYTHON:-python}
RAW=${RAW:-data/raw}
CKPT=weights/focalcorn_swin_seed7.pth
URL=https://github.com/xuan-tu-ai/focalcorn-swin-ffe/releases/download/v1.0/focalcorn_swin_seed7.pth

$PY scripts/prepare_data.py ffe --src "$RAW/FFE" --out data/ffe
$PY scripts/prepare_data.py mfed --src "$RAW/Multistage Fish Eye Dataset" --out data/mfed
$PY scripts/prepare_data.py figshare --src "$RAW/Dataset Of Fish Freshness.zip" --out data/figshare
$PY scripts/extract_features.py data/ffe data/mfed data/figshare

[ -f "$CKPT" ] || curl -sL --create-dirs -o "$CKPT" "$URL"
$PY scripts/baseline_focalcorn.py --checkpoint "$CKPT" --targets data/figshare data/mfed

for m in light full; do
  $PY scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json --method $m
  $PY scripts/evaluate.py --target data/mfed --episodes episodes/mfed_dev.json --method $m
done
for v in no_adapt shift_only no_shift no_anchor no_pseudo nearest_mean; do
  $PY scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json --variant $v
done
$PY scripts/report.py
