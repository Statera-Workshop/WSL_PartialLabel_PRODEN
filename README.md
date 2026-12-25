# WSL_PartialLabel_PRODEN

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.observed_attribute` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 2/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 (derived weak labels) |
| Verdict | **pass** - converged, above the classifier-consistent loss |
| Metric | test top-1 (36 classes) = **0.9115** (reference: chance / trivial baseline = 0.9088) |
| Training loss, first 10 % → last 10 % | 2.64627 → 0.11839 |
| Compute | 0.02 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 2/4 pass |

![training loss](results/curve.png)

## Notes

PRODEN (Lv et al. 2020): progressive identification, weights = normalised predicted probabilities restricted to the candidate set, updated every step, loss -sum w log p; mean candidate set size 2.92, 4000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsl_b.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsl_b.py --model proden
python - <<'EOF'
import json; print(json.load(open("runs/wslb_proden/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
