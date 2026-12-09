# TinyissimoYOLO on an ECP5-45F

A reimplementation of TinyissimoYOLO (arXiv:2306.00001) as a custom accelerator on a Lattice
LFE5U-45F with open tools, plus the training code. Read `PLAN.md` for stages and status.

## Documentation is part of every change

Ben may share this with collaborators or compare it with the original authors' work, so someone
who was not here must be able to tell what was done, what was measured and what was assumed.

- **Every training run** gets an entry in `docs/EXPERIMENTS.md` (exact command, data, result,
  what it shows), including stopped and failed runs, and its logs in `train/logs/<id>/`.
- **Every difference from the paper**, and every choice the paper leaves open, goes in
  `docs/PAPER_COMPARISON.md` with its status: stated, inferred, ours or different.
- **Every format or arithmetic change** goes in `docs/DESIGN.md` and `model.py` together.
- Say how each claim is known: simulated, placed and routed, run on a board, or from memory.
  Nothing has run on hardware yet; do not write as if it had.
- Never present our mAP as like for like with the paper's. The protocols differ.
- Record tool and library versions in `docs/versions.txt` when they change.

## Rules

- `model.py` defines correct. The RTL and the training export must match it bit for bit; check
  with `python sim/run_core.py` and `python train/train.py export`.
- Changes that alter the accelerator (input size, layer list, output format) need Ben's say.
- FPGA tools: OSS CAD Suite in `tools/oss-cad-suite` (`source env.sh`). Ask before using sudo.
- Don't program a board unless Ben says it's connected and asks. Then load SRAM, not flash.
- Datasets, checkpoints and build outputs stay out of git.

## Layout

`rtl/` engine and memory controllers; `sim/` testbenches and models; `model.py` golden model;
`train/` data preparation, training, export; `weights/` exported networks; `boards/` pin files;
`docs/` design, paper comparison, experiment log, versions.
