# Self-Improvement

Run the complete offline process from this folder:

```bash
python self-improvement.py \
  --dataset /path/to/train.json.gz \
  --output output
```

The process fixes one TRAIN task set, runs the base version, collects episode
traces, analyzes failures, creates three independent code candidates, replays
every candidate on the same tasks, compares repairs with regressions, and
carries the selected candidate into the next round. It supports up to five
rounds and resumes from the existing output directory.

```text
output/
├── train_tasks.json
├── run_config.json
├── versions/
│   ├── v0/
│   ├── r01_c01/
│   ├── r01_c02/
│   └── r01_c03/
├── runs/
│   ├── v0/
│   ├── r01_c01/
│   ├── r01_c02/
│   └── r01_c03/
├── analysis/
│   └── round_01.json
├── proposals/
│   ├── round_01.json
│   └── r01_c01.patch
├── comparisons/
├── logs/
├── ledger.json
└── final.json
```

`v0` is the frozen base source. `r01_c01` means round 1, candidate 1. A
candidate becomes the next round's parent only when its repaired failures exceed
its regressions. Candidate changes are applied to version copies under
`output/versions/`; the source checkout is not modified by the run.
