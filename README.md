<h1 align="center">
  Navigent: A Geometry-Grounded Agentic Framework for Vision Language Navigation
</h1>

<p align="center">
  <a href="https://marslab-navigent.github.io/navigent.github.io/"><img src="https://img.shields.io/badge/Homepage-Navigent-blue" alt="Navigent homepage"></a>
  <a href="https://arxiv.org/pdf/2611.34249"><img src="https://img.shields.io/badge/arXiv-2611.34249-b31b1b" alt="arXiv paper"></a>
</p>

<p align="center">
  <img src="assets/navigent-leaderboard-en-v3.png" width="100%" alt="R2R-CE val-unseen ranking by success rate over the full 1,839 episodes, with Navigent first at 84.0%">
</p>

https://github.com/user-attachments/assets/31eb358a-a41a-428d-bee4-22b1b1fcb72f

<p align="center"><sub>Full-resolution version on the <a href="https://marslab-navigent.github.io/navigent.github.io/#teaser">project page</a>.</sub></p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-data-preparation">Data</a> ·
  <a href="#-evaluation">Evaluation</a> ·
  <a href="#-self-improvement">Self-Improvement</a> ·
  <a href="#-outputs">Outputs</a> ·
  <a href="#-citation">Citation</a>
</p>

## 🧭 Overview

**Navigent** is an embodied navigation agent built around a frozen multimodal language model. A forward command can fall short, and a robot can pass a relevant doorway without noticing. Navigent checks both the motion it executed and its progress relative to visual landmarks.

![Navigent motivation and navigation progress on R2R-CE and RxR-CE](assets/navigent-motivation.png)

## 🤖 Method

- **Visual memory.** The agent reasons from the instruction, current observations, and sampled earlier views.
- **Geometry-grounded execution.** The critic compares commanded motion with measured displacement and tracks selected visual anchors in world coordinates.
- **Node-based recovery.** When execution and observations disagree, the agent can inspect the scene, adjust its motion, or return along the recorded route to a visited node.

![Navigent overview: online navigation with the Geometry-Grounded Critic and node recovery, and offline self-improvement](assets/navigent-overview.png)

## 📊 Results

Comparison on the Habitat **val-unseen** splits of R2R-CE and RxR-CE. Shading marks the best, second-best, and third-best result in each column.

<p align="center"><img src="assets/navigent-results.png" width="100%" alt="Navigent vs. VLA and agentic baselines on R2R-CE and RxR-CE val-unseen"></p>

<details>
<summary>Table as text</summary>

<table>
  <thead>
    <tr><th rowspan="2" align="left">Method</th><th colspan="4">R2R-CE val-unseen</th><th colspan="4">RxR-CE val-unseen</th></tr>
    <tr><th>NE ↓</th><th>OSR ↑</th><th>SR ↑</th><th>SPL ↑</th><th>NE ↓</th><th>SR ↑</th><th>SPL ↑</th><th>nDTW ↑</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="9"><i>VLA / end-to-end navigation models</i></td></tr>
    <tr><td>NaVid</td><td align="center">5.47</td><td align="center">49.1</td><td align="center">37.4</td><td align="center">35.9</td><td align="center">8.41</td><td align="center">23.8</td><td align="center">21.2</td><td align="center">–</td></tr>
    <tr><td>NaVILA</td><td align="center">5.22</td><td align="center">62.5</td><td align="center">54.0</td><td align="center">49.0</td><td align="center">6.77</td><td align="center">49.3</td><td align="center">44.0</td><td align="center">58.8</td></tr>
    <tr><td>Uni-NaVid</td><td align="center">5.58</td><td align="center">53.5</td><td align="center">47.0</td><td align="center">42.7</td><td align="center">6.24</td><td align="center">48.7</td><td align="center">40.9</td><td align="center">–</td></tr>
    <tr><td>StreamVLN</td><td align="center">4.90</td><td align="center">63.6</td><td align="center">56.4</td><td align="center">50.2</td><td align="center">5.65</td><td align="center">54.4</td><td align="center">45.4</td><td align="center">63.7</td></tr>
    <tr><td>NavFoM</td><td align="center">4.61</td><td align="center">72.1</td><td align="center">61.7</td><td align="center">55.3</td><td align="center">4.74</td><td align="center">64.4</td><td align="center">56.2</td><td align="center">65.8</td></tr>
    <tr><td>CorrectNav</td><td align="center">4.24</td><td align="center">67.5</td><td align="center">65.1</td><td align="center">62.3</td><td align="center">4.09</td><td align="center">69.3</td><td align="center">63.3</td><td align="center">75.2</td></tr>
    <tr><td>OmniNav</td><td align="center">3.74</td><td align="center">74.6</td><td align="center">69.5</td><td align="center">66.1</td><td align="center">3.77</td><td align="center">73.6</td><td align="center">62.0</td><td align="center">–</td></tr>
    <tr><td colspan="9"><i>Agentic / training-free MLLM methods</i></td></tr>
    <tr><td>InstructNav</td><td align="center">6.90</td><td align="center">–</td><td align="center">31.0</td><td align="center">24.0</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
    <tr><td>NavGPT-CE</td><td align="center">8.40</td><td align="center">26.9</td><td align="center">16.3</td><td align="center">10.2</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
    <tr><td>CA-Nav</td><td align="center">7.58</td><td align="center">48.0</td><td align="center">25.3</td><td align="center">10.8</td><td align="center">10.37</td><td align="center">19.0</td><td align="center">6.0</td><td align="center">13.5</td></tr>
    <tr><td>GC-VLN</td><td align="center">7.30</td><td align="center">41.8</td><td align="center">33.6</td><td align="center">16.3</td><td align="center">8.80</td><td align="center">33.8</td><td align="center">13.8</td><td align="center">–</td></tr>
    <tr><td>HarnessVLN</td><td align="center">4.08</td><td align="center">70.7</td><td align="center">59.6</td><td align="center">43.6</td><td align="center">6.50</td><td align="center">51.4</td><td align="center">38.1</td><td align="center">55.6</td></tr>
    <tr><td>AgentVLN</td><td align="center">3.88</td><td align="center">73.5</td><td align="center">67.2</td><td align="center">64.7</td><td align="center">3.92</td><td align="center">69.5</td><td align="center">61.3</td><td align="center">74.6</td></tr>
    <tr><td><b>Navigent (Ours)</b></td><td align="center"><b>2.22</b></td><td align="center"><b>86.1</b></td><td align="center"><b>84.0</b></td><td align="center"><b>72.9</b></td><td align="center"><b>1.92</b></td><td align="center"><b>86.0</b></td><td align="center"><b>69.1</b></td><td align="center"><b>79.7</b></td></tr>
  </tbody>
</table>

</details>

On real hardware (AgileX SCOUT MINI with an Intel RealSense D456), Navigent completes **27 of 30** indoor and outdoor trials (**90.0% SR**).

## 🚀 Quick Start

Navigent drives a Habitat agent with a frozen multimodal model, which it calls through the Codex CLI. There are no model weights to download and nothing to train. Once the [environment](#-installation) is installed and the [data](#-data-preparation) is in `data/`, the commands below run one R2R-CE episode end to end.

```bash
DATASET=data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz
SCENES=data/scene_datasets
REG=registrations/r2r_val_unseen.json

# 1. Register the episodes of the split
python scripts/make_registration.py --dataset "$DATASET" --split val_unseen --output "$REG"

# 2. Print the evaluation settings without starting the simulator
python -m eval --registration "$REG" --data-path "$DATASET" --scenes-dir "$SCENES" --preflight

# 3. Run the first registered episode
EPISODE=$(python -c "import json; print(json.load(open('$REG'))['tasks'][0]['id'])")
python -m eval --registration "$REG" --data-path "$DATASET" --scenes-dir "$SCENES" \
  --episode "$EPISODE" --gpu 0 --output-root outputs/quickstart
```

The last command prints SR and SPL for the selected episodes and saves the full trace under `outputs/quickstart/` (see [Outputs](#-outputs)).

## 📦 Installation

Requirements:

- Python 3.9
- Habitat-Sim 0.2.4 (`headless` build), with Habitat-Lab and Habitat-Baselines of the matching version
- A GPU that Habitat-Sim can render on (`--gpu` selects the device)
- The [Codex CLI](https://github.com/openai/codex), signed in to an account that can use the model the runtime calls (`gpt-6-astra`, set in `eval/model.py`)

```bash
git clone https://github.com/MarsLab-Navigent/Navigent.git
cd Navigent

conda create -n navigent python=3.9 cmake=3.14.0 -y
conda activate navigent

# Habitat-Sim 0.2.4, headless build
conda install habitat-sim=0.2.4 headless -c conda-forge -c aihabitat -y

# Habitat-Lab and Habitat-Baselines 0.2.4, kept outside this repository
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
pip install -e ../habitat-lab/habitat-lab
pip install -e ../habitat-lab/habitat-baselines

# Navigent's own dependencies
pip install -r requirements.txt
```

If you would rather not install Habitat-Lab into the environment, set `HABITAT_LAB_PATH` to the root of a Habitat-Lab source checkout; the runtime then imports `habitat-lab/` and `habitat-baselines/` from there.

Install the Codex CLI and sign in once:

```bash
npm install -g @openai/codex    # or: brew install --cask codex
codex                           # sign in, then quit
```

| Variable | Purpose | Default |
| --- | --- | --- |
| `HABITAT_LAB_PATH` | Root of a Habitat-Lab source checkout to import from | unset (use the installed packages) |
| `NAV_CODEX_BIN` | Path to the Codex CLI executable | `codex` on `PATH` |
| `CODEX_HOME` | Codex CLI configuration and credentials | `~/.codex` |
| `NAV_MODEL_PYTHON` | Python interpreter that launches the model adapter | the interpreter running `eval` |

## 📥 Data Preparation

Benchmark data and scene assets are not bundled. `data/` is git-ignored, and the commands in this README assume the layout below.

```text
data/
├── scene_datasets/
│   └── mp3d/
│       ├── 17DRP5sb8fy/17DRP5sb8fy.glb
│       └── ...                                  # 90 scenes
└── datasets/
    ├── R2R_VLNCE_v1-3_preprocessed/
    │   ├── train/train.json.gz
    │   ├── val_seen/val_seen.json.gz
    │   └── val_unseen/val_unseen.json.gz
    └── RxR_VLNCE_v0/
        ├── train/train_guide.json.gz
        ├── val_seen/val_seen_guide.json.gz
        └── val_unseen/val_unseen_guide.json.gz
```

**1. Matterport3D scenes.** Access requires agreeing to the Matterport3D terms of use. Follow the instructions on the [Matterport3D project page](https://niessner.github.io/Matterport/) to obtain `download_mp.py`, then download the Habitat data:

```bash
# download_mp.py is a Python 2.7 script
python download_mp.py --task habitat -o data/scene_datasets/mp3d/
```

Extract the archive so that every scene is at `data/scene_datasets/mp3d/{scene}/{scene}.glb`.

**2. R2R-CE and RxR-CE episodes.** Navigent is evaluated on the standard [VLN-CE](https://github.com/jacobkrantz/VLN-CE#data) episode files, `R2R_VLNCE_v1-3_preprocessed` and `RxR_VLNCE_v0`:

```bash
pip install gdown
mkdir -p data/datasets && cd data/datasets
gdown "https://drive.google.com/uc?id=1fo8F4NKgZDH-bPSdVU3cONAkt5EW-tyr"   # R2R_VLNCE_v1-3_preprocessed.zip (250 MB)
gdown "https://drive.google.com/uc?id=145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t"   # RxR_VLNCE_v0.zip
unzip -q R2R_VLNCE_v1-3_preprocessed.zip
unzip -q RxR_VLNCE_v0.zip
cd ../..
```

Check that the extracted files match the layout above. Any Habitat-format R2R-CE or RxR-CE episode file works: pass its path with `--data-path`, and pass the folder that contains `mp3d/` with `--scenes-dir`.

## 🧪 Evaluation

The paper reports the val-unseen splits used throughout the VLN-CE literature: all 1,839 R2R-CE episodes, and the 3,669 RxR-CE episodes with English guide instructions (`en-US` and `en-IN`). Both benchmarks use the same entry point. An evaluation has two steps: register the episodes, then run them.

**R2R-CE val-unseen**

```bash
DATASET=data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz
SCENES=data/scene_datasets

python scripts/make_registration.py --dataset "$DATASET" --split val_unseen \
  --output registrations/r2r_val_unseen.json
python -m eval --registration registrations/r2r_val_unseen.json \
  --data-path "$DATASET" --scenes-dir "$SCENES" \
  --episode all --gpu 0 --workers 4 --output-root outputs/r2r_val_unseen
```

**RxR-CE val-unseen (English)**

The RxR-CE guide file mixes English, Hindi and Telugu instructions, so the English episodes are selected first and registered with `--ids-file`.

```bash
DATASET=data/datasets/RxR_VLNCE_v0/val_unseen/val_unseen_guide.json.gz
SCENES=data/scene_datasets

python - <<'EOF'
import gzip, json
path = "data/datasets/RxR_VLNCE_v0/val_unseen/val_unseen_guide.json.gz"
episodes = json.load(gzip.open(path, "rt", encoding="utf-8"))["episodes"]
ids = [str(e["episode_id"]) for e in episodes if e["instruction"]["language"] in ("en-US", "en-IN")]
json.dump(ids, open("rxr_val_unseen_en_ids.json", "w"))
print(len(ids), "English episodes")
EOF

python scripts/make_registration.py --dataset "$DATASET" --split val_unseen \
  --ids-file rxr_val_unseen_en_ids.json --output registrations/rxr_val_unseen_en.json
python -m eval --registration registrations/rxr_val_unseen_en.json \
  --data-path "$DATASET" --scenes-dir "$SCENES" \
  --episode all --gpu 0 --workers 4 --output-root outputs/rxr_val_unseen_en
```

**Subsets.** `make_registration.py --ids-file ids.json` registers only the episode IDs listed in a JSON array; this is how to run a smaller set such as the 100-episode Open-Nav subset used for the ablations (its episode IDs are not bundled here). Without `--ids-file`, every episode in the file is registered. At run time, `--episode 12,57,301` restricts a run to some of the registered IDs.

**Long runs.**

- Every decision is a model call, and the two evaluations add up to 5,508 episodes. Try a few episodes before launching a full run.
- `--workers N` runs N episodes at a time, each in its own process, with its log in `worker.log` inside the episode folder.
- Runs resume: repeat the same command and finished episodes are skipped. The exit status is `0` when every selected episode has finished and `2` otherwise.
- `--summarize` recomputes the summary from saved results without running anything.
- Saved results are tied to the options (paths included), the dataset file and the source of `eval/` and `config/`. After changing any of them, use a new `--output-root`.

**Options of `python -m eval`**

| Option | Meaning | Default |
| --- | --- | --- |
| `--registration` | Registration file written by `scripts/make_registration.py` | required |
| `--data-path` | Habitat episode file (`.json` or `.json.gz`); `{split}` is expanded | required |
| `--scenes-dir` | Folder that contains `mp3d/` | required |
| `--episode` | One episode ID, comma-separated IDs, or `all` | `all` |
| `--provider` | Model provider; `codex` is the only choice | `codex` |
| `--output-root` | Where results are written | `outputs/` |
| `--gpu` | GPU used by Habitat-Sim | `0` |
| `--workers` | Episodes run in parallel | `1` |
| `--action-horizon` | `4_to_3` predicts four commands and executes the first three before re-observing; `3_to_2` and `free` are the alternatives | `4_to_3` |
| `--route-review-policy` | When the route review runs: `periodic` (every 10 completed decisions), `active` or `stage_stall` | `periodic` |
| `--decisions` | Limit on decisions per episode; `0` leaves only the 400-action limit | `0` |
| `--chunk-end` | Pause each episode before this decision, to be resumed later | unset |
| `--preflight` | Print the evaluation settings and exit | off |
| `--summarize` | Validate and summarize saved results only | off |

**Settings.** An episode succeeds when the agent stops within 3.0 m of the goal. Each episode allows at most 400 primitive actions; a forward step is 0.25 m and a turn is 15°. The agent receives multi-view RGB, its measured pose relative to the start, and up to eight earlier panoramas; it receives no map. The sensor rig is defined in `config/sensor_rig.json` and the simulator settings in `config/habitat.yaml`.

## 🔁 Self-Improvement

Navigent has no gradient training: the model weights stay frozen. What takes the place of training is an offline self-improvement loop that edits the navigation prompt and the critic code, using TRAIN episodes only.

```bash
cd self_improvement
python self-improvement.py \
  --dataset ../data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz \
  --output output
```

What the loop does:

1. **Fix the task set.** It samples 50 TRAIN episodes spread across scenes with a fixed seed and writes them to `output/train_tasks.json`. `make_train_tasks.py` produces this file on its own.
2. **Run the parent version** on those tasks and collect every trace. `v0` is a frozen copy of the checkout.
3. **Diagnose and propose.** Failed episodes, with the successful ones as controls, go to the Codex CLI, which returns exactly three independent patches. A patch may touch only `eval/` and `config/`.
4. **Replay.** Each patch is applied to its own copy of the parent and replayed on the same 50 tasks.
5. **Select.** A candidate is scored by repairs minus regressions. The best candidate with a positive score becomes the next parent; otherwise the parent is kept.

The loop runs up to five rounds and stops early when the parent has no failures. It resumes from an existing output folder, and it never modifies the checkout: every version lives under `output/versions/`. The folder layout is described in [self_improvement/README.md](self_improvement/README.md).

Two paths are fixed in `self_improvement/engine.py`: scenes are read from `data/scene_datasets` in the repository root, and GPU 0 is used.

`output/final.json` names the selected version. To evaluate it, run the [evaluation](#-evaluation) commands from inside that version's folder, with absolute paths for the registration, dataset, scenes and output:

```bash
cd self_improvement/output/versions/<selected_version>
python -m eval --registration /abs/path/registrations/r2r_val_unseen.json \
  --data-path /abs/path/val_unseen.json.gz --scenes-dir /abs/path/scene_datasets \
  --episode all --gpu 0 --output-root /abs/path/outputs/r2r_val_unseen_selected
```

## 📁 Outputs

```text
outputs/r2r_val_unseen/
├── summary_<hash>.json                # aggregate over the selected episodes
└── codex_4_to_3_<episode>_d0/         # <provider>_<action-horizon>_<episode>_d<decisions>
    ├── registration.json              # options, source hashes and task this run is tied to
    ├── state.json                     # running | complete | resumable_hold | error
    ├── worker.log                     # multi-episode runs only
    └── run/
        ├── result.json                # status, success, spl, metrics, steps, decisions
        ├── trajectory.json            # one record per decision: model output and executed actions
        ├── recovery_events.json       # events raised by the execution critic
        └── ...                        # per-decision requests, responses and images
```

Fields of `summary_<hash>.json`:

| Field | Paper column |
| --- | --- |
| `sr` | SR |
| `spl` | SPL |
| `navigation_error_m` | NE |
| `oracle_success_rate` | OSR |
| `ndtw`, `sdtw` | nDTW, SDTW (when the episode file has reference paths) |
| `sdk_usd` | Model cost, when the CLI reports it |
| `expected`, `completed`, `missing`, `complete` | Progress of the selection |
| `rows` | Per-episode results |

The averages stay `null` until every selected episode has finished.

## 🧩 Repository Layout

```text
config/                   navigation and review prompts, output schemas, Habitat and sensor settings
eval/                     evaluation runtime
├── cli.py                entry point of `python -m eval`
├── runtime.py            episode loop
├── navigation.py         backend that calls the model adapters
├── model.py              navigation model adapter (Codex CLI)
├── model_reviewer.py     route review adapter (Codex CLI)
├── contracts.py          action contract and action horizons
├── critics.py            execution critic
├── geometry.py           pose, forward clearance and target-anchor geometry
├── entrances.py          entrance candidates
├── memory.py             historical views and route-review memory
├── visited_nodes.py      visited nodes and return along the recorded path
├── sensors.py            Habitat sensor rig
├── habitat_datasets.py   RxR episode loader
├── measures.py           oracle success and oracle navigation error
└── evaluation.py         registrations, trajectory scores and summaries
scripts/                  make_registration.py
self_improvement/         offline self-improvement loop
```

## 🩺 Troubleshooting

- **`Install compatible Habitat-Sim, Habitat-Lab and Habitat-Baselines`**: the Habitat packages could not be imported. Check the environment, or set `HABITAT_LAB_PATH`.
- **`Codex CLI not found; set NAV_CODEX_BIN`**: `codex` is not on `PATH`.
- **`data-path must be a file and scenes-dir must be a directory`**: `--scenes-dir` should be the folder that contains `mp3d/`.
- **`Saved run configuration differs`**: the output folder was created with other options, another dataset file or different source. Use a new `--output-root`.
- **`Episode is already running`**: another process holds that episode's lock.

## 📝 Citation

```bibtex
@article{zhou2026navigent,
  title   = {{Navigent}: A Geometry-Grounded Agentic Framework for Vision Language Navigation},
  author  = {Zhou, Xinyu and Cai, Weiren and Chen, Yitong and Yuan, Shenghai and Mu, Zihang and
             Ma, Boyu and Dong, Jiahua and Lu, Yanshuo and Bai, Jiaqi and Yang, Jianfei},
  journal = {arXiv preprint arXiv:2611.34249},
  year    = {2026}
}
```

## 📄 License and Acknowledgements

See [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) and [NOTICE](NOTICE) for the license text and third-party attribution. Navigent builds on [Habitat](https://github.com/facebookresearch/habitat-lab), the [VLN-CE](https://github.com/jacobkrantz/VLN-CE) ports of R2R and RxR, and [Matterport3D](https://niessner.github.io/Matterport/). Parts of `eval/visited_nodes.py` follow the NavGPT-3 simulator harness, as recorded in NOTICE.
