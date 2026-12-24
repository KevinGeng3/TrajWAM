# TrajWAM: An Efficient Trajectory-Guided World Action Model for Dynamic Robotic Manipulation

<p align="center">
  <a href="https://arxiv.org/abs/2610.25763"><img alt="arXiv:2610.25763" src="https://img.shields.io/badge/arXiv-2610.25763-B31B1B"></a>
  <a href="https://kevingeng3.github.io/TrajWAM/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-164863"></a>
  <a href="https://kevingeng3.github.io/TrajWAM/#video"><img alt="Video demo" src="https://img.shields.io/badge/Video-Demo-087F75"></a>
  <a href="https://huggingface.co/datasets/KevinGeng3/TrajWAM-DOMINO"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-DOMINO-F2BC45"></a>
  <a href="https://huggingface.co/KevinGeng3/TrajWAM-Base"><img alt="Hugging Face Base Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Base%20Model-F2BC45"></a>
</p>

<p align="center">
  Haohan Geng<sup>†</sup>, Sha Zhang<sup>†</sup>, Weishuo Sun<sup>†</sup>, Guanting Ye, Wenhao Yu,<br>
  Yuang Xie, Qicheng Zeng, Peng Ye, Jiajun Deng, Jianmin Ji<sup>*</sup><br>
  <sup>†</sup>Equal contribution &nbsp; <sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#results">Results</a> · <a href="#installation">Installation</a> · <a href="#data-preparation">Data</a> · <a href="#training">Training</a> · <a href="#inference">Inference</a> · <a href="#evaluation">Evaluation</a> · <a href="#citation">Citation</a>
</p>

![TrajWAM architecture. Left: training with trajectory control. Right: online mask prediction followed by one-step video and action generation.](assets/framework.png)

## Overview

In dynamic manipulation, a robot must anticipate where a target will be when the gripper reaches it. A world action model can predict a plausible future scene while missing the motion of a small target. Iterative video and action denoising further delays the robot's response.

**TrajWAM** makes the target's future trajectory an explicit condition for video prediction. The action expert then plans from the resulting video features. We preserve this connection when distilling the policy for one-step inference.

- **Object motion prediction.** A U-Net forecasts eight future masks from four observations of the target object. The mask sequence captures changes in position, shape and orientation in the camera view.
- **Trajectory-guided action generation.** A lightweight Trajectory ControlNet injects motion information into each block of a pretrained video transformer. Asymmetric attention lets action tokens read the trajectory-conditioned video features while keeping video prediction independent of action tokens.
- **One-step inference.** We distill the video generator, realign the ControlNet with the distilled video features, then train the action expert to reproduce the multi-step teacher's action chunks in a single step.

## Results

### Dynamic manipulation on DOMINO

Across 35 tasks, TrajWAM achieves a **43.54% success rate** and a **54.07 manipulation score**. Compared with InternVLA-A1.5, success rate improves by 14.24 percentage points while inference latency drops from 552.2 to 108.5 ms.

| Method | Success rate ↑ | Manipulation score ↑ | Inference latency ↓ |
| :--- | ---: | ---: | ---: |
| π₀.₅ | 9.63% | 26.17 | 59.1 ms |
| PUMA | 17.20% | 34.97 | 85.4 ms |
| Fast-WAM | 21.97% | 37.27 | 183.7 ms |
| InternVLA-A1.5 | 29.30% | 42.50 | 552.2 ms |
| **TrajWAM** | **43.54%** | **54.07** | **108.5 ms** |

Selected results from [Table I](https://kevingeng3.github.io/TrajWAM/#results). We evaluated TrajWAM on 100 episodes per task using SAM3 for observed target masks.

### One-step video prediction

[![Recorded and predicted video on three DOMINO tasks: placing a bottle on a pad, bread in a basket and a fan on a pad.](assets/domino.gif)](https://kevingeng3.github.io/TrajWAM/#video)

**Top:** recorded DOMINO demonstrations. **Bottom:** one-step video predictions conditioned on the demonstrations' future masks. During closed-loop inference, the mask predictor estimates these trajectories online. [Watch the full video →](https://kevingeng3.github.io/TrajWAM/#video)

## Installation

This repository provides the DOMINO implementation of TrajWAM. The [dataset](https://huggingface.co/datasets/KevinGeng3/TrajWAM-DOMINO) and [base model](https://huggingface.co/KevinGeng3/TrajWAM-Base) are available on Hugging Face. The training steps below produce the policy, mask predictor and optional one-step student checkpoints.

Use Linux, FFmpeg and NVIDIA GPUs with BF16 support. Run the following commands from the repository root to install the [`trajwam` package](src/trajwam/) in a fresh Python 3.10 environment.

```bash
conda create -n trajwam python=3.10 -y
conda activate trajwam
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -c "import trajwam; print(trajwam.__file__)"
```

The example uses CUDA 12.8. For another supported build, select the matching [PyTorch 2.7.1 wheel index](https://pytorch.org/get-started/previous-versions/) and keep `torchvision` at 0.22.1. Video decoding uses PyAV by default. To enable TorchCodec with compatible FFmpeg libraries, install `python -m pip install -e '.[torchcodec]'`.

The import check should print a path ending in `src/trajwam/__init__.py`. If you installed an earlier preview, rerun `python -m pip install -e .` from the updated checkout.

## Data preparation

Sign in with a Hugging Face account that has read access to both repositories. The preparation script downloads the files, checks their SHA-256 hashes and extracts the dataset.

```bash
huggingface-cli login
python scripts/prepare_assets.py
python scripts/check_data.py --stage teacher
```

| Resource | Local path | Contents |
| :--- | :--- | :--- |
| [TrajWAM-DOMINO](https://huggingface.co/datasets/KevinGeng3/TrajWAM-DOMINO) | `datasets/domino/` | 35 tasks × 50 demonstrations, three RGB views, 14-D states and actions, overhead target masks, handoff annotations and cached text embeddings |
| [TrajWAM-Base](https://huggingface.co/KevinGeng3/TrajWAM-Base) | `checkpoints/fastwam_release/` | Our pretrained `robotwin_uncond_3cam_384_joint.pt` and the corresponding normalization statistics |

The data check reads the first and last samples of each split. Expect **285,497 training windows** and **31,729 validation windows**. Wan components download on first use.

<details>
<summary>Local installation, text embeddings and offline Wan setup</summary>

If you already have the files, use this layout and run `python scripts/prepare_assets.py --local /path/to/bundle` in place of the download command. If the data is already extracted, start with `scripts/check_data.py`.

```text
bundle/
  dataset/
    domino.tar.gz
    text_embeddings.tar.gz
  model/
    robotwin_uncond_3cam_384_joint.pt
    robotwin_uncond_3cam_384_dataset_stats.json
```

- For mask predictor training alone, `python scripts/prepare_assets.py --predictor-only` extracts `domino.tar.gz`.
- To rebuild the 1,721 cached prompts, prepare the data with `python scripts/prepare_assets.py --skip-text`, then run `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface python scripts/precompute_text_embeds.py task=domino_trajwam`.

The Wan loader uses `./checkpoints` by default. Set `DIFFSYNTH_MODEL_BASE_PATH` to use a different Wan cache. For offline use, stage the required files under that directory and set `DIFFSYNTH_SKIP_DOWNLOAD=true`.

```text
Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model*.safetensors
DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors
DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors
Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/
```

Training with cached prompts uses the DiT shards and VAE. Text precomputation and inference also require the text encoder and tokenizer.

</details>

## Training

Train the **trajectory-conditioned policy** and **mask predictor** independently, in either order. The stage launcher runs on a single node; the number after each stage selects the GPU count. For the 10-step policy, proceed directly to [inference](#inference) after both runs. For one-step inference, also complete [distillation](#one-step-distillation).

### Trajectory-conditioned policy

```bash
bash scripts/train_stage.sh teacher 2
```

The [teacher configuration](configs/task/domino_trajwam.yaml) initializes the policy from the base model and trains the Trajectory ControlNet and rank-16 ActionDiT LoRA layers. Recorded future masks provide trajectory supervision. The policy split reserves five of the 50 demonstrations per task for validation.

| Setting | Reference run |
| :--- | :--- |
| Distributed training | BF16, DeepSpeed ZeRO-2 |
| Global batch size | 2 GPUs × 16 samples × 4 accumulation steps = 128 |
| Learning rate | `5e-5`, 250 warmup steps, cosine decay scheduled over 8,000 steps |
| Training budget | 4,906 optimizer updates |
| Policy weights | `runs/teacher/checkpoints/weights/step_004906.pt` |

Keep `runs/teacher/config.yaml` with the checkpoint. The inference launcher uses it to reconstruct the policy.

<details>
<summary>Inspect the configuration or run one GPU update</summary>

```bash
python scripts/train.py task=domino_trajwam --cfg job --resolve
STAGE_OUTPUT=./runs/smoke bash scripts/train_stage.sh teacher 1 \
  batch_size=1 gradient_accumulation_steps=1 max_steps=1 \
  fixed_validation.enabled=false save_training_state=false
```

The first command prints the resolved configuration. The second builds the full model and saves one update under `runs/smoke/`. For the reference run, adjust batch size or accumulation to keep the global batch at 128 when changing the GPU count.

The split manifest is `meta/joint_train_val_split_seed42_5per_task.json`. Handoff annotations cover 950 episodes across 19 tasks. Trajectory control stays active throughout the other 16 tasks.

</details>

### Mask predictor

```bash
export DOMINO_DATA=./datasets/domino
export PREDICTOR_RUN=./runs/domino_mask_predictor
bash scripts/train_mask_predictor.sh
```

The U-Net trains from scratch on `cam_high` masks. Four observations at `t−12, t−8, t−4, t` predict eight masks at `t+4, t+8, …, t+32`. The best checkpoint by validation loss is `runs/domino_mask_predictor/checkpoints/best.pt`.

Evaluate IoU and Dice and save eight visualizations under `eval_viz/`:

```bash
python scripts/eval_trajectory_mask_expert.py \
  --run-dir runs/domino_mask_predictor --split val --threshold 0.5 --num-viz 8
```

<details>
<summary>Predictor split, hyperparameters and CPU check</summary>

The predictor uses a global video split with seed 42: 1,575 training videos (218,053 windows) and 175 validation videos (23,923 windows). The wrapper restores the original task and filename order before shuffling. Keep the full mask videos, including their last frame, and retain `config.json` and `split.json` with the run.

We train for 20 epochs with 48 base channels, a batch size of 256, AdamW (learning rate `1e-3`, weight decay `1e-4`), gradient clipping at 1.0 and equal weights for BCE and soft Dice losses. Each window advances one frame. Masks are resized to 120 × 160 and binarized at 0.5.

Use `--no-preload-videos` to decode masks on demand. To check tensor shapes and loss on CPU:

```bash
bash scripts/train_mask_predictor.sh --device cpu --batch-size 2 \
  --num-workers 0 --no-preload-videos --dry-run
```

</details>

### One-step distillation

The video student starts from the base model. Adapter realignment combines that student with the trained teacher's ControlNet. Finally, the action student learns to match the 10-step teacher's action chunks using the realigned video features.

```bash
python scripts/check_data.py --stage video
bash scripts/train_stage.sh video 4

python scripts/prepare_assets.py --discriminator-only
python scripts/check_data.py --stage adapter
bash scripts/train_stage.sh adapter 4

python scripts/check_data.py --stage action
bash scripts/train_stage.sh action 4
```

| Stage | GPUs × batch per GPU | DeepSpeed | Checkpoint under `runs/` |
| :--- | :--- | :--- | :--- |
| [Video distribution matching](configs/task/domino_video.yaml) | 4 × 2 | ZeRO-2, CPU offload | `video/checkpoints/weights/step_005000.pt` |
| [ControlNet realignment](configs/task/domino_adapter.yaml) | 4 × 1 | ZeRO-2 | `adapter/checkpoints/weights/step_001000.pt` |
| [Action rollout distillation](configs/task/domino_action.yaml) | 4 × 1 | ZeRO-1 | `action/checkpoints/weights/step_002000.pt` |

`--discriminator-only` downloads `robotwin_uncond_3cam_384.pt` from [Fast-WAM](https://huggingface.co/yuanty/fastwam) to initialize the adapter discriminator. For offline installation, place this file under `bundle/model/` and add `--local /path/to/bundle` to that command.

The [distillation split](configs/data/domino_distill.yaml) uses all 1,750 episodes, including the teacher's validation episodes. We evaluate the student in closed-loop simulation.

## Inference

The policy server and DOMINO simulator run on the same host in separate Python environments. The launcher connects them over localhost and loads the trained mask predictor automatically.

### Set up the DOMINO simulator

Start at the TrajWAM root with Vulkan and FFmpeg installed. The following commands create a sibling checkout of DOMINO and apply the [evaluation patch](experiments/domino/evaluation.patch).

```bash
export TRAJWAM_ROOT="$PWD"
export DOMINO_ROOT="$(dirname "$TRAJWAM_ROOT")/DOMINO-trajwam"
git clone https://github.com/H-EmbodVis/DOMINO.git "$DOMINO_ROOT"
cd "$DOMINO_ROOT"
git checkout --detach 9fd12713f441dee7bdfb2e04a96fb46296598494
git apply --check "$TRAJWAM_ROOT/experiments/domino/evaluation.patch"
git apply "$TRAJWAM_ROOT/experiments/domino/evaluation.patch"
conda create -n domino-trajwam python=3.10 -y
conda activate domino-trajwam
bash script/_install.sh
python -m pip install msgpack
bash script/_download_assets.sh
export DOMINO_PYTHON="$(command -v python)"
cd "$TRAJWAM_ROOT"
conda activate trajwam
```

In a new shell, export `DOMINO_ROOT` and `DOMINO_PYTHON` again. They point to the simulator checkout and its Python executable, respectively.

### Run a closed-loop episode

Preview the resolved settings for `click_bell`, then launch the teacher:

```bash
python experiments/domino/evaluate.py click_bell --policy teacher --dry-run
python experiments/domino/evaluate.py click_bell --policy teacher --episodes 1 --seed 0
```

After distillation, run the one-step student on the same episode seed:

```bash
python experiments/domino/evaluate.py click_bell --policy fast --episodes 1 --seed 0
```

| Policy | Video / action steps | Configuration | Weights loaded in addition to the base model and mask predictor |
| :--- | :---: | :--- | :--- |
| `teacher` | 10 / 10 | `runs/teacher/config.yaml` | Teacher |
| `fast` | 1 / 1 | `runs/action/config.yaml` | Video student, realigned ControlNet and action student |

<details>
<summary>Custom checkpoint paths and launch options</summary>

The inference launcher automatically maps `fastwam.*` Hydra targets in earlier run configurations to `trajwam.*`. You can reuse the original `config.yaml` and checkpoint files.

Use a fresh `STAGE_OUTPUT` for each custom training run. Point subsequent stages to the corresponding weights using `TRAJWAM_TEACHER`, `TRAJWAM_VIDEO` and `TRAJWAM_ADAPTER`. Inference also accepts `TRAJWAM_ACTION`, `MASK_EXPERT_CHECKPOINT` and `TRAJWAM_CONFIG`. For example, to evaluate a custom teacher:

```bash
export TRAJWAM_CONFIG="$PWD/runs/my_teacher/config.yaml"
export TRAJWAM_TEACHER="$PWD/runs/my_teacher/checkpoints/weights/step_004906.pt"
export MASK_EXPERT_CHECKPOINT="$PWD/runs/domino_mask_predictor/checkpoints/best.pt"
python experiments/domino/evaluate.py click_bell --policy teacher --episodes 1
```

Set `TRAJWAM_CONFIG` to the matching action configuration or unset it before switching to `fast`. Use `--port` to change the server port from `29057` and `--help` to list supported tasks.

</details>

## Evaluation

The launcher uses `demo_clean_dynamic` with Aloha-AgileX, clean Level 1, dynamic coefficient 0.1 and unseen instruction variants. The robot executes joint-position commands for 15 simulation steps per action and replans every eight actions.

| Input | Default | Alternative |
| :--- | :--- | :--- |
| Observed masks | Simulator actor segmentation (`gt_actor`) | `--sam3 /path/to/checkpoint` for text-grounded segmentation |
| Contact gating | Simulator contacts (`oracle_contact_window`) | `--gate none` to disable gating |

**Table I protocol.** We used the one-step policy with SAM3 for observed masks and `--gate oracle_contact_window`. On the 19 Dynamic Interception tasks, the first simulator-reported gripper–target contact detected at a policy update disables trajectory conditioning for the rest of the episode. On the 16 Dynamic Tracking tasks, trajectory conditioning stays active throughout.

To run this configuration, install a compatible SAM3 predictor exposing `sam3.model_builder.build_sam3_predictor` in the training environment and supply its weights:

```bash
python experiments/domino/evaluate.py click_bell --policy fast \
  --episodes 100 --seed 0 --sam3 /path/to/checkpoint --gate oracle_contact_window
```

Replace `click_bell` with any of the [35 task names](experiments/domino/prompts.json). Each run writes `evaluation.yaml`, `_metrics.json`, `_episodes_detail.json` and `_metrics_report.txt` to `runs/eval/<policy>/<task>/seed<seed>_<timestamp>/`.

<details>
<summary>Simulator protocol and client/server tests</summary>

The patch adds rollout controls, metric logging and planner resets. It adjusts the press motions in `click_alarmclock` and `press_stapler` and the release of the bin contents in `dump_bin_bigbin`. These changes affect expert checks and scene dynamics. Use the same patched revision, seeds, episode count, mask source and gating settings when comparing policies.

With `DOMINO_ROOT` set, run the CPU tests from the TrajWAM root. Set `DOMINO_TEST_DATASET_ROOT` to the raw DOMINO scene metadata to include the optional scene test.

```bash
PYTHONPATH="$PWD/src:$PWD/experiments/domino" python -m unittest discover \
  -s experiments/domino/policy/TrajWAM -p 'test_*.py'
```

</details>

## Citation

If you use TrajWAM in your research, please cite our [paper](https://huggingface.co/papers/2610.25763):

```bibtex
@misc{geng_trajwam,
  title         = {{TrajWAM}: An Efficient Trajectory-Guided World Action Model for Dynamic Robotic Manipulation},
  author        = {Geng, Haohan and Zhang, Sha and Sun, Weishuo and Ye, Guanting and Yu, Wenhao and Xie, Yuang and Zeng, Qicheng and Ye, Peng and Deng, Jiajun and Ji, Jianmin},
  year          = {2026},
  eprint        = {2610.25763},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.25763}
}
```

## Acknowledgments

TrajWAM builds on [Fast-WAM](https://github.com/YuanTianYuan01/FastWAM), [Wan](https://github.com/Wan-Video/Wan2.2), [LeRobot](https://github.com/huggingface/lerobot) and [DOMINO](https://github.com/H-EmbodVis/DOMINO). Please also cite [DOMINO](https://arxiv.org/abs/2603.15620) when using the processed demonstrations.

## License

TrajWAM is released under the [MIT License](LICENSE). Third-party code retains its original license, including [Apache 2.0](licenses/Apache-2.0.txt) for the bundled LeRobot and NVIDIA components.
