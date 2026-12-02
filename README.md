# DEFT-RLVR: Deferred Exposure of Future Trajectories for Verifiable Reasoning

Official implementation of **Deferred Exposure of Future Trajectories for Verifiable Reasoning in Autonomous Driving VLMs**.

**Reason from the scene first. Reveal candidate trajectories second. Verify the decision exactly.**

[Paper](https://arxiv.org/abs/2608.01755) · [Model](https://huggingface.co/hzxllll/DEFT-RLVR-model-HF) · [Data](https://huggingface.co/datasets/hzxllll/AD-MCQ)

## 🧭 Contents

- [Updates](#-updates)
- [Overview](#-overview)
- [Main Results](#-main-results)
- [Installation](#%EF%B8%8F-installation)
- [Model and Data](#%EF%B8%8F-model-and-data)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Repository Layout](#-repository-layout)
- [Citation](#-citation)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)
- [Contact](#-contact)

## 🔥 Updates

- `[Dec 3, 2026]` DEFT-RLVR has been accepted to **AAAI 2027**.
- `[Aug 4, 2026]` Released the DEFT-RLVR code, model checkpoints, and AD-MCQ data.
- `[Aug 3, 2026]` Released the [DEFT-RLVR paper](https://arxiv.org/abs/2608.01755) on arXiv.

## 📖 Overview

Vision-language-action models commonly use chain-of-thought supervision to improve autonomous-driving reasoning. When the teacher sees the logged ground-truth future trajectory before reasoning, however, it can rationalize the revealed outcome instead of deriving a decision from scene evidence. We call this failure mode **trajectory anchoring bias**.

<p align="center">
  <a href="assets/readme/motivation.pdf">
    <img src="assets/readme/motivation.svg" width="900" alt="Ground-truth trajectory exposure can induce post-hoc rationalization and hallucination." />
  </a>
</p>

DEFT-RLVR introduces two components:

1. **AD-MCQ** converts trajectory-level planning into selection among explicit trajectory candidates. This preserves braking, speed, and lateral-geometry distinctions while enabling exact verification without open-ended coordinate generation.
2. **DEFT** separates candidate-blind scene reasoning from trajectory grounding. The policy first commits to a high-level decision using only the scene, then sees the candidates and selects the trajectory that matches that decision.

The two turns are optimized jointly with GRPO. Exact MCQ correctness supplies the outcome reward, while an optional question-specific rubric supervises the candidate-blind reasoning process. The RL stage starts directly from the base VLM; no cold-start SFT is required.

<p align="center">
  <a href="assets/readme/framework.pdf">
    <img src="assets/readme/framework.svg" width="1000" alt="AD-MCQ construction and the two-turn DEFT-RLVR framework." />
  </a>
</p>

The prompts used by the released pipeline are **ground-truth-leak-free**: the teacher, policy, and rubric judge never receive the oracle trajectory or oracle option. `oracle_letter` is used only inside the reward function to score the final choice.

## 📊 Main Results

On AD-MCQ-500, DEFT-RLVR improves both trajectory selection and candidate-blind reasoning while preserving the aggregate general visual capability of the base model.

| Model | Method | AD-MCQ ACC ↑ | CFS ↑ | HLD ↑ | General visual avg. ↑ |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-8B-Instruct | Base | 28.1 | — | — | 54.81 |
| Qwen3-VL-8B-Instruct | DEFT, training-free | 56.6 | 0.431 | 0.425 | — |
| Qwen3-VL-8B-Instruct | **DEFT-RLVR** | **77.9** | **0.658** | **0.501** | **56.09** |
| Qwen3.5-4B | Base | 34.0 | — | — | 52.56 |
| Qwen3.5-4B | DEFT, training-free | 65.6 | 0.738 | 0.481 | — |
| Qwen3.5-4B | **DEFT-RLVR** | **82.2** | **0.822** | **0.582** | **53.24** |

`CFS` is the causal-faithfulness score for the candidate-blind rationale. `HLD` measures consistency between the high-level decision and the selected trajectory.

<p align="center">
  <a href="assets/readme/rl_dynamics.pdf">
    <img src="assets/readme/rl_dynamics.svg" width="900" alt="Training dynamics of the Qwen3-VL-8B-Instruct RLVR variants." />
  </a>
</p>

The learned capability also transfers across candidate-set constructions: DEFT-RLVR outperforms training-free DEFT across all 20 evaluated combinations of candidate count and hard-negative similarity.

<p align="center">
  <a href="assets/readme/candidate_robustness.pdf">
    <img src="assets/readme/candidate_robustness.svg" width="620" alt="Robustness across candidate counts and hard-negative similarity settings." />
  </a>
</p>

## ⚙️ Installation

### Clone the repository

```bash
git clone <DEFT-RLVR-repository-url>
cd DEFT-RLVR
```

### Create the runtime environment

The released training scripts target Python 3.12 and expect an environment named `autovla_overlay_py312`:

```bash
conda create -y -n autovla_overlay_py312 python=3.12
conda activate autovla_overlay_py312

python -m pip install -e third_party/verl
python -m pip install -r requirements.txt
bash install.sh
```

The committed `environment.yml` and pinned `requirements.txt` originated from an earlier Python 3.9 environment. Treat them as dependency manifests: some pins may need to be relaxed for Python 3.12, CUDA, or your local PyTorch build.

Additional runtime notes:

- Install a CUDA-compatible `vllm` separately. The development cluster used a PPU-specific vLLM build that is not included in this repository.
- The Waymo codebook reconstruction stage additionally requires the Python 3.9 `autovla_waymo_py39` environment.
- The default recipes target large multi-GPU nodes. Adjust tensor parallelism, batch sizes, sequence lengths, and offloading for different hardware.

## 🗂️ Model and Data

| Resource | Release status | Expected local location |
|---|---|---|
| Paper | [arXiv:2608.01755](https://arxiv.org/abs/2608.01755) | — |
| DEFT-RLVR checkpoints | [Hugging Face](https://huggingface.co/hzxllll/DEFT-RLVR-model-HF) | `${MODEL_ROOT}/` |
| AD-MCQ data | [Hugging Face](https://huggingface.co/datasets/hzxllll/AD-MCQ) | `../DEFT-RLVR-data/` |
| Base policy | Qwen3-VL-8B-Instruct | `${MODEL_ROOT}/` |
| Teacher | Qwen3.5-397B-A17B | `${MODEL_ROOT}/` |
| Rubric judge | Qwen3.6-35B-A3B | `${MODEL_ROOT}/` |

The processed release data is expected to contain:

```text
DEFT-RLVR-data/
├── data/      # RL, validation, CoT, and rubric JSONL files
└── media/     # localized multi-camera videos and frames
```

Stage 1 reconstruction requires raw trajectory vectors and oracle-annotated records that are not part of the release. The processed data supports the released RL, distillation, and evaluation workflows directly.

## 🚀 Quick Start

Export the three main roots:

```bash
export PROJECT_ROOT=/path/to/workspace
export ARTIFACT_ROOT=/path/to/writable/outputs
export MODEL_ROOT=/path/to/models
```

Place `DEFT-RLVR-data/` next to this repository, then localize the media paths:

```bash
python tools/data_pipeline/localize_paths.py \
  --jsonl '../DEFT-RLVR-data/data/*.jsonl' \
  --data-root "$(cd ../DEFT-RLVR-data && pwd)"
```

Run the two-step smoke RL job:

```bash
bash scripts/local/run_causal_mcq_rl_smoke_local.sh
```

This checks data loading, video decoding, the two-turn agent loop, GRPO, and checkpoint writing. The default development configuration assumes a 16-GPU node; reduce the parallelism and batch settings before running on smaller hardware.

## ⚡ Training

### Single-node GRPO

Correctness-only reward:

```bash
bash scripts/local/run_causal_mcq_rl_norubric_local.sh
```

Rubric-supervised reward:

```bash
# Terminal 1: start the rubric judge
bash scripts/local/serve_judge_local.sh

# Terminal 2: run DEFT-RLVR
bash scripts/local/run_causal_mcq_rl_rubric_local.sh
```

The shared entry point is `scripts/verl/grpo_causal_mcq_twoturn.sh`. Reward behavior is selected with `CAUSAL_MCQ_RUBRIC_MODE`:

| Mode | Value | Reward |
|---|---|---|
| Correctness only | `off` | `mcq_correct` |
| Fixed four-axis rubric | `legacy4axis` | `mcq_correct × rubric` |
| Question-specific rubric | `perquestion` | `mcq_correct × rubric` |

### Multi-node GRPO

Start Ray on the head node:

```bash
bash scripts/multi_node/start_ray_head.sh
```

Join each worker:

```bash
RAY_HEAD_HOST=<head-ip> bash scripts/multi_node/start_ray_worker.sh
```

Launch training from the head node:

```bash
RAY_HEAD_HOST=<head-ip> bash scripts/multi_node/run_causal_mcq_rl_4node.sh
```

`ARTIFACT_ROOT`, `MODEL_ROOT`, and `MCQ_RL_DATA_ROOT` must be visible from every node.

### Distillation

Generate two-turn teacher responses and train the student:

```bash
export INPUT=../DEFT-RLVR-data/data/causal_mcq_rl_5000_frames_rubrics.jsonl
bash scripts/cot_annotation/run_distill_twoturn_annotate.sh

export ANN_JSONL=<annotated_distill_twoturn.jsonl>
bash scripts/local/run_distill_sft_local.sh
```

## 📈 Evaluation

### General visual capability

```bash
export LMUData=/path/to/vlmevalkit-cache
export MODELS_SPEC="model_name=/path/to/hf-checkpoint"
bash scripts/eval/run_bench12_eval_local.sh
```

This entry starts a local vLLM server and runs the configured 12-benchmark suite through the vendored VLMEvalKit. Individual datasets remain subject to their upstream availability and licenses.

### AD-MCQ-500 open-reasoning evaluation

```bash
export CKPTS_OVERRIDE="model_name=/path/to/hf-checkpoint"
bash scripts/eval/run_mcq500_open_eval_local.sh
```

The pipeline produces MCQ accuracy, candidate-blind causal-faithfulness scores, and high-level-decision consistency metrics.

For a correctness-only validation dump without a judge:

```bash
bash scripts/eval/run_mcq500_valonly_local.sh
```

## 📁 Repository Layout

```text
assets/readme/             Vector SVG previews and source PDFs from the paper
dataset_utils/             Prompt preprocessing utilities
docs/                      Methodology and evaluation notes
scripts/
  cot_annotation/          Teacher serving and sharded annotation
  data_pipeline/           Codebook and AD-MCQ construction
  env/                     Environment activation helpers
  eval/                    General-vision and AD-MCQ evaluation
  local/                   Single-node RL, judge, and distillation entries
  multi_node/              Ray head, worker, and four-node launchers
  verl/                    Shared two-turn GRPO entry and agent-loop config
tools/
  analysis/                Evaluation aggregation
  cot_annotation/          Blind-MCQ prompt and annotation utilities
  data_pipeline/           Data conversion, localization, and filtering
  reward/                  Exact-choice and rubric rewards
  traj_codebook/           Trajectory codebook and similarity tools
  verl_agent_loops/        Two-turn candidate-blind agent loop
  verl_sft/                Distillation dataset and SFT wrappers
third_party/
  verl/                    Vendored RL training engine
  VLMEvalKit/              Vendored evaluation framework
```

## 📝 Citation

If you use DEFT-RLVR in your research, please cite:

```bibtex
@article{huang2026deferred,
  title={Deferred Exposure of Future Trajectories for Verifiable Reasoning in Autonomous Driving VLMs},
  author={Huang, Zixuan and Zhou, Yang and Wang, Kaixuan and Zhang, Guli and Xie, Hongyan and Zhu, Yakun and Geng, Hao and Ban, Yikun and Wang, Deqing},
  journal={arXiv preprint arXiv:2608.01755},
  year={2026}
}
```

## 📄 License

This repository is distributed under the terms in [LICENSE](LICENSE). Third-party code, datasets, model checkpoints, and other assets remain subject to their original licenses and terms.

## 🙏 Acknowledgements

DEFT-RLVR builds on [verl](https://github.com/volcengine/verl) for reinforcement learning and [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for vision-language evaluation. We thank the maintainers and contributors of these projects.

## 📧 Contact

For questions about the paper or code, contact Zixuan Huang at `huang_zx@buaa.edu.cn`.
