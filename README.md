# From Imitation Learning to VLA: training, evaluating and stress-testing manipulation policies in simulation

**中文摘要：** 在单张 RTX 5070（12 GB）上，从 ACT、手写行为克隆一路做到 VLA。SmolVLA 在 LIBERO 四个套件上用官方约 20% 的训练量达到 85.5%（论文约 87%）；发现动作块执行步数是影响最大的推理参数（long 套件 43% → 73%）；用对照实验检验机器人数据预训练和 LoRA；在 LIBERO-Plus 扰动下评测泛化，自训模型从 85.5% 降到 19%，π0.5 保持 84%。所有数字都来自 `results/` 里的表格和可复现的脚本。

Everything here was run on **one RTX 5070 (12 GB)** with [LeRobot](https://github.com/huggingface/lerobot) 0.6.2.

## Key results

**1. SmolVLA on LIBERO** (execute 10 steps per action chunk; 1200 episodes per model = 4 suites × 10 tasks × 10 episodes × 3 eval seeds; full table in `results/libero_main.csv`)

| Model | Spatial | Object | Goal | Long | Avg [95% CI] |
|---|---|---|---|---|---|
| SmolVLA, action expert trained from scratch (ours, 40k steps, ~20% of the official budget) | 82.3 | 95.0 | 91.3 | 73.3 | **85.5** [83.4, 87.4] |
| SmolVLA, full fine-tune from `smolvla_base` | 75.3 | 92.7 | 91.3 | 58.3 | 79.4 [77.0, 81.6] |
| SmolVLA, LoRA r=64 from `smolvla_base` (3% trainable params) | 67.3 | 87.3 | 75.0 | 42.0 | 67.9 [65.2, 70.5] |
| π0.5, official `lerobot/pi05_libero_finetuned` (reference) | 98.0 | 99.7 | 95.7 | 94.3 | 96.9 [95.8, 97.8] |

**2. Action-chunk execution horizon is the single biggest inference knob.** Same checkpoint, only `n_action_steps` changed (Long suite): 1 → 57%, 5 → 66%, **10 → 73%, 20 → 75%**, 50 (default) → 43%. The 4-suite average goes from 61.5% to 83.8%. The drop is asymmetric: re-planning every step makes flow-matching samples switch between modes; executing 50 steps open-loop (2.5 s at 20 Hz) cannot correct mistakes.

**3. Robot-data pretraining did not help here.** Starting the action expert from `smolvla_base` (pretrained on community SO-100 data, joint-space actions) was no better than training it from scratch, with full data (79.4 vs 85.5) or with only 10% of the demos (52.9 vs 54.0). Most likely cause: an action-space mismatch (absolute joint angles vs. end-effector deltas). LoRA (q/v only, r=64) underfits further (final loss 0.342 vs 0.291). Caveat: one training seed per setting.

**4. In-distribution success ≠ generalization.** On [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) perturbations (25 sampled tasks × 4 suites = 100 episodes per category):

| Perturbation | SmolVLA (ours) | SmolVLA (base FT) | SmolVLA (LoRA) | π0.5 |
|---|---|---|---|---|
| None (standard LIBERO) | 85.5 | 79.4 | 67.9 | 96.9 |
| Light | 40 | 28 | 18 | 100 |
| Background texture | 32 | 17 | 14 | 100 |
| Object layout | 26 | 15 | 13 | 80 |
| Language rewrite | 14 | 7 | 2 | 90 |
| Robot initial state | 1 | 3 | 2 | 75 |
| Camera viewpoint | 0 | 9 | 2 | 59 |

The gap to π0.5 grows from 11 points to 65 points under perturbation. Camera viewpoint and robot initial state are near zero for every SmolVLA variant (all three share the same frozen VLM).

**5. ACT on ALOHA bimanual transfer (sim).** Found that the gym_aloha reward gives full score on the first finger contact even if the cube is later dropped; wrote a strict success check (cube held above 10 cm with no table or right-hand contact for the last 50 steps) and fixed the ported scripted expert (left-hand meet height +2.5 cm), giving 200/200 true handovers. Then compared demo count, demo position coverage (Halton low-discrepancy layout: 81% → 90% on a held-out test seed range), human/scripted style mixing and a wrist camera, checked with 5 training seeds.

**6. Hand-written behavior cloning on PushT.** Dataset, CNN policy, training and evaluation written from scratch in PyTorch. Action chunking raises mean max coverage from 0.15 (chunk 1) to 0.34 (chunk 16), but success stays ≤ 7%: MSE regression averages multimodal actions, which motivates generative action heads (diffusion / flow matching).

## Repository layout

| Path | What it does |
|---|---|
| `act_aloha/scripted_expert.py` | Scripted bimanual expert, ported from the ACT repo, with the hand-over height fix |
| `act_aloha/gen_scripted_demos.py` | Generates demos (EE-space pass, then joint-space replay), strict success check, random or Halton layouts |
| `act_aloha/convert_to_lerobot.py` | Replays demos, renders cameras and writes a LeRobot dataset |
| `act_aloha/make_mix_dataset.py` | Builds human/scripted mixed datasets |
| `act_aloha/train_act.sh`, `run_act_evals.sh` | ACT training and evaluation (temporal ensembling / execute 100 / execute 20) |
| `act_aloha/eval_logged.py` | Step-by-step logged evaluation with lenient, strict and "held" success metrics |
| `act_aloha/debug/` | Replay-determinism diagnostics used while porting the expert |
| `bc_pusht/` | Hand-written behavior cloning on PushT (`data.py`, `model.py`, `train.py`, `eval_bc.py`) |
| `vla_libero/train_smolvla.sh` | SmolVLA training: `scratch`, `base` (full fine-tune) or `lora` |
| `vla_libero/eval_libero.sh`, `aggregate.py` | LIBERO evaluation over 3 seeds and result aggregation with Wilson CIs |
| `vla_libero/libero_plus/` | Isolated LIBERO-Plus install, perturbation sampling and evaluation |
| `results/` | All numbers above as CSV |

## Reproduce

```bash
# environment: LeRobot 0.6.2 with extras
pip install -e "lerobot[smolvla,libero,pi,peft]"
bash vla_libero/train_smolvla.sh scratch 40000                         # ~5.3 h on an RTX 5070
bash vla_libero/eval_libero.sh outputs/smolvla_scratch_40000/checkpoints/last/pretrained_model scratch40k
python vla_libero/aggregate.py scratch40k
```

## Known issues found along the way

- LIBERO-Plus sensor-noise tasks fail with NumPy 2 (`np.float_`) and with a 360×360 vs 256×256 image-size mismatch between LeRobot's renderer and LIBERO-Plus noise maps (see `vla_libero/libero_plus/SETUP.md`).
- The official `HuggingFaceVLA/smolvla_libero` checkpoint scores 64% under the current LeRobot LIBERO pipeline (paper ~87%), while π0.5 reproduces 96.9% in the same pipeline, so the mismatch is specific to that checkpoint/version.

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot), [gym-aloha](https://github.com/huggingface/gym-aloha), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [SmolVLA](https://huggingface.co/lerobot/smolvla_base). `act_aloha/scripted_expert.py` is adapted from [ACT](https://github.com/tonyzhaozh/act) (MIT License, Copyright (c) 2023 Tony Z. Zhao; see `licenses/ACT_LICENSE`).
