# Compressing Thought into Depth (`inkling-latent-rl`)

> **Can Reinforcement Learning with Verifiable Rewards (RLVR) actively shift multi-step reasoning out of visible Chain-of-Thought (CoT) tokens and into recurrent transformer loops?**

This repository contains a controlled empirical RL post-training study on variable-depth looped transformers using [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (26.4B MoE, 24 layers, middle 12 layers looped $L \in \{1, \dots, 5\}$ times), trained with **Unsloth 4-bit QLoRA** and **TRL `GRPOTrainer`**.

---

## Core Hypothesis & Research Questions

Standard reasoning models think **horizontally** by emitting long verbal CoTs, growing latency and KV-cache memory linearly. Looped transformers can also think **vertically** by passing hidden states through a shared core block multiple times before emitting each token.

1. **Causal Migration:** Under identical token-budget squeezing via GRPO, do multi-loop models ($L = 3, 5$) sustain accuracy past the depth where a 1-loop model ($L = 1$) collapses?
2. **Task-Structure Boundary:** Does deterministic sequential state tracking (**Track A: N-hop pointer chasing**) compress cleanly into recurrent loops while branching arithmetic search with backtracking (**Track B: Countdown**) still demands an external verbal scratchpad?
3. **Test-Time Loop Extrapolation:** When trained under token pressure at $L = 3$, does running the model untouched at $L = 5, 7$ improve generalization to out-of-distribution depths ($d = 16$)?
4. **Systems Pareto Frontier:** Do more loops with short compressed CoT beat $L = 1$ with long CoT in real A100 wall-clock latency (ms/problem) and peak VRAM?
5. **Mechanistic Probing *(Stretch)*:** Do linear probes on residual-stream activations after each loop pass $l = 1 \dots L$ show intermediate states $s_1 \dots s_k$ becoming decodable inside hidden loops after budget-squeezed RL?

---

## Method Overview

### Two Contrasting Task Tracks (`src/tasks.py`)
All datasets are procedurally generated on CPU with fixed, non-overlapping split seeds:
- **Track A — Linear State Tracking (`nhop`):** Acyclic directed pointer-chasing graphs across depths $d \in \{2, 4, 6, 8, 10, 12\}$ (plus OOD $d = 16$ in test), with shuffled edges, 6 distractor edges (eliminating sink-node leaks), and logged exact intermediate states $s_0 \dots s_d$.
- **Track B — Branching Search (`countdown`):** `reasoning-gym` Countdown problems (4–5 numbers in train/val, 4–6 in test), verified algorithmically via exact AST rational arithmetic and multiset number checks.

### Anti-Collapse Reward & Progressive Budget Curriculum (`src/rewards.py`)
To prevent length collapse on hard problems, length penalties are strictly gated on correctness:
- Missing `\boxed{}`: `0.0`
- Valid `\boxed{}`, wrong answer: `0.1`
- Correct answer: $1.0 - \min(0.5,\; \lambda \cdot \max(0, \text{tokens} - B)) \in [0.5, 1.0]$

Every correct answer strictly outscores every wrong answer regardless of length. Across 240 GRPO steps, `BudgetCurriculumCallback` tightens the target token budget in three phases:
- **Phase A (steps 0–79):** $B = 180$, $\lambda = 0.002$
- **Phase B (steps 80–159):** $B = 80$, $\lambda = 0.005$
- **Phase C (steps 160–239):** $B = 25$, $\lambda = 0.010$

### Experimental Matrix
| Run ID | Track | Train Loops ($L$) | Reward Regime | Role |
| :--- | :--- | :---: | :--- | :--- |
| `R0_nhop_L3_unconstrained` | Track A | 3 | $\lambda = 0$ | Natural CoT & accuracy ceiling |
| `R1_nhop_L1_squeezed` | Track A | 1 | A → B → C | Verbal-only floor |
| `R2_nhop_L3_squeezed` | Track A | 3 | A → B → C | Primary 3-loop treatment |
| `R3_nhop_L5_squeezed` | Track A | 5 | A → B → C | Deep 5-loop scaling |
| `R4_trackB_L1_squeezed` | Track B | 1 | A → B → C | Branching search verbal floor |
| `R5_trackB_L3_squeezed` | Track B | 3 | A → B → C | Branching search loop test |

---

## Repository Structure

```text
├── PLAN.md                        # Full research plan, compute budget & phase gates
├── AGENTS.md                      # Engineering invariants & data/reward contracts
├── requirements.txt               # CPU-safe core deps + Colab GPU stack notes
├── data/                          # Frozen JSONL splits (generated via src.tasks)
├── src/
│   ├── config.py                  # RunConfig, BudgetStage, EvalConfig dataclasses
│   ├── logging_utils.py           # Atomic JSONL logger, Drive resolver, seeding
│   ├── tasks.py                   # Track A (N-hop) & Track B (Countdown) generator
│   ├── rewards.py                 # Boxed parser, verifiers, anti-collapse GRPO reward
│   ├── model_loader.py            # Unsloth FastModel 4-bit loader + verified loop setter
│   └── eval_runner.py             # Pass@k, exact token stats, latency, VRAM & SFT gate
├── tests/                         # 100% CPU-only pytest suite (zero GPU imports)
└── notebooks/
    ├── 01_envs_and_audit.ipynb    # Free CPU: dataset generation & pytest audit
    ├── 02_verify_loops.ipynb      # A100: loop-count latency/logit verification gate
    └── 02_baseline_eval.ipynb     # A100: zero-shot calibration across L in [1, 3, 5]
```

---

## Quickstart (CPU)

```bash
pip install -r requirements.txt

# Generate all 7 frozen JSONL splits under data/
python -m src.tasks --output_dir data/

# Run the full CPU test suite
pytest -q
```

GPU calibration and training runs are launched through the thin Colab notebooks under `notebooks/`, which mount Google Drive, persist checkpoints and JSONL logs incrementally to `runs/`, and automatically unassign the runtime on completion (`AUTO_SHUTDOWN = True`).

---

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE) for full terms.
