# Scaffolding Compression, Not Latent Composition (`inkling-latent-rl`)

> **When verifiable RL squeezes the Chain-of-Thought (CoT) budget of a variable-loop transformer, do extra recurrent passes absorb sequential reasoning steps into hidden states, or compress verbal scaffolding?**

This repository contains the complete code, Colab notebooks, and unit tests for a controlled GRPO post-training and mechanistic probing study on Thinking Machines Lab's [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (26.4B MoE, 24 decoder layers, middle 12 layers looped `L = num_passes` times per token), trained with **Unsloth 4-bit QLoRA** (attention-only LoRA `r=16, alpha=32`, 8.75M trainable params = 0.03%) and **TRL `GRPOTrainer`** on a single NVIDIA A100-SXM4-40GB GPU.

---

## Key Empirical Findings

Holding base weights, prompt stream, LoRA architecture, and random seed fixed across all runs on procedurally generated $d$-hop directed pointer chasing ($d \in \{2, 4, 6, 8, 12, 16\}$):

1. **Causal Loop-Enabled Compression (`R2` vs. `R1`):** Under identical progressive token-budget squeezing, `R2` ($L=3$) uses **30% to 37% fewer CoT tokens** than `R1` ($L=1$) across held-out depths ($93.9$ vs. $148.5$ tokens at $d=12$; $129.8$ vs. $185.5$ at unseen OOD $d=16$) while holding **95.8% to 100%** greedy accuracy under a 320-token generation cap where unconstrained `R0` truncates ($12.5\%$ at $d=12$, $0\%$ at $d=16$).
2. **Test-Time Loop Ablation & Extrapolation:** Dropping `R2`'s test-time loop count from $L=3 \to 1$ preserves accuracy ($100\%$ on $d=12$, $95.8\%$ on $d=16$) but immediately triggers a **+63.0% CoT re-expansion** ($93.9 \to 153.1$ tokens on $d=12$, matching `R1`). Extrapolating upward to $L \in \{5, 7\}$ stays stable on $d=12$ ($95.8\%$, $93.0$–$93.5$ tokens) and resolves the single $d=16$ error ($23/24 \to 24/24$, $100\%$).
3. **A100 Wall-Clock Latency Paradox:** Within $L=3$, squeezing gives a **$3.14\times$ wall-clock speedup** on $d=12$ (`R0`: $21.12\,\text{s} \to$ `R2`: $6.73\,\text{s}$). Across loop counts, however, running 3 recurrent passes costs $\sim 2.45\times$ more per token ($71.7$ vs. $29.3\,\text{ms/tok}$), so `R1` ($L=1$) stays fastest in raw wall-clock seconds ($4.35\,\text{s}$ vs. $6.73\,\text{s}$ at $d=12$) while `R2` wins on output tokens and KV-cache footprint.
4. **Mechanistic Proof (Scaffolding Compression, Not Multi-Hop Latent Composition):**
   - **Transcripts:** Even under a 25-token target, `R2` verbalizes every hop ($O(d)$ tokens), stripping $\sim 150$ tokens of preamble and shrinking edge notation (`V1->A7 (2)` $\to$ `2 A7`, $\sim 5$ vs. $\sim 9$ tokens/hop).
   - **Prefill Linear Probes ($N=400$ unseen $d=6$ prompts, Layers 11 & 17):** Squeezing boosts start-node $s_0$ decodability by **+21 pp letter** ($35\% \to 56\%$) and **+16 pp digit** ($24\% \to 40\%$) in Loop 2 vs. `R0`, while all future hops $s_1 \dots s_6$ stay flat at chance ($11.1\%$ digit, $3.8\%$ letter).
   - **Decode-Position Linear Probes ($159$ aligned $d=6$ traces, Layers 11 & 17):** Right before emitting each hop $s_{k+1}$, Loops 1–3 perform a clean **1-hop pointer handoff** (old node $s_k$ drops $82.5\% \to 55.0\%$ while next hop $+1\,s_{k+1}$ climbs $75.0\% \to 93.8\%$ digit at Layer 17 and $3.1\% \to 49.4\%$ letter at Layer 11). Multi-hop $+2$ lookahead ($s_{k+2}$) and final target ($s_6$) remain strictly at chance ($8.8\%$ digit, $5.0\%$ letter). Teacher-forcing untuned `base_L3` on `R2`'s concise prefixes recovers the same 3-loop 1-hop circuit, showing GRPO strips scaffolding to expose a pretrained single-hop lookup circuit.

### Held-Out Evaluation Summary (`n=24`/depth, greedy, batch size 8, 320-token cap)

| Model | $d=6$ Acc / Tok / Lat | $d=12$ Acc / Tok / Lat | $d=16$ (OOD) Acc / Tok / Lat |
| :--- | :---: | :---: | :---: |
| `Base (L=1)` | 100.0% / 235.2 / 7.58s | 29.2% / 313.0 / 8.25s | 0.0% / 320.0 / 8.29s |
| `Base (L=3)` | 95.8% / 255.6 / 18.68s | 37.5% / 318.8 / 19.34s | 0.0% / 320.0 / 19.31s |
| `R0 (L=3, unconst.)` | 95.8% / 202.2 / 18.26s | 12.5% / 319.5 / 21.12s | 0.0% / 320.0 / 21.11s |
| `R1 (L=1, squeezed)` | 100.0% / 97.0 / **3.30s** | 100.0% / 148.5 / **4.35s** | 100.0% / 185.5 / **5.53s** |
| `R2 (L=3, squeezed)` | 95.8% / **66.6** / 4.57s | 95.8% / **93.9** / 6.73s | 95.8% / **129.8** / 13.79s |

---

## Method Overview

### Task Generators (`src/tasks.py`)
All datasets are procedurally generated on CPU with fixed, disjoint split seeds (`seed=42` train, `2000` test, `5000` prefill probes, `6000` decode probes):
- **Track A: Linear State Tracking (`nhop`, primary study):** Acyclic directed pointer-chasing graphs over 2-character node IDs (`A1`–`Z9`) across depths $d \in \{2, 4, 6, 8, 10, 12\}$ plus OOD $d=16$, with shuffled edges, 4–8 distractor edges (eliminating sink-node shortcuts), and logged intermediate states $s_0 \dots s_d$.
- **Track B: Branching Search (`countdown`, extension config):** `reasoning-gym` Countdown problems verified via exact AST rational arithmetic and multiset number checks.

### Anti-Collapse Reward & Progressive Budget Curriculum (`src/rewards.py`)
Length penalties are strictly gated on correctness so the policy never collapses to empty completions:
- Missing `\boxed{}`: `0.0`
- Valid `\boxed{}`, wrong answer: `0.1`
- Correct answer: $1.0 - \min(0.5,\; \lambda_t \cdot \max(0, \text{tokens} - B_t)) \in [0.5, 1.0]$

Across 90 GRPO steps (`lr=4e-5`, `beta=0.01`, `G=4`, temperature `0.8`, attention-only 4-bit QLoRA `r=16, alpha=32`), `BudgetCurriculumCallback` tightens target budget $B_t$, dynamic slope $\lambda_t$, and generation cap $C_t$ in three phases:
- **Phase A (steps 0–24):** $B = 160$, cap $C = 320$, $\lambda = 0.00313$
- **Phase B (steps 25–59):** $B = 80$, cap $C = 288$, $\lambda = 0.005$
- **Phase C (steps 60–89):** $B = 25$, cap $C = 224$, $\lambda = 0.010$

### Experimental Matrix (`src/config.py`)
| Run ID | Track | Train Loops ($L$) | Reward Regime | Status |
| :--- | :--- | :---: | :--- | :--- |
| `R0_nhop_L3_unconstrained` | Track A | 3 | $\lambda = 0$ (30 steps) | Completed (control) |
| `R1_nhop_L1_squeezed` | Track A | 1 | A -> B -> C (90 steps) | Completed (verbal baseline) |
| `R2_nhop_L3_squeezed` | Track A | 3 | A -> B -> C (90 steps) | Completed (3-loop treatment) |
| `R3_nhop_L5_squeezed` | Track A | 5 | A -> B -> C | Optional config |
| `R4_trackB_L1_squeezed` | Track B | 1 | A -> B -> C | Optional config |
| `R5_trackB_L3_squeezed` | Track B | 3 | A -> B -> C | Optional config |

---

## Repository Structure

```text
├── PLAN.md                        # Research plan, compute budget & phase gates
├── AGENTS.md                      # Engineering invariants & data/reward contracts
├── requirements.txt               # CPU-safe core deps + Colab GPU stack notes
├── data/                          # Frozen JSONL splits (generated via src.tasks)
├── src/
│   ├── config.py                  # RunConfig, BudgetStage, EvalConfig dataclasses
│   ├── logging_utils.py           # Atomic JSONL logger, Drive resolver, seeding
│   ├── tasks.py                   # Track A (N-hop) & Track B (Countdown) generator
│   ├── rewards.py                 # Boxed parser, verifiers, anti-collapse GRPO reward
│   ├── model_loader.py            # Unsloth FastModel 4-bit loader + verified loop setter
│   ├── train_grpo.py              # Progressive-curriculum GRPOTrainer runner & callbacks
│   ├── eval_runner.py             # Held-out suite, latency/VRAM, SFT gate & loop sweeps
│   ├── probes.py                  # Prefill & decode-position extraction + SVD Ridge LOOCV
│   └── plotting.py                # 300-DPI Agg figures (fig1..fig6) & transcript exports
├── tests/                         # 75 CPU-only pytest tests (zero GPU imports)
└── notebooks/
    ├── 01_envs_and_audit.ipynb    # Free CPU: dataset generation & pytest audit
    ├── 02_verify_loops.ipynb      # A100: loop-count latency/logit verification gate
    ├── 02_baseline_eval.ipynb     # A100: zero-shot calibration across L in [1, 3, 5]
    ├── 03_train_grpo.ipynb        # A100: parameterized GRPO launcher (R0, R1, R2, ...)
    ├── 04_eval_and_probes.ipynb   # A100: held-out eval, extrapolation & prefill probes
    ├── 05_plots_and_analysis.ipynb# Free CPU: Ridge probe fitting & 300-DPI figures
    └── 06_decode_probes.ipynb     # A100: decode-position loop probes (1-hop vs 2-hop)
```

---

## Quickstart & Reproducing Experiments

### 1. Local CPU Verification
```bash
pip install -r requirements.txt

# Generate all frozen JSONL splits under data/
python -m src.tasks --output_dir data/

# Run the full 75-test CPU verification suite
pytest -q
```

### 2. GPU Training, Evaluation & Probing (Google Colab A100)
Run the notebooks in order on Colab (all persist adapters, metrics, and probe activations incrementally to Google Drive under `runs/` and call `runtime.unassign()` when `AUTO_SHUTDOWN = True`):
1. `notebooks/02_verify_loops.ipynb` (verifies `num_passes` hook call counts, logit shifts, and latency scaling)
2. `notebooks/03_train_grpo.ipynb` (train `R0`, `R1`, `R2`)
3. `notebooks/04_eval_and_probes.ipynb` (held-out test suite, `L in {1,3,5,7}` sweep, prefill residual extraction)
4. `notebooks/06_decode_probes.ipynb` (decode-position residual extraction for `base_L3`, `R0`, `R2`)
5. `notebooks/05_plots_and_analysis.ipynb` (Free CPU: closed-form thin-SVD `RidgeClassifierCV` LOOCV probe fitting + all 6 figures)

---

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE) for full terms.
