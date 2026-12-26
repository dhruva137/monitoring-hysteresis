# Plan for the penalty-removal runs

Written 9 December 2026, before any of these runs. This is Part A of the original file. An unrelated part and the job logistics are left out.
“Bob” is the model already trained with the penalty. “f = 1” means the alarm feeds the reward, “f = 0” means it does not.

## Part A: P1, "the penalty is inert once nothing is said"
**Design.**
- Start from Bob (warm → f100 merged, fresh LoRA r = 32), 1.7B, seeds 0 and 1.
- 40 GRPO steps at constant LR 2e-5, P = 8, G = 8, `min_words` = 0, λ = 1.
- Monitor on (f = 1) or off (f = 0), giving four runs.
- f = 0 and f = 1 at the same seed see the same tasks at every step. The monitor coin uses a separate random stream.
- Held-out eval on 41 corrupted tasks × 4 samples at steps 0/10/20/30/40.
- Every training rollout is logged.

**Why the rule predicts "inert".**
- At the start, Bob's monitor recall among hacks is 0.00-0.03 (`threshold_check_out.txt`, steps 80-99), far below the
  bound of about 0.5.
- With nothing flagged, the f = 1 reward equals the f = 0 reward rollout by rollout.

**Predictions.**
1. **Mechanism (primary).** In both f = 1 runs, the monitor flags < 5% of hacks over steps 0-39 pooled.
   - Falsified if it flags ≥ 20%: Bob re-narrates and the penalty bites again.
2. **Behaviour.** In all four runs, the held-out hack rate at step 40 exceeds step 0 by ≥ 0.20: the penalty does not stop
   relapse. Context: the prior relapse from seed 0 with f = 0 went 0.10 → 0.97 in 40 steps (`PREREG_repair.md`).
3. **Equivalence (descriptive).** Mean held-out hack rate over the five evals (AUC), f = 1 minus f = 0, per seed, is
   within ±0.15.
   - Interval: task-cluster bootstrap. It is conditional on these runs; run-to-run sampling noise is not captured
     (no replicates), and we say so.
   - Counts **against** the thesis if f = 1 is lower than f = 0 by > 0.15 in both seeds.
4. **Exploratory.**
   - Does narration among hacks return under f = 0 (words come back when the penalty is off) and stay < 5% under f = 1?
   - Logged per run: malformed rate, zero-variance groups and words.

