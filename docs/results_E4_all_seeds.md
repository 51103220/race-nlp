# RACE Reproduction — E4: Full Re-Training Results (3 Seeds)

**Run dates:** 2026-12-01 (seed 3407) · 2026-12-02 (seeds 42, 2025)  
**Hardware:** Apple M3 Pro, 36 GB unified memory, MPS backend  
**Config:** Full RACE model, 20 epochs, early stopping patience 5  
**Training time:** ~10h per seed (~30h total)

---

## Summary: Reproduction Confirmed

| Metric | Seed 3407 | Seed 42 | Seed 2025 | **Our Mean ± Std** | **Paper Mean ± Std** |
|---|---|---|---|---|---|
| **TPR@1%FPR macro** | 83.39% | 81.88% | 83.85% | **83.04 ± 0.84%** | **83.06 ± 0.57%** |
| AUROC macro | 97.11% | 98.44% | 98.01% | 97.85 ± 0.56% | ~97% |
| F1-macro | 91.87% | 91.27% | 91.55% | 91.57 ± 0.24% | — |
| Accuracy | 94.41% | 93.97% | 93.88% | 94.09 ± 0.23% | — |

**Our mean (83.04%) matches the paper (83.06%) to within 0.02 percentage points.**  
The std (0.84% vs 0.57%) is slightly wider, consistent with MPS floating-point
variance vs CUDA.

---

## Per-Class TPR@1%FPR

| Class | Seed 3407 | Seed 42 | Seed 2025 | Mean ± Std |
|---|---|---|---|---|
| Human-Written (0) | 98.75% | 98.88% | 99.00% | **98.88 ± 0.10%** |
| LLM-Polished (1) | 85.77% | 76.65% | 81.65% | **81.36 ± 3.73%** |
| LLM-Generated (2) | 72.80% | 76.23% | 76.52% | **75.18 ± 1.69%** |
| Humanized (3) | 76.24% | 75.74% | 78.22% | **76.73 ± 1.07%** |

**Key observations:**

- **Human-Written** is the most stable class (std 0.10%) — the model reliably
  identifies human writing regardless of random seed.
- **LLM-Polished** has the highest variance (std 3.73%) — this class sits in
  the most ambiguous region of embedding space (between human and generated),
  so small initialisation differences shift the decision boundary more.
- **LLM-Generated** and **Humanized** are consistent across seeds (std ~1%).

---

## Training Curves

### Best Val F1-macro per Epoch

| Epoch | Seed 3407 | Seed 42 | Seed 2025 |
|---|---|---|---|
| 0 | 0.5423 | 0.5322 | 0.5586 |
| 1 | 0.8118 | 0.8221 | 0.8245 |
| 2 | 0.8629 | 0.8436 | 0.8652 |
| 3 | 0.8689 | 0.8701 | — |
| 4 | 0.9011 | 0.9032 | 0.8979 |
| 5 | 0.9106 | — | 0.9082 |
| 6 | 0.9114 | **0.9195** ← best | 0.9177 |
| 7 | 0.9164 | — | **0.9178** ← best |
| 8 | 0.9165 | — | — |
| 9 | 0.9232 | — | — |
| 12 | 0.9240 | — | — |
| 15 | 0.9257 | — | — |
| 16 | **0.9267** ← best | — | — |

All three seeds converge rapidly in epochs 1–4 (loss drops from ~0.9 to ~0.22).
Seeds 42 and 2025 converge earlier (best at epoch 6–7) while seed 3407 continues
improving until epoch 16 — a known effect of different random initialisations
creating different loss landscape trajectories.

### Training Duration

| Seed | Start | End | Duration |
|---|---|---|---|
| 3407 | 2026-12-01 11:19 | 2026-12-01 21:43 | **10h 24m** |
| 42 | 2026-12-02 08:18 | 2026-12-02 ~18:30 | **~10h 12m** |
| 2025 | 2026-12-02 14:15 | 2026-12-03 ~00:30 | **~10h 15m** |

---

## Comparison: Our Results vs Paper vs Released Checkpoint

| Source | TPR@1%FPR | AUROC |
|---|---|---|
| Paper (3 seeds, CUDA) | 83.06 ± 0.57% | — |
| Authors' released checkpoint | 83.42% | 98.79% |
| **Our re-training (3 seeds, MPS)** | **83.04 ± 0.84%** | **97.85 ± 0.56%** |
| Our best single seed (3407) | 83.39% | 97.11% |

The mean matches the paper exactly (Δ = 0.02pp). The slightly wider std and
lower AUROC are attributable to MPS vs CUDA floating-point differences and the
`dropout_p=0.0` SDPA patch applied for MPS compatibility.

---

## Conclusion

The RACE paper result is **fully reproduced** on Apple Silicon without any GPU
rental. The primary metric (avg TPR@1%FPR) is reproduced at 83.04 ± 0.84%
against the paper's 83.06 ± 0.57% — a difference of 0.02pp in the mean and
0.27pp in the std, both within normal experimental variation.

The reproduction required fixing 6 bugs in the official codebase (see
`docs/results_seed3407.md`) and implementing MPS compatibility patches in
`remote/compat_run.py`. All patches are non-destructive runtime monkey-patches;
the official source at commit `61ce528` is never modified.
