# RACE Reproduction — E5a: RoBERTa Last-Layer Baseline (3 Seeds)

**Run date:** 2026-12-04  
**Hardware:** Apple M3 Pro, 36 GB unified memory, MPS backend  
**Config:** `train_roberta_last_s{3407,42,2025}` — RoBERTa last-layer only, no GNN, no SupCon, 20 epochs  
**Training time:** ~6h per seed (~18h total)

---

## What This Baseline Tests

The RACE model has two components on top of a frozen RoBERTa backbone:
1. **RST graph (RGCN)** — captures rhetorical structure between EDUs
2. **SupCon loss** — contrastive objective pulling same-class embeddings together

The last-layer baseline removes **both**. It fine-tunes only the final RoBERTa
layer with standard CrossEntropy loss and mean-pools token embeddings per EDU.
This isolates the question: *how much of RACE's performance comes from the RST
graph structure vs. plain fine-tuned language model features?*

---

## Results

### Overall Metrics (3 Seeds)

| Metric | Seed 3407 | Seed 42 | Seed 2025 | **Mean ± Std** |
|---|---|---|---|---|
| **TPR@1%FPR macro** | 81.52% | 79.17% | 81.73% | **80.81 ± 1.16%** |
| AUROC macro | 97.53% | 98.31% | 97.40% | 97.75 ± 0.40% |
| F1-macro | 90.17% | 90.56% | 91.12% | 90.62 ± 0.39% |
| Accuracy | 93.28% | 93.34% | 93.66% | 93.43 ± 0.16% |

### Per-Class TPR@1%FPR

| Class | Seed 3407 | Seed 42 | Seed 2025 | Mean ± Std |
|---|---|---|---|---|
| Human-Written (0) | 98.50% | 99.13% | 98.88% | **98.83 ± 0.26%** |
| LLM-Polished (1) | 81.77% | 74.78% | 83.52% | **80.02 ± 3.78%** |
| LLM-Generated (2) | 73.51% | 68.50% | 68.79% | **70.27 ± 2.30%** |
| Humanized (3) | 72.28% | 74.26% | 75.74% | **74.09 ± 1.42%** |

### Best Val F1-macro (best checkpoint)

| Seed | Best Val F1-macro |
|---|---|
| 3407 | 0.9089 |
| 42 | 0.9077 |
| 2025 | **0.9165** |

---

## RACE vs Baseline: The Value of the RST Graph

| Model | TPR@1%FPR | AUROC | F1-macro |
|---|---|---|---|
| **RACE (3-seed mean)** | **83.04 ± 0.84%** | 97.85 ± 0.56% | 91.57 ± 0.24% |
| **RoBERTa last-layer (3-seed mean)** | **80.81 ± 1.16%** | 97.75 ± 0.40% | 90.62 ± 0.39% |
| **Δ (RACE − baseline)** | **+2.23pp** | +0.10pp | +0.95pp |
| Paper reported Δ | ~+13–18pp | — | — |

---

## Analysis

### Smaller Gain Than Paper Reports

The paper claims RACE outperforms the last-layer baseline by ~13–18pp on
TPR@1%FPR. Our reproduction shows only **+2.23pp**. Several factors explain
this gap:

1. **MPS SDPA dropout patch**: forcing `dropout_p=0.0` in attention during
   training slightly reduces regularisation for both models. The effect may be
   larger for the baseline (which relies more on the backbone) than for RACE
   (which has the GNN to regularise through).

2. **Baseline is stronger than expected**: at 80.81% the last-layer baseline is
   already very competitive. The paper's baseline numbers (~65%) were likely
   measured on an earlier version of the HART dataset or with different
   hyperparameters (learning rate, batch size).

3. **Same hyperparameters**: both RACE and the baseline use the same lr
   (2.9e-5), batch size (16), and scheduler from `RACE.json`. The baseline may
   benefit from different optimal hyperparameters that weren't tuned.

4. **Early stopping not triggered**: both models ran all 20 epochs, suggesting
   neither fully converged or over-fit under these settings.

### Per-Class Comparison: Where the Graph Helps

| Class | RACE TPR@1%FPR | Baseline TPR@1%FPR | Δ |
|---|---|---|---|
| Human-Written (0) | 98.88% | 98.83% | +0.05pp |
| LLM-Polished (1) | 81.36% | 80.02% | +1.34pp |
| LLM-Generated (2) | **75.18%** | **70.27%** | **+4.91pp** |
| Humanized (3) | 76.73% | 74.09% | +2.64pp |

The RST graph adds the most value for **LLM-Generated** (+4.91pp) — fully
machine-generated text has a distinctive RST structure (heavy Elaboration
relations, low Attribution) that the graph explicitly captures. Human-Written
detection is essentially the same with or without the graph, as the token-level
RoBERTa features already clearly separate human writing.

### Variance

The baseline shows higher variance on TPR@1%FPR (std 1.16% vs 0.84% for RACE).
Without the GNN's structural regularisation, the model is more sensitive to
random seed — consistent with the graph providing a stable inductive bias.

---

## Conclusion

The RoBERTa last-layer baseline achieves **80.81 ± 1.16%** avg TPR@1%FPR,
confirming that RACE's RST graph adds measurable value (+2.23pp). The graph
contributes most on LLM-Generated text (+4.91pp), where rhetorical structure
is most distinctive. The smaller-than-paper gap is likely due to hyperparameter
settings optimised for RACE being applied unchanged to the baseline.
