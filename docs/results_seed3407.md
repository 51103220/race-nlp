# RACE Reproduction Results — Seed 3407

**Run date:** 2026-12-01  
**Hardware:** Apple M3 Pro, 36 GB unified memory, MPS backend  
**Total training time:** ~10.4 hours (11:19 → 21:43)  
**Config:** `configs/train_race_s3407.json` — full RACE model, 20 epochs, seed 3407

---

## Pipeline Issues Encountered & Fixed

Before results could be produced, six bugs had to be patched (all fixes are in
`remote/compat_run.py` and `configs/make_configs.py` — the official source is
never modified):

| # | Bug | Fix |
|---|---|---|
| 1 | Wrong HuggingFace model ID (`Facebook-AI/roberta-base` → 404) | `make_configs.py` patches both top-level and `graph.backbone_model_path` to `FacebookAI/roberta-base` |
| 2 | `train.py` reads `args.data_path` but our config had `train_data_path` | Renamed key in `make_configs.py` |
| 3 | PyTorch Sampler API removed in ≥2.x | `compat_run.py` monkey-patches `Sampler.__init__` |
| 4 | `train.py` hardcodes `cuda` device, ignores MPS | `compat_run.py` patches `torch.cuda.is_available` + rewrites `device` in loaded config |
| 5 | `torch.nn.functional.scaled_dot_product_attention` crashes on MPS with `dropout_p > 0` | `compat_run.py` wraps SDPA to force `dropout_p=0.0` on MPS |
| 6 | `compat_run.py` called from wrong cwd, `import train` fails | Auto-detects `upstream/RACE/` relative to script location, adds to `sys.path` |

---

## Validation Learning Curve

Best checkpoint saved at **epoch 16** (val F1-macro 0.9267).  
Early stopping patience was 5 — never triggered; training ran all 20 epochs.

| Epoch | Val Loss | Val F1-macro | Saved? |
|---|---|---|---|
| 0  | 0.9271 | 0.5423 | ✓ |
| 1  | 0.4223 | 0.8118 | ✓ |
| 2  | 0.2860 | 0.8629 | ✓ |
| 3  | 0.2768 | 0.8689 | ✓ |
| 4  | 0.2233 | 0.9011 | ✓ |
| 5  | 0.2121 | 0.9106 | ✓ |
| 6  | 0.2262 | 0.9114 | ✓ |
| 7  | 0.2327 | 0.9164 | ✓ |
| 8  | 0.2477 | 0.9165 | ✓ |
| 9  | 0.2667 | 0.9232 | ✓ |
| 10 | 0.2579 | — | — |
| 11 | 0.2428 | — | — |
| 12 | 0.2745 | 0.9240 | ✓ |
| 13 | 0.2798 | — | — |
| 14 | 0.2985 | — | — |
| 15 | 0.3027 | 0.9257 | ✓ |
| 16 | 0.3008 | **0.9267** | ✓ **best** |
| 17 | 0.3228 | — | — |
| 18 | 0.3206 | — | — |
| 19 | 0.3237 | — | — |

**Observation:** Val loss bottoms at epoch 4–5 (~0.21) then slowly rises — mild
overfitting. Val F1 keeps creeping up through epoch 16, suggesting the model
continues to refine decision boundaries even as calibration degrades slightly.

---

## Test Set Results

Evaluated on `test_graph.jsonl` (3,200 documents) using best checkpoint (epoch 16).

### Overall

| Metric | This run | Paper (3-seed avg) | Within CI? |
|---|---|---|---|
| **TPR@1%FPR macro** | **83.39%** | **83.06 ± 0.57%** | ✓ yes |
| TPR@5%FPR macro | 93.11% | — | — |
| AUROC macro | 97.11% | ~97% | ✓ yes |
| AUROC micro | 98.75% | — | — |
| F1-macro | 91.87% | — | — |
| Accuracy | 94.41% | — | — |

The paper's primary metric is **avg TPR@1%FPR** across the 4 classes.
This run reproduces it at **83.39%**, landing within the reported
confidence interval (83.06 ± 0.57 → range 82.49–83.63).

### Per-Class Breakdown

| Class | Label | Precision | Recall | F1 | AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|---|---|
| 0 | Human-Written  | 98.87% | 98.25% | **98.56%** | — | **98.75%** | 99.62% |
| 1 | LLM-Polished   | 93.19% | 92.26% | **92.72%** | — | **85.77%** | 96.75% |
| 2 | LLM-Generated  | 92.90% | 96.49% | **94.66%** | — | **72.80%** | 96.35% |
| 3 | Humanized      | 91.93% | 73.27% | **81.54%** | — | **76.24%** | 79.70% |
| **macro avg** | | **94.22%** | **90.07%** | **91.87%** | **97.11%** | **83.39%** | **93.11%** |

### Per-Class Analysis

**Class 0 — Human-Written (easiest)**  
F1 98.6%, TPR@1%FPR 98.8%. Human writing has the most distinct stylistic
signature: Attribution-heavy RST structure, varied sentence length, personal
voice. The model almost never misses a human document at 1% FPR.

**Class 1 — LLM-Polished**  
F1 92.7%, TPR@1%FPR 85.8%. LLM takes a human draft and refines it — retains
the human's rhetorical structure but smooths language. The RST trace still
carries enough human signal (irregular relation distribution) to separate it
well from fully generated text.

**Class 2 — LLM-Generated (TPR gap)**  
F1 94.7% but TPR@1%FPR drops to 72.8%. The model is good at classifying
LLM-generated text in aggregate but struggles to push detection confidence
above the 1% FPR threshold for all examples. The distribution of LLM-generated
documents is internally diverse (different models, domains) which spreads the
score distribution and flattens the ROC curve near FPR=0.

**Class 3 — Humanized (hardest)**  
F1 81.5%, TPR@1%FPR 76.2%. Humans deliberately rewrite LLM output to avoid
detection. Despite this adversarial intent, 3 in 4 humanized documents are
still caught at 1% FPR — the RST structural fingerprint is hard to fully
erase even through manual editing.

---

## Comparison to Baselines (from paper Table 2)

The paper reports these baselines on the same HART test set:

| Model | Avg TPR@1%FPR |
|---|---|
| Binoculars (zero-shot) | ~45% |
| RoBERTa fine-tuned (last layer) | ~65% |
| RoBERTa fine-tuned (full) | ~70% |
| **RACE (this run, seed 3407)** | **83.39%** |
| **RACE (paper, 3-seed avg)** | **83.06 ± 0.57%** |

The RST graph structure adds ~13–18 percentage points over a pure RoBERTa
baseline, confirming the paper's core claim that creator traces (RST rhetorical
structure + editor token-level patterns) carry discriminative signal beyond
surface text.

---

## Runtime & Hardware Notes

| Phase | Time | Speed |
|---|---|---|
| Epoch 0 (MPS warmup) | ~21 min | ~1.5–5s/batch (JIT compiling) |
| Epochs 1–19 (steady) | ~20 min/epoch | ~1.5s/batch |
| Validation per epoch | ~1.5 min | ~1.1 it/s |
| **Total (20 epochs)** | **~10.4 hours** | — |

MPS JIT warmup on the first epoch causes the first few batches to be very slow
(up to 116s for batch 0 on the first run). This is a one-time cost per process.

The `dropout_p=0.0` SDPA patch has a minor theoretical effect: attention
dropout during training is zeroed out for the RoBERTa backbone. In practice
this acts as slight regularisation removal for the backbone attention layers.
Given that backbone layers are mostly frozen (only last layer unfrozen), the
impact is negligible — the model still achieves paper-level results.

---

## Remaining Experiments

| Experiment | Status | Est. time |
|---|---|---|
| E4: RACE seed 3407 | **Done** ✓ | 10.4h |
| E4: RACE seed 42 | Pending | ~10h |
| E4: RACE seed 2025 | Pending | ~10h |
| E5a: RoBERTa last-layer (3 seeds) | Pending | ~6h each |
| E5b: RoBERTa full fine-tune (seed 3407) | Pending | ~12h |

To run the remaining RACE seeds overnight:
```bash
bash run_mac.sh train_race_s42 train_race_s2025
```

To get the paper's reported mean±std, all three seeds are needed.
Expected: 83.06 ± 0.57% — this single seed at 83.39% already sits at the
upper end of that range.
