# Gate 11 tests: supervised shape-embedding pre-training

Spec: `.claude/agents/11_AGENT_SHAPE_EMBEDDING.md`. Written from the spec before the code, by the implementing agent
(no separate Test Author).

| File | Criteria |
|---|---|
| `test_g11a_sampler.py`, `test_g11a_targets.py` | C1-C9: sampling, crops, objects after augmentation, anchors, negative map |
| `test_g11b_model.py` | C10-C16: loss weights, DDP gradients, held-out objects, refusals, transfer, `train()`, resume |
| `test_g11g_whitening_upsampling.py` | whitened probe features (reference runs only); `decoder2_upsampling`: legacy default, no checkerboard, transfer |
| `test_g11b_learning.py` (slow, GPU, 3.5 min) | C17: eight shapes, two held out |

C17 measurements (RTX A6000, 600 steps of 8 crops):

| seed | held-out 5-NN before → after | trained 5-NN before → after | SupCon / chance | mean cosine | effective rank |
|---|---|---|---|---|---|
| 0 | 0.18 → 0.997 | 0.51 → 1.000 | 0.733 | 0.08 | 4.6 |
| 1 | 0.28 → 0.998 | 0.43 → 1.000 | 0.734 | 0.12 | 4.5 |

The shapes are easy: C17 shows that the method works and generalises in principle, not how well it does on DS-10490.

One test changed after the first draft and before its first run: `test_G11_C12_held_out_is_not_a_proxy_class` first
asked for a proxy table without held-out rows; it now checks that held-out rows get a zero gradient (the table covers
every particle species, so a checkpoint loads without the held-out JSON).
