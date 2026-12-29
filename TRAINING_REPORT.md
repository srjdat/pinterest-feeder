# Pinterest Feeder training results

## Result

Both requested thresholds were achieved by the same checkpoint, then verified by loading the exported model and recomputing unweighted binary cross-entropy (BCE) over the complete fixed splits.

| Metric | Existing checkpoint | Selected model | Target |
|---|---:|---:|---:|
| Training BCE | 0.221035 | **0.104332** | < 0.18 |
| Validation BCE | 0.398801 | **0.297996** | < 0.30 |
| Training accuracy | 92.51% | 98.28% | |
| Validation accuracy | 81.07% | 88.33% | |
| Historical validation BCE | 0.207579 | 0.215621 | |

The existing checkpoint's historical validation result is affected by potential exposure to 49 of the original 62 validation images during the 600-image training run. The new models reserve all 62 images.

The reported training BCE is measured in evaluation mode on the entire training set after fitting. It is distinct from the average per-update training loss printed by the original script. The selected model combines neural BCE-trained classifiers and a regularized kernel ridge classifier, so the combined checkpoint is evaluated with BCE after assembly.

## Model and artifacts

- Winning checkpoint: `models/pinterest_feeder3_ensemble.pth`
- SHA-256: `682378a3d658b22e3d40f1e0c1055713ac635c20119c3b478d3ae90cc40c1a88`
- Winner's experiment: `training/runs/ensemble_seed43/`
- Exported checkpoint verification: `training/runs/export_verification/`
- Experiment entry point: `src/train.py`
- Baseline backup: `backups/training_baseline_20261229_021718/`

The exported checkpoint includes all learned ensemble parameters and required support vectors. It uses the existing frozen OpenAI CLIP ViT-B/32 image and text projections, with three neural interaction classifiers and a kernel ridge component. The old model class remains compatible with both original checkpoints. Use the experiment entry point to load the new checkpoint.

## Dataset and evaluation

All 600 original images, queries and labels remain intact: 200 car, 200 fashion and 200 anime images, with 4,200 labeled pairs. No dataset expansion was needed to reach the targets or improve the independent retrieval evaluation. Pinterest usage rights remain unverified.

The fixed split retains the original 120 validation images from the 600-image split and excludes all 62 historical validation images from model fitting. Thirteen images belong to both evaluation sets.

| Split | Images | Labeled pairs |
|---|---:|---:|
| Training | 431 | 3,017 |
| Primary validation | 120 | 840 |
| Historical validation | 62 | 434 |
| Original held-out tests | 18 | 306 (17 queries across all images) |

The fixed image lists are in `training/runs/fixed_split.json`. The baseline dataset hash is `50be29a03066528bb660543084b5711a469f5b316be1ca59efbdea4ca3f5f9b0`. Every file in the 635-file backup manifest matched its original hash after the experiments. Feature extraction verified image loader ordering, query and label alignment, unique filenames and exact image hashes. All images decoded.

### Validation by category

| Category | Existing BCE | Selected BCE |
|---|---:|---:|
| Anime | 0.4466 | 0.3043 |
| Car | 0.3940 | 0.2993 |
| Fashion | 0.3430 | 0.2872 |

Anime remains the weakest individual category. The overall validation BCE is below the requested threshold.

### Independent retrieval evaluation

The 18 existing test images were visually reviewed and labeled against a fixed pool of 17 generic and fine-grained queries. All 306 query-image combinations were scored. The query judgments are recorded in `training/runs/heldout_queries.json`; the detailed model comparison is in `training/runs/final_heldout/metrics.json`. This small test set was reserved until the candidate had been selected by validation BCE.

| Metric | Existing checkpoint | Selected model |
|---|---:|---:|
| BCE | 0.331018 | **0.203592** |
| Accuracy | 85.95% | **91.83%** |
| Precision | 48.15% | **62.71%** |
| Recall | **97.50%** | 92.50% |
| Mean average precision | 60.58% | **88.75%** |
| Recall@3 | 61.72% | **84.26%** |
| Recall@5 | 94.85% | 94.85% |
| Mean reciprocal rank | 0.6294 | **0.9020** |

The selected model produced 22 false positives and 3 false negatives on the held-out matrix. The original model produced 42 false positives and 1 false negative. Retrieval improved substantially, with a modest reduction in threshold-classification recall. The test set is small and covers a narrower visual distribution than the full dataset.

## Experiment summary

Cached 600 image embeddings and 2,572 unique text embeddings, yielding 4,200 concatenated 1,024-dimensional vectors. The cache key includes model revision, preprocessing configuration and software versions, and uses image content hashes and exact query strings. Batched and individual extraction outputs agreed within float32 tolerances. Training ran on CPU because MPS was unavailable in the command execution environment.

| Experiment | Training BCE | Validation BCE |
|---|---:|---:|
| Original architecture, fresh online training | 0.327570 | 0.425847 |
| Calibrated cosine baseline | 0.645140 | 0.602740 |
| Initial neural interaction model | 0.250671 | 0.343124 |
| Best neural interaction-only sweep | 0.233040 | 0.336641 |
| Ensemble, seed 42 | 0.110781 | 0.298478 |
| **Ensemble, seed 43** | **0.104332** | **0.297996** |
| Ensemble, seed 44 | 0.104002 | 0.299724 |
| Nine-member multiseed ensemble | 0.105931 | 0.298298 |

Neural interaction models improved over the original concatenation-only head. A kernel ridge component uses similarities between normalized image and text embeddings and their elementwise products, with support vectors drawn exclusively from the training split. Combining its logit with the mean neural logit enabled both thresholds to be met. Three separate neural seed groups using the same ensemble configuration met both targets.

The kernel sweep explored image and text similarity bandwidths, product-feature weights, ridge regularization, logit scales and blend weights. The selected configuration uses image gamma 0.5, text gamma 1.0, product weight 0.4, ridge 0.05, kernel logit scale 4.0 and a 50% neural blend. This configuration was fixed for the seed replication runs. Repeated tuning against primary validation can make the resulting validation score optimistic; the independent test comparison provides an additional generalization check.

All neural run configurations, learning curves, saved checkpoints, per-category metrics and image-query predictions are retained under `training/runs/`.

## Run the winning model

From the repository root, with the virtual environment installed:

```bash
venv/bin/python src/train.py score \
  --checkpoint models/pinterest_feeder3_ensemble.pth \
  --image tests/silver_laferrari_3.JPG \
  --query "sports car with doors raised" \
  --query "anime illustration"
```

The command prints sigmoid relevance scores between zero and one. Multiple queries can be scored against the same image. Run `python src/test.py` for the existing batch of test images and queries using the ensemble. Pass `--checkpoint models/pinterest_feeder1.pth` to compare with the original classifier.

## Reproduce the experiment

Use the original 600-image dataset snapshot and the frozen evaluation lists. The unified entry point now reproduces the winning seed-43 ensemble automatically:

```bash
venv/bin/python src/train.py
```

For manual control of each step, first extract features and then train the individual members:

```bash
venv/bin/python src/train.py --threads 8 extract

venv/bin/python src/train.py train \
  --output training/runs/reproduce_seed43_0 \
  --architecture interaction --hidden 256 --dropout 0.3 \
  --lr 0.001 --batch-size 64 --patience 20 --seed 43

venv/bin/python src/train.py train \
  --output training/runs/reproduce_seed43_1 \
  --architecture interaction --hidden 128 --dropout 0.2 \
  --lr 0.0003 --batch-size 64 --patience 15 --seed 43

venv/bin/python src/train.py train \
  --output training/runs/reproduce_seed43_2 \
  --architecture interaction --hidden 128 --dropout 0.5 \
  --lr 0.001 --batch-size 64 --patience 20 --seed 43

venv/bin/python src/train.py assemble \
  --output training/runs/reproduce_ensemble43 \
  --members training/runs/reproduce_seed43_0/best.pth \
            training/runs/reproduce_seed43_1/best.pth \
            training/runs/reproduce_seed43_2/best.pth
```

The outputs must use fresh directory names for subsequent runs. The original seed-43 experiments used two CPU threads for each neural fit. Very small numerical differences across thread counts or hardware are possible. Re-run the full evaluation with a new output folder to verify metrics from the exported checkpoint:

```bash
venv/bin/python src/train.py evaluate \
  --checkpoint models/pinterest_feeder3_ensemble.pth \
  --output training/runs/recheck_export
```

Existing training code, images, source manifests and previous model checkpoints were preserved.
