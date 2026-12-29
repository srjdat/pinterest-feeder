# Pinterest Feeder

### Training Data

The unified training script reads the repository's `data.json` and `data/` folder. The existing image-loading helpers still support the `FILE_PATH` variable in an `.env` file.

### Running

Create and activate a virtual environment, install the requirements, and run these commands from the repository root:

```bash
python src/train.py
```

Training automatically reuses cached CLIP embeddings, trains three classifiers, assembles the kernel ensemble and saves a new timestamped checkpoint in `models/`. Metrics and intermediate checkpoints are saved under `training/runs/`. Existing checkpoints are preserved.

Score an image with the previously trained ensemble:

```bash
python src/train.py score \
  --checkpoint models/pinterest_feeder3_ensemble.pth \
  --image tests/silver_laferrari_3.JPG \
  --query "sports car with doors raised"
```

Use the new checkpoint path printed after training to score with your latest model. For individual experiments, evaluation and additional options, run `python src/train.py --help`. Run `python src/test.py` to score the test images with the ensemble, or pass `--checkpoint models/pinterest_feeder1.pth` to use the original classifier.

Each test run reports checkpoint loading, CLIP embedding, classifier and total time. To compare all saved checkpoints across three runs each, use:

```bash
python src/benchmark.py
```

Use `--runs 5` for more repetitions, or `--checkpoint models/pinterest_feeder1.pth models/pinterest_feeder3_ensemble.pth` to select specific models.

### Additional Information
I'm still learning more about NNs, ML, and everything else related to this. I will add more training data later and implement a discord bot alongside and link Pinterest directly to pick new images. 
