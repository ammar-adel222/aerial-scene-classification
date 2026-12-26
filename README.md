# Aerial scene classification with DINOv2 and image retrieval

**99.37% grouped cross-validation accuracy** across 11,476 labeled aerial images and 11 scene classes. Adding a vote from five similar scenes reduced errors from 93 to 72, a **22.6% relative reduction** over the neural ensemble.

Built for the [FCIS 2026 Top View Scene Classification challenge](https://www.kaggle.com/competitions/fcis-2026-nn-top-view-scene-classification). This repository documents the selected hybrid experiment, Exp24. All metrics below are local validation results. The competition specifies neural networks only for final submissions. Use the neural-only mode to exclude the classical k-NN classifier.

## Explore the notebooks

**[Start with the final Exp24 notebook](notebooks/Exp24.ipynb)** for the complete pipeline. To follow the experiments in order, read down the table.

| Notebook | Question | What to look for |
|---|---|---|
| [Exp10 · Neural baseline](notebooks/exp10_grouped_oof.ipynb) | Does learning residential density help? | Grouped folds, the optional ordinal loss and the three-model baseline |
| [Exp21n · Image retrieval](notebooks/exp21n.ipynb) | Which labeled images look most like this tile? | Cosine search, five versus twenty neighbors and visual examples |
| [Exp22 · First hybrid](notebooks/Exp22.ipynb) | Can retrieval correct neural errors? | PCA whitening with 256 components and probability blending |
| [Exp24 · Selected solution](notebooks/Exp24.ipynb) | How much detail should PCA retain? | The dimension sweep and final 768-component model |

Exp10 and Exp21n are public copies of the original experiment notebooks. They use the official Kaggle input in place of the private download link. For Exp21n's comparison cells, attach the extracted Exp10 outputs containing **oof.npz** and **test.npz**. This replaces the embedded prediction array.

Exp22 and Exp24 package training and replay in standalone notebooks. Import either into Kaggle, attach the extracted competition data, enable GPU and internet, and choose **train** in the first code cell. You can skip the earlier notebooks. Replay mode requires the corresponding private cache. For a reusable offline model bundle, follow the script instructions below.

## Why look up similar images?

A neighborhood can sit near the boundary between sparse and medium residential. A classifier learns a general rule for that boundary. Retrieval adds a second piece of evidence by looking at how visually similar neighborhoods were labeled.

In one held-out example, the neural ensemble gave sparse residential 57.77% and medium residential 35.31%. All five nearest neighbors were medium residential. After blending, medium won with 54.72% against 40.44% for sparse. That matched the label.

```mermaid
flowchart LR
    A[RGB tile] --> B[Four rotations]
    B --> C[ConvNeXt and EfficientNetV2]
    B --> D[Frozen DINOv2]
    D --> E[MLP]
    C --> F[Neural ensemble]
    E --> F
    D --> G[PCA and whitening]
    G --> H[Five nearest neighbors]
    F -->|70%| I[Class scores]
    H -->|30%| I
    I --> J[Highest scoring class]
```

## How it works

1. **Keep related scenes together.** [Training and splitting](train.py) uses 23 predefined image pairs to group similar tiles before balancing classes across five folds. Each labeled image receives a prediction from models trained on the other four folds. The split code consumes the pair list directly.
2. **Learn scene classes.** Scale RGB pixels to 0–1 and normalize for each backbone. Fine-tune ConvNeXt-Tiny and EfficientNetV2-S for 12 epochs each. Freeze DINOv2 ViT-B/14 and train a small classifier on its features for 24 epochs. The three classifiers use multiclass cross-entropy with 0.05 label smoothing. Binary cross-entropy belongs to an optional density experiment disabled in Exp24.
3. **Use DINOv2 twice.** Each 252 × 252 input gives a global token and 324 patch tokens. Concatenate the normalized global token with the normalized average of the patches to get 1,536 numbers. One branch feeds a 1,024-unit hidden layer with GELU and dropout. The other builds the search index.
4. **Combine orientations.** [Prediction](predict.py) averages class probabilities over four quarter-turn orientations and five fold models per family. The neural mix is 45% ConvNeXt, 45% EfficientNetV2 and 10% DINOv2 classifier. For retrieval, normalize each orientation's embedding to unit length, average them and normalize again.
5. **Make distances useful.** [Retrieval](reproduce.py) learns PCA from the training portion of each fold. PCA centers the embeddings and keeps the 768 directions with the most variation. Whitening divides each retained coordinate by its training standard deviation. A direction with ten times the spread now needs ten times the raw difference to count equally. This can also amplify noise, so the number of retained dimensions matters.
6. **Vote and blend.** Normalize the transformed vectors to unit length. Their dot product is now cosine similarity. Keep the five highest similarities and apply softmax with temperature 0.07. A closer match gets a larger vote. Sum votes by class, mix 30% of that distribution with 70% of the neural probabilities and take the highest score. For test images, fit PCA and build the gallery using all labeled images.

## What changed the result?

| Method | Errors / 11,476 | Accuracy |
|---|---:|---:|
| Neural ensemble (Exp10) | 93 | 99.19% |
| Retrieval alone, 768 dimensions | 218 | 98.10% |
| Hybrid, 256 dimensions (Exp22) | 79 | 99.31% |
| **Hybrid, 768 dimensions (Exp24)** | **72** | **99.37%** |

Retrieval alone made more errors, yet its mistakes differed from the ensemble's. The final blend corrected 30 neural errors and introduced nine. Increasing PCA from 256 to 768 dimensions fixed ten cases and lost three. The same folds informed model selection, so these estimates may be optimistic on new locations.

## Run the project

The repository includes source code and synthetic tests. Obtain the original dataset separately from Kaggle. Weights, training embeddings, competition images and prediction files are excluded.

### Check the voting logic on CPU

```bash
python -m pip install numpy
python -m unittest -v test_retrieval
```

### Train and export

Use Linux with an NVIDIA GPU, a CUDA-enabled PyTorch installation and internet access for the pretrained backbones. Place the extracted release under `input/Data/` with `labels.csv`, `test.csv`, `sample_submission.csv`, `data/` and `test/` together. The script verifies the original CSV hashes.

```bash
python -m pip install -r requirements.txt
python train.py
```

On Kaggle, attach the extracted data and put `reproduce.py` beside `train.py`. The scripts detect `/kaggle/input` and write to `/kaggle/working`. The default time guard stops between jobs after 9.5 hours. Resume with the same output directory or set `BUDGET_HOURS = None` for an uninterrupted local run.

A complete run produces `training_output/live_weights.zip` locally. Keep the entire bundle together. It contains 15 trained checkpoints, the frozen encoder and the labeled feature gallery needed for retrieval.

### Predict on new tiles

Use the training output directory or the extracted bundle root. Supply a folder of 256 × 256 images with unique filename stems. Inference supports CPU and CUDA.

```bash
python predict.py training_output path/to/images --output predictions.csv
python predict.py training_output path/to/images --neural-only --output neural.csv
```

### Recompute validation without retraining

```bash
python reproduce.py --cache training_output/exp24_inputs.npz --output replay --fresh
```

Inspect `replay/metrics.json`, `changes_vs_exp22.csv` and `submission.csv`. Omit `--fresh` to require the archived run's error counts and SHA-256 digest. Replaying the original private cache reproduced the 1,100-row submission byte for byte. This checks reproducibility, not test accuracy. Fresh GPU training can yield different predictions.
