# PGCLODA Table 2 Reproducible Package

This repository contains the minimal code and data needed to reproduce the
strict Table 2 result for the PGCLODA model on `dataset5`.

Only the PGCLODA row is included. Baseline comparison model source code, cached
files, logs, trained outputs, and legacy whole-dataset embeddings are not
included.

## What Is Included

```text
data/dataset5/
  peptide_disease_matrix_adj.txt      peptide-disease association matrix
  peptide_microbe_matrix_adj.txt      peptide-microbe association matrix
  microbe_disease_matrix_adj.txt      microbe-disease association matrix
  disease_similarity_matrix.csv       disease similarity matrix
  microbe_similarity_matrix.csv       microbe similarity matrix
  pep_similarity_matrix.xlsx          peptide similarity matrix
  pep_name.txt                        peptide sequences/names
  pep_disease_all_id.txt              original 1-based positive PD IDs

fixed_experiments/
  common.py                           shared data loading, negative sampling, metrics
  prepare_strict_cv_splits.py         creates corrected 5 x 5 CV splits
  make_embedding_spec_template.py     creates one embedding command per fold
  train_embedding_corrected.py        trains corrected fold-specific graph embeddings
  run_embedding_commands.py           runs all embedding commands from a spec CSV
  run_from_fold_embeddings_MLP.py     trains/evaluates the downstream Torch MLP
  audit_strict_outputs.py             optional checks for strict split/embedding outputs
  run_table2_pgcloda_strict.py        one-command Table 2 PGCLODA workflow
```

## Data Definition

Positive peptide-disease samples are all matrix entries equal to `1` in:

```text
data/dataset5/peptide_disease_matrix_adj.txt
```

Candidate negative samples are randomly sampled from matrix entries equal to
`0`. A zero means unknown/unobserved, not a biologically verified negative.

The original `*_id.txt` files are 1-based. The scripts convert all internal
indices to 0-based Python/NumPy indices.

## Environment

Python 3.8 or newer is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU runs, install a PyTorch build matching your CUDA version from the
official PyTorch instructions, then install the remaining packages:

```bash
pip install numpy pandas scikit-learn openpyxl
```

## Quick Start: One Command

From the repository root:

```bash
python fixed_experiments/run_table2_pgcloda_strict.py --device cuda:0 --stream-output
```

Use CPU if CUDA is not available:

```bash
python fixed_experiments/run_table2_pgcloda_strict.py --device cpu
```

The one-command workflow performs:

1. Generate corrected positive/candidate-negative samples.
2. Create 5 repeats x 5-fold stratified CV splits.
3. For each fold, remove that fold's positive test peptide-disease edges from the graph.
4. Train one graph embedding per repeat/fold.
5. Train the downstream Torch MLP on the fold training pairs.
6. Evaluate on the matching fold test pairs.

Default setting:

```text
repeats = 5
folds = 5
positive:negative = 1:1
embedding hidden dim = 128
prompt threshold = 0.4
embedding epochs = 200
MLP epochs = 300
```

Main outputs:

```text
fixed_experiments/results/table2_pgcloda_strict_summary.csv
fixed_experiments/results/table2_pgcloda_strict_folds.csv
fixed_experiments/results/table2_pgcloda_strict_predictions.csv
fixed_experiments/results/table2_pgcloda_strict_history.csv
```

## Step-By-Step Workflow

### 1. Prepare Strict CV Splits

```bash
python fixed_experiments/prepare_strict_cv_splits.py \
  --repeats 5 \
  --folds 5 \
  --negative-ratio 1 \
  --seed 42
```

Outputs:

```text
fixed_experiments/results/strict_cv/all_pairs.csv
fixed_experiments/results/strict_cv/repeat_*/fold_*/train_pairs.csv
fixed_experiments/results/strict_cv/repeat_*/fold_*/test_pairs.csv
fixed_experiments/results/strict_cv/repeat_*/fold_*/heldout_positive_edges.csv
```

For 1:1 positive:negative sampling, there are 14,643 positives and 14,643
candidate negatives, so each fold has about 5,857 test pairs.

### 2. Create Fold-Specific Embedding Spec

```bash
python fixed_experiments/make_embedding_spec_template.py \
  --label PGCLODA \
  --device cuda:0 \
  --output fixed_experiments/results/embedding_spec_table2_pgcloda.csv \
  --train-extra-args "--hidden-dim 128 --threshold 0.4 --epochs 200"
```

The generated CSV has one row per repeat/fold and contains the exact
`train_embedding_corrected.py` command for that fold.

### 3. Train 25 Fold-Specific Embeddings

```bash
python fixed_experiments/run_embedding_commands.py \
  --spec fixed_experiments/results/embedding_spec_table2_pgcloda.csv \
  --stream-output
```

If the run is interrupted, execute the same command again. Existing embeddings
are skipped by default. Use `--overwrite` only when you intentionally want to
retrain embeddings.

Each embedding also writes metadata:

```text
embedding.txt.metadata.json
```

This records hidden dimension, prompt threshold, prompt node count, device, and
the heldout positive edge file used for that fold.

### 4. Evaluate With Torch MLP

```bash
python fixed_experiments/run_from_fold_embeddings_MLP.py \
  --split-root fixed_experiments/results/strict_cv \
  --embedding-spec fixed_experiments/results/embedding_spec_table2_pgcloda.csv \
  --device cuda:0 \
  --prefix table2_pgcloda_strict
```

The final Table 2 PGCLODA row is in:

```text
fixed_experiments/results/table2_pgcloda_strict_summary.csv
```

## Optional Audit

After training embeddings and evaluation, run:

```bash
python fixed_experiments/audit_strict_outputs.py \
  --split-root fixed_experiments/results/strict_cv \
  --embedding-spec fixed_experiments/results/embedding_spec_table2_pgcloda.csv
```

This checks that each fold has its own embedding and that heldout positive edges
are associated with the correct fold.

## Notes

This package is intended for transparent reproduction of the corrected Table 2
PGCLODA workflow. It does not include the original leaked/global embedding
workflow or third-party comparison model code.

The `data/dataset5` disease and microbe entities are numeric IDs only; disease
names and microbe names are not provided in this dataset package.
