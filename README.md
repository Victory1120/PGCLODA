# PGCLODA

Prompt-Guided Graph Contrastive Learning for Oligopeptide–Infectious Disease Association Prediction

This release contains the main PGCLODA model for three evaluations, the processed numerical inputs, fixed folds, and archived predictions and training histories. The positive labels are inferred from shared microbial species. Other pairs are unlabeled, and a sample of them is treated as negative for benchmarking. Scores do not establish clinical efficacy.

## Recheck the reported results without training

From this directory, with Python and NumPy available, run

```bash
python evaluate.py
python evaluate.py --setting disease --save checked
```

The first command checks all 75 held-out folds against the labels, split indices, full candidate sets and per-fold metrics. It also regenerates the entity partitions and checks out-of-fold coverage. The second writes fold and summary CSV files for one setting. No GPU or network connection is required to check the predictions.

| Setting | AUROC | AUPRC | Macro-AP | F1 |
| --- | ---: | ---: | ---: | ---: |
| Random pairs | 0.9986 | 0.9986 | — | 0.9813 |
| Unseen peptides | 0.9924 | 0.9941 | 0.8668 | 0.9687 |
| Unseen diseases | 0.8783 | 0.8674 | 0.5129 | 0.7027 |

Each entry is the mean of five repetition means. Within a repetition the five test folds have equal weight. The sample SD in `results/summary.csv` is calculated over those five repetition means. AUROC and trapezoidal AUPRC use the sampled pairs. F1, accuracy, recall and precision use a 0.5 cutoff. Macro-AP averages per-query average precision across the full candidate set within each fold, then uses the same fold and repetition aggregation. It is distinct from trapezoidal AUPRC.

## Training

The recorded runs used Python 3.9.19, NumPy 1.24.3, PyTorch 2.1.2+cu118, CUDA 11.8 and NVIDIA GeForce RTX 3090 GPUs. In an existing compatible environment, no package installation is needed. For a fresh environment matching the original GPU stack, use

```bash
python -m pip install numpy==1.24.3
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
```

Run a short pipeline check on CPU or GPU, a single fold, or all 75 tasks sequentially.

```bash
python train.py --setting all --smoke --device cpu
python train.py --setting random --repeat 1 --fold 1 --device cuda:0
python train.py --setting peptide --repeat 1 --fold 1 --device cuda:0
python train.py --setting disease --repeat 1 --fold 1 --device cuda:0
python train.py --setting all --all-folds --device cuda:0
python evaluate.py --root runs/full --save runs/report
```

The smoke check runs one encoder epoch and two classifier epochs. Its output stays in `runs/smoke`. Full training writes to `runs/full`, separately from `results`. A fold with a completed metrics file is skipped. Use a fresh `--output` directory for a new run. To evaluate a single complete setting use `--setting random`, `--setting peptide` or `--setting disease` with `evaluate.py`. GPU kernels and software versions can affect retrained scores.

## Files and methods

- `model.py` implements the linear projection, two-layer GCN, one Transformer encoder layer, concatenation, prompt selection and MLP. The Transformer attends to projected connectivity profiles. The GCN uses the augmented adjacency.
- `random_pair.py` builds the fold graph and trains the random-pair model. The fixed embeddings come from view 1 in the last training iteration, computed before that iteration's optimizer update. In this setting the held-out targets and their reverses are zeroed before normalization and masking.
- `peptide.py` and `disease.py` implement entity holdout, five training-only simulation groups, graph construction and training. `train.py` evaluates frozen cold-start models on CPU after validation replay. Query nodes can attend to training nodes and themselves. They cannot update training nodes or communicate with other queries. Each 512-pair classifier minibatch contributes both ordinary and simulated representations in cold-start training.
- `splits.py` reads the original random outer partitions, recreates stratified validation subsets and regenerates the grouped cold-start assignments. Repeat and fold IDs are 1–5. Training uses seed 42 for the encoder and 42 + 100 * repeat + fold for the classifier.
- `helpers.py` contains scoring and early stopping. The encoder trains for 200 epochs. The classifier trains for up to 300 epochs with patience 25 and minimum validation loss improvement 0.0001.
- `data/benchmark.npz` stores the peptide similarity matrix `ps`, binary peptide–microbe, microbe–disease and peptide–disease matrices `pm`, `md`, `pd`, a 29,286-row `pairs` array and outer random split indices. Rows of `pairs` are zero-based peptide ID, zero-based disease ID and binary benchmark label. Each setting uses the same sampled pool. `pd` equals the indicator of a positive entry in `pm @ md`. GIP kernels are computed from the available microbe–disease matrix. Microbial side information can encode the inference rule even with direct target edges masked.
- `data/holdouts.npz` contains P_group, D_group, P_roles and D_roles. Roles are indexed by repetition, fold and entity with 0 for training, 1 for validation and 2 for test. The connected-component threshold is 0.60 for peptide sequence similarity and disease microbial-profile Jaccard similarity.
- `results/<setting>/rX_fY/` contains model scores, the original MLP train/validation history, and a metadata summary. For random pairs, `predictions.npz` has test pairs, test scores and train/validation/test indices. For cold starts it contains complete ordered candidate rows and scores plus sampled scores and indices. Random folds also contain `trace.csv` for augmentation counts. Cold-start files include no untrusted serialized model objects.
- `results/folds.csv` and `results/summary.csv` are recomputed from archived scores. The main runs were V4 full, P5 and D5. The disease predictions were reshaped from query-major order and only the D5 scores retained. The original archive hashes in metadata identify the source artifacts. For files distributed here use `SHA256SUMS`.
- The source was consolidated from the three training pipelines, removing scheduling, comparison and ablation code. The included results come from the original runs. This release starts with the processed matrices and fixed partitions. Raw database retrieval, sequence clustering, alignment generation, external identifiers, other experimental variants and pretrained models are outside its scope.

Only computationally inferred labels are evaluated. Reuse of source data remains subject to the original providers' terms. Database sources described in the manuscript include DBAASP and Disbiome.
