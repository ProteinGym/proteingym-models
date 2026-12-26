---
name: amk-esmc
model_class: "proteingym.models.amk_esmc.model:AMKESMC"
tags: ["supervised"]
family: pLM
multi_y: false
hyper_parameters:
    model_dir_path: "/opt/program/data/esmc-600m"
    device: "cpu"
    batch_size: 8
    seed: 42
---

# AMK with a single ESM-C backbone

AMK-ESMC fits a supervised kernel ridge regressor to one labeled assay at a
time. It implements the sequence branch of [CytoLex AMK](https://github.com/CytoLex/AAKG-M)
(the Kseq control in the [data notes](https://github.com/CytoLex/AAKG-M/blob/main/data/README.md)),
with both structural coefficients fixed at zero. Its only pretrained backbone
is [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M).
There is no structure input, second encoder, ensemble, cached prediction table,
or cross-assay training.

## What this comparison measures

The readout combines changes in the frozen representation with evidence from
the reference sequence and the supplied alignment. Separating the two Gaussian
kernels gives a short vector of covariates as much weight as a high-dimensional
embedding. This provides a supervised control for asking how much can be
learned from the sequence branch alone.

For each substitution, the main block concatenates reference, variant and
difference vectors at three resolutions (whole sequence, changed site and a
window of radius eight clipped at the sequence ends). The side block contains
a masked log-likelihood ratio and eight alignment statistics. The latter are
four log frequency ratios with pseudocount masses 1, 4, 16 and 64, the log of
one plus the effective sample size, coverage, gap fraction and entropy. We use
[Henikoff sequence weights](https://pubmed.ncbi.nlm.nih.gov/7966282/) and a
per-column Kish effective sample size. A missing alignment, an ambiguous
reference placement or an uncovered site gives zero alignment covariates.

Each continuous block is standardized on the fitting rows. Constant columns
contribute zero. A block of width d has kernel exp(−||x−y||²/(2d)).
The final kernel averages these two kernels and two identity indicators
for the source and destination residues. The regressor fits residuals
around the training mean and returns predictions on the input target scale.

The historical evaluation covered single substitutions. For compatibility
with fixed-length datasets the wrapper averages site and window summaries
and side features over edited sites, and compares the ordered strings of
source and destination residues. The unedited reference uses global means
for the empty site and window, zero side features and empty strings.
Insertions and deletions are unsupported. Exact kernel fitting uses quadratic
memory and cubic solve time in the number of training examples.

## Training and reproducibility

The shared runner passes one training fold complement to `build`. Missing
labels are dropped. With seed 42 we split these rows into four inner folds,
refit preprocessing for each split, and choose the ridge by pooled out-of-fold
Spearman over 0.0001, 0.001, 0.01, 0.1, 1 and 10. Ties within 1e-6 favor
the larger ridge. Fewer than four labels, a constant target or no defined
correlation gives ridge 0.1. We refit once on all labeled training rows.
The backbone stays frozen. No fitted readout weights are required.

**Historical reference only.** Recomputing Spearman from archived Kseq
(K-feature) predictions on the legacy supervised single-substitution panel
gives 0.635437 using fold-standardized labels and predictions and 0.621857
when pooling raw values.
This recomputation pools held-out rows per assay and split scheme, averages
the three schemes per assay, then assays per UniProt within each functional
category, then proteins within each category and finally the five categories
equally. It covers 217 assays, 186 UniProt IDs and 3,249 outer folds.
The legacy implementation used the remaining official fold IDs for inner
validation and bfloat16 backbone inference. This port receives no such IDs
and uses float32. Scores for the current ProteinGym runner require a fresh
evaluation.
The dummy dataset checks integration only.

Run `uv run pytest` from this folder for small, offline model tests after
installing dependencies. From the model repository root, build with
`docker build -t amk-esmc:latest models/amk-esmc`. With the benchmark's
Dummy dataset available through Git LFS, run from the benchmark root

```sh
mkdir -p output
docker run --rm --network none \
  -v "$PWD/datasets/splits/Dummy_test_P0DX94.splits.pgdata:/data.pgdata:ro" \
  -v "$PWD/output:/opt/program/output" amk-esmc:latest train \
  --dataset-file /data.pgdata --target charge --split random --test-fold 0
```

## Credit and licensing

The wrapper and tests use the repository's MIT license. The method follows
the sequence kernel of CytoLex AMK. The [ESM-C authors](https://biohub.ai/papers/esm_protein.pdf)
provide the frozen backbone and tokenizer. The [model card](https://huggingface.co/biohub/ESMC-600M)
lists MIT and additional terms, including [third-party notices](https://github.com/Biohub/esm/blob/main/THIRD_PARTY_NOTICE.md)
and the [Biohub Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).
Scientific benchmarking is an intended research use subject to those terms.
The image loads the native Transformers implementation with remote code disabled.

## Build-time network access

- GET/HEAD `https://registry-1.docker.io/v2/library/python/*` and
  `https://ghcr.io/v2/astral-sh/uv/*`, including their public token endpoints
  `https://auth.docker.io/token`, `https://ghcr.io/token` and registry blob
  redirects, for the Python base image and uv executable.
- On Linux arm64 only, GET `https://deb.debian.org/debian/*` and
  `https://deb.debian.org/debian-security/*` for the C compiler, headers and
  dependencies required to build biotraj from source.
- GET/HEAD `https://pypi.org/simple/*`, `https://files.pythonhosted.org/*`,
  `https://download.pytorch.org/whl/cpu/*` and
  `https://download-r2.pytorch.org/whl/cpu/*` for the locked environment,
  CPU wheels and build dependencies.
- GET/HEAD `https://huggingface.co/api/models/biohub/ESMC-600M/*` and
  `https://huggingface.co/biohub/ESMC-600M/resolve/45ba85f9664ac065e37fe130fae1ecf43ba92b01/*`,
  including Hugging Face cache and `https://*.xethub.hf.co/*` redirects,
  for the configuration, tokenizer, model card and safetensors at build time.

Training and scoring use the local checkpoint and require no network access.
