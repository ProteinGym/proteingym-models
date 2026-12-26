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
---

# AMK v4 with one ESM-C backbone

AMK-ESMC fits a supervised rank regressor to one assay at a time. It adapts
[CytoLex AMK](https://github.com/CytoLex/AAKG-M) to the shared ProteinGym
runner. A frozen [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M) is
the only learned feature extractor. Alignment statistics come from the
dataset. The model uses no structure, external search, cached predictions,
precomputed embeddings or training labels from other assays.

## What this comparison measures

Can a frozen encoder support a supervised ranking when the readout uses
only the ordering of training responses? A linear fit to the masked
log-likelihood ratio (LLR) provides a baseline. Kernel ridge regression
then fits its residuals. Separate kernels let a small set of alignment
covariates contribute alongside a high-dimensional embedding.
The output is a ranking score. Its numerical scale carries no assay units.

For each substitution, the main block concatenates reference, variant and
difference vectors at three resolutions (whole sequence, changed site and a
window of radius eight clipped at the sequence ends). The side block contains
a masked log-likelihood ratio and eight alignment statistics. The latter are
four log frequency ratios with pseudocount masses 1, 4, 16 and 64, the log of
one plus the effective sample size, coverage, gap fraction and entropy. We use
[Henikoff sequence weights](https://pubmed.ncbi.nlm.nih.gov/7966282/) and a
per-column Kish effective sample size. A missing alignment, an ambiguous
reference placement or an uncovered site gives zero alignment covariates.

For multiple substitutions the wrapper averages site summaries, window
summaries and side features over changed positions. The unedited reference
uses the whole-sequence mean in place of site and window summaries and a
zero side vector. The model requires fixed-length sequences.

## Training and reproducibility

Each call to `build` uses the training data supplied by the runner. Rows
without labels are ignored. For n labeled examples, replace the target at
one-based ordinal rank r by the standard normal quantile at (r − 0.5) / n.
The original v4 recipe breaks ties in input order, so reordering tied
observations can change the fit. A constant target gives constant zero
scores. Fit an intercept and slope to the LLR by ordinary least squares
using only these transformed training targets. Use a zero slope when the
LLR is constant.

Standardize every column of each block using the training mean and
population standard deviation. A constant training column contributes
zero even if it varies at test time. A block of width d contributes
G(x, y) = exp(−||x−y||² / (2d)). The readout follows the
[identity ablation](https://github.com/CytoLex/AAKG-M/blob/main/kdd/MEAN_ARMS_AND_INDICATOR_RESULT.md).
It drops both residue identity indicators while keeping the original
divisor, K = (G_embedding + G_side) / 4. Solve (K + 0.1 I) α = residual
using a double-precision Cholesky factorization. Add the test kernel
times α to the fitted linear baseline. The backbone uses float32 inference.
The fit is deterministic for fixed inputs and row order. No pretrained
readout weights or hyperparameter search are needed.

Up to 16,384 training rows the solve is dense and exact. Above that
threshold the wrapper uses a Nyström approximation to bound memory.
Select 4,096 training landmarks uniformly without replacement with NumPy
seed 42. Write C for the train-to-landmark kernel and W for the landmark
kernel. Solve (CᵀC + 0.1 W + 10⁻⁶ I) β = Cᵀ residual in row blocks and
use the kernel against these landmarks at prediction time. Every training
row contributes. This large-data extension is specific to this port.

The supplied image uses the CPU wheel of PyTorch for the benchmark and CI.
For a separate GPU environment, install a CUDA build of the same PyTorch
release, make the same checkpoint available locally, and pass a copy of the
card with `device: "cuda"` and the local `model_dir_path` via
`--model-card-file`. Changing the card alone cannot enable CUDA in the CPU
image.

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

The wrapper and tests use the repository's MIT license. The implementation
adapts the rank-Gaussian readout from CytoLex AMK v4 and the two sequence
blocks from its published ablation. The [ESM-C authors](https://biohub.ai/papers/esm_protein.pdf)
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
