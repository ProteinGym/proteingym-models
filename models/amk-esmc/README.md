---
name: varcadence
model_class: "proteingym.models.amk_esmc.model:AMKESMC"
tags: ["supervised"]
family: pLM
multi_y: false
hyper_parameters:
    model_dir_path: "/opt/program/data/esmc-600m"
    device: "cpu"
    batch_size: 8
---

# VarCadence

VarCadence is a single-backbone model for ranking fixed-length protein
variants within an assay. It adapts the rank-Gaussian readout of
[CytoLex AMK](https://github.com/CytoLex/AAKG-M) to the shared ProteinGym
runner. One frozen [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M)
encoder supplies both embeddings and masked log-likelihood ratios (LLRs).
The model reads only the reference, each individual sequence and the
training labels. It does not request or use alignments, structures,
external searches, precomputed embeddings or labels from other assays.

## What VarCadence tests

Two variants can have similar masked log-likelihood ratios (LLRs) and
different measured ranks. Can a single frozen encoder help distinguish
them? VarCadence fits a linear trend in transformed training ranks against
the LLR, then uses kernel ridge regression on the residuals. Both the
embeddings and the LLR come from the same encoder.

[HuggingFace Regressor](https://github.com/ProteinGym/proteingym-models/tree/main/models/huggingface-regressor)
fits ridge regression to pooled embeddings.
[Kermut](https://github.com/ProteinGym/proteingym-models/tree/main/models/kermut)
already uses a linear mean for zero-shot scores and combines sequence and
structure kernels. VarCadence adapts AMK v4 to compare ranks using only
sequence inputs. Its residual model retains site and neighborhood
information alongside a whole-sequence summary, with no structural input
or alignment. The trend and residual together yield one score per variant.

The cached and end-to-end comparison in the pull request checks agreement
between implementations. It cannot isolate individual feature effects or
establish a leaderboard rank.

The embedding block concatenates reference, variant and difference vectors
at three resolutions (whole sequence, changed site and a window of radius
eight clipped at the sequence ends). The other block is a single LLR from
the same frozen encoder. For multiple substitutions, the model averages
site summaries, window summaries and LLRs over changed positions. The
unedited reference uses the whole-sequence mean for the site and window
summaries and has LLR zero.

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
zero even if it varies at test time. For standardized embedding vectors
x and y of width d and standardized scalar LLRs u and v, use

    G_embedding = exp(−||x − y||² / (2d))
    G_llr       = exp(−(u − v)² / 18)
    K           = (G_embedding + G_llr) / 4

The fixed divisor 9 in the LLR distance preserves the bandwidth of the
original nine-coordinate block with its other eight coordinates held at
zero. The implementation stores only the scalar. We retained the factor
1/4 to match the kernel scale of the cached single-sequence reference.
The [earlier ablation](https://github.com/CytoLex/AAKG-M/blob/main/kdd/MEAN_ARMS_AND_INDICATOR_RESULT.md)
studied the effect of removing identity indicators. VarCadence omits
those indicators.

Solve (K + 0.1 I) α = residual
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

The wrapper and tests follow the [ProteinGym MIT license](LICENSE).
The readout adapts [CytoLex AMK v4](https://github.com/CytoLex/AAKG-M)
([Apache 2.0](APACHE_LICENSE)). No CytoLex prediction tables, feature
archives or trained weights are distributed with this model.

The frozen encoder and tokenizer come from [Biohub ESM-C](https://biohub.ai/papers/esm_protein.pdf).
The [checkpoint card](https://huggingface.co/biohub/ESMC-600M) lists MIT
and additional terms. See the [ESM-C license](ESMC_LICENSE),
[third-party notices](THIRD_PARTY_NOTICE.md) and
[Biohub Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).
Research benchmarking is subject to these terms. The native Transformers
loader uses local files with remote code disabled.

The Docker image ships `LICENSE`, `ESMC_LICENSE`, `APACHE_LICENSE` and
`THIRD_PARTY_NOTICE.md` in `/opt/program/`. It also includes the upstream
checkpoint card at `/opt/program/data/esmc-600m/README.md`.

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
