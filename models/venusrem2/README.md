---
name: venusrem2
model_class: "proteingym.models.venusrem2.model:VenusREM2"
tags: ["zero-shot"]
family: Sequence-structure
multi_y: false
hyper_parameters:
  device: "cpu"
---

# VenusREM2

VenusREM2 is a single zero-shot entry for the ProteinGym substitution
benchmark. This package adapts [the original submission](https://github.com/OATML-Markslab/ProteinGym/pull/121)
to the shared evedesign runner. It uses the scoring code at
[tyang816/ProteinGym@bce58e4](https://github.com/tyang816/ProteinGym/tree/bce58e4cc8806a8ed160ab9bb754a4d61260d2ac/proteingym/baselines/venusrem2)
without modifying it.

## Method and scope

The contribution is a training-free inference method for pretrained models.
VenusREM-Harness adjusts how much weight to give a family alignment for each
protein and model, corrects amino acid preferences shared across sites, and
accounts for solvent exposure and confidence in the input structure.
VenusREM2 applies these steps to six public ProSST checkpoints. ProSST is a
sequence–structure Transformer pretrained by masked amino acid prediction
using discretized structural context. The checkpoints differ in the size of
the structure vocabulary (20, 128, 512, 1024, 2048 and 4096). No additional
parameters were fitted for the harness. See the papers below for pretraining
data, methods and evaluation splits.

The model uses one reference sequence, its aligned sequences and a single
chain structure from the benchmark. It accepts substitutions only. The adapter
passes no experimental measurements to the scorer. It returns the single
`VenusREM2` column in input order and checks the row identities. Higher scores
indicate higher predicted fitness.

**Batch dependence.** The original submission standardizes each checkpoint's
scores over the variants in the input set before averaging. For this reason
the adapter passes the entire test set to the original program in one call.
Splitting the same set across several calls can change the resulting scores.
The published score concerns the earlier benchmark. No results for the new
pipeline are claimed here.

## Build and runtime

The model card selects CPU execution. The Dockerfile installs the locked
dependencies, downloads the upstream files and weights, and uses the shared
`evedesign-proteingym` entrypoint. The adapter uses local paths only.
Each invocation writes inputs and outputs in a fresh temporary directory.
The harness has no weights of its own and needs no training step.

Build-time network access:

| Method | Destination | Purpose |
| --- | --- | --- |
| GET/HEAD | `auth.docker.io`, `registry-1.docker.io/library/python`, `ghcr.io/astral-sh/uv` and their registry redirects | Python and uv container layers |
| GET | `deb.debian.org/debian`, `deb.debian.org/debian-security` | CA certificates and OpenMP runtime |
| GET/HEAD | `https://pypi.org/simple/`, `https://files.pythonhosted.org/`, `https://download.pytorch.org/whl/cpu/` and wheel redirects | Locked packages and build dependencies |
| GET | `https://raw.githubusercontent.com/tyang816/ProteinGym/bce58e4cc8806a8ed160ab9bb754a4d61260d2ac/proteingym/baselines/` + each path in [upstream.json](upstream.json) | Fetch the original scorer, structure code and static files. File sizes and Git blob IDs are checked. |
| GET/HEAD | `https://huggingface.co/api/models/AI4Protein/ProSST-{K}/revision/{revision}`, `https://huggingface.co/AI4Protein/ProSST-{K}/resolve/{revision}/*`, and Hugging Face CDN/Xet redirects | Checkpoints, custom model code and tokenizer files. [fetch_assets.py](fetch_assets.py) pins all six revisions. |

## Credit and licensing

- Yang Tan et al., [A General Harness for Protein Foundation Model Fitness Prediction](https://arxiv.org/abs/2609.34654).
  [VenusREM-Harness](https://github.com/ai4protein/VenusREM-Harness) is
  covered by the [VenusREM2 / vrh Academic License](VENUSREM2_LICENSE).
  Its non-commercial research restrictions apply. Commercial use requires
  a separate agreement. The upstream scorer is fetched during the build.
- Mingchen Li et al., [ProSST: Protein Language Modeling with Quantized Structure and Disentangled Attention](https://github.com/ai4protein/ProSST),
  NeurIPS 2024. The original [VenusREM](https://github.com/tyang816/ProteinGym/tree/bce58e4cc8806a8ed160ab9bb754a4d61260d2ac/proteingym/baselines/venusrem)
  structure code and quantizer assets are fetched unchanged.
  ProSST carries [CC BY-NC-ND 4.0](PROSST_LICENSE). The six AI4Protein
  checkpoint cards do not specify a separate license. As in this repository's
  ProSST entry, treat these assets as restricted to non-commercial use.
  This is not an independent grant of rights to the weights. Do not publish
  a built image or redistribute the checkpoints without permission.
- The local `torch_scatter` compatibility package comes unchanged from
  [ProteinGym's ProSST wrapper](https://github.com/ProteinGym/proteingym-models/tree/3cee07a4dc1f88df51eabc98c4446958656f786a/models/prosst/vendor),
  under the [ProteinGym MIT license](PROTEINGYM_LICENSE). The repository's
  MIT license does not relicense any third-party assets.
