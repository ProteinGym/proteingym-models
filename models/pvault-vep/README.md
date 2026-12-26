---
# Model identifier used for referencing this model in the benchmark system
name: pvault-vep

# Import string for the evedesign model class to run
model_class: "proteingym.models.pvault_vep.model:PvaultVepModel"

tags: ["zero-shot"]

family: Sequence-structure

# Multi-target support flag
multi_y: false

# CPU-only Rust inference (no GPU or PyTorch runtime required)
hyper_parameters:
    # Pre-trained pvault-VEP checkpoint baked into the image at build time
    vep_model_path: "/opt/program/weights/pvvep08_v82_poe_c2_fold1.pvvep"
    # Path to or name of the pvault binary ("pvault" resolves via PATH)
    pvault_binary: "pvault"
    # "auto" uses 3D+MSA when both are provided, and falls back to 3D-only or
    # MSA-only when one modality is absent
    modality: "auto"
    # "auto" uses per-residue pLDDT B-factors when present and treats structures
    # without B-factors as unweighted 3D coordinates; set "experimental" for
    # crystallographic PDBs carrying non-pLDDT B-factors
    pdb_source: "auto"
    # CPU thread override (null = auto-scale to cgroup/affinity-capped physical cores)
    threads: null
    # Optional key into entity.structures when multiple structures exist (L <= 2048)
    structure_name: null
---

# Model Card for pvault-VEP (evedesign-wrapped)

Zero-shot protein variant effect predictor combining 3D structure and MSA evolutionary signals in a compact (~21 MiB), CPU-only Rust model.

This model wraps [pvault-VEP](https://github.com/Rexceltech/pvault)
(`pvault v0.2.0`), a factorized dual-tower Potts and Hopfield model with no GPU,
PyTorch, or ONNX runtime dependencies. From a single deterministic pass on the
wild-type target, it scores single substitutions, multi-mutants, deletions,
insertions, compound multi-edit indels, and truncations on one calibrated scale (`WT = 0.0`, higher = more
fit/tolerated). When both an MSA and a 3D structure are available,
`modality="auto"` fuses both towers; when only one modality is present, it falls
back cleanly to 3D-only or MSA-only scoring. It also supports cropped domain
MSAs and long proteins (`L > 2048`).

For full methodological details and evaluations, see the
[upstream model card](https://github.com/Rexceltech/pvault/blob/v0.2.0/docs/pvvep-model-card.md).

## Architecture

- **3D structure tower (~10.6 MiB, sequence-free):** 4-layer edge-gated MPNN
  (`d = 160`, `k = 32` spatial neighbors plus global Hopfield modes) operating
  strictly on 3D backbone kinematics (`N, Cα, C, O`, virtual `Cβ`), secondary
  structure, local structural alphabet states, half-sphere exposure, and
  Gaussian Network Model spectral features without wild-type amino acid inputs.
- **Evolutionary (MSA) tower (~10.6 MiB, structure-free):** 4-layer edge-gated
  MPNN (`d = 160`, `k = 24` local and APC-MI edges plus global Hopfield modes)
  over multi-scale MSA profiles, phylogenetic depth/clade features, reversible
  substitution-rate priors, empirical indel statistics, and closed-form
  regularized direct coupling analysis (`GaussDCA`).
- **Product-of-Experts fusion:** Combines per-site Potts fields, symmetric
  pairwise couplings, and low-rank global Hopfield modes from both towers via
  unsupervised held-out homolog likelihood temperatures, with zero parameters
  fitted to experimental DMS or clinical data.
- **Unified substitution and indel scoring:** Evaluates multi-mutants
  analytically under the fused Potts + Hopfield Hamiltonian and scores
  deletions, insertions, and compound multi-edit variants on the same physical
  scale via banded global affine-gap Gotoh decomposition (exact `M × M − M × D + D × D`
  Potts couplings), exact Durbin uniform-background deletion log-odds,
  Profile-HMM Forward register-shift marginalization, and a physics-based 3D
  structural indel potential.
- **Hardware requirements:** Pure CPU (~21 MiB `mmap`-backed weights). Requires
  `x86-64-v3` (AVX2/FMA) on Linux `amd64` or `ARMv8-A` + NEON on Linux `arm64`.

## Training data

Pretrained strictly self-supervised on 109,107 natural protein sequence clusters
(87,107 3D clusters from commercial-permissive PDB and AlphaFold DB releases,
plus 22,000 MSA-only clusters). Training uses no experimental DMS fitness
measurements, stability (`ΔΔG`) labels, clinical pathogenicity annotations,
auxiliary functional supervision, or external pretrained language model
embeddings.

## Build-time network access

All artifacts are downloaded and SHA-256 verified during image build; the
container runs fully offline (`docker run --network none`).

| Method | URL / Registry | Purpose & Verification |
| :--- | :--- | :--- |
| `GET` | `docker.io/library/python:3.12-slim-bookworm` | Base Linux/Python image (`Dockerfile` & `Singularity.def`). |
| `GET` | `https://deb.debian.org` *(Debian Bookworm apt)* | Install `curl` and `ca-certificates` at build time. |
| `GET` | `ghcr.io/astral-sh/uv:0.13.8` | Pinned `uv` `0.13.8` package manager (`Dockerfile`). |
| `GET` | `https://astral.sh/uv/0.13.8/install.sh` | Pinned `uv` `0.13.8` installer script (`Singularity.def`; fetches `uv` archive from `https://github.com/astral-sh/uv/releases/download/0.13.8/*`). |
| `GET` | `https://github.com/Rexceltech/pvault/releases/download/v0.2.0/pvault-v0.2.0-x86_64-unknown-linux-musl.tar.gz` | Static Linux `amd64` `musl` `pvault v0.2.0` binary + `LICENSE` & `NOTICE.md` (`SHA-256: 2abeb215dfee1ce3d78c13195a6094f920c94efe2a344544a4d989f72a750383`). |
| `GET` | `https://github.com/Rexceltech/pvault/releases/download/v0.2.0/pvault-v0.2.0-aarch64-unknown-linux-musl.tar.gz` | Static Linux `arm64` `musl` `pvault v0.2.0` binary + `LICENSE` & `NOTICE.md` (`SHA-256: 46d5b5fefbc756f66fa69d18405a5a62ce776288c8ae993836d5f71dd698eeeb`). |
| `GET` | `https://huggingface.co/Rexceltech/pvault-models/resolve/d339a27c88649a1f2c09e924684015260eae977a/pvvep08_v82_poe_c2_fold1.pvvep` | Pinned pre-trained `pvault-VEP` weights (`22,309,248 B`, `SHA-256: 4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b`). |
| `GET` | `https://pypi.org/simple`, `https://files.pythonhosted.org` | Pinned Python dependencies via `uv sync --frozen --no-cache` (`proteingym-base==0.2.0`, `evedesign[proteingym]==0.0.8`). |

## License

- **Wrapper code (`models/pvault-vep/`):** MIT License (see `LICENSE`).
- **`pvault` binary & source code (`Rexceltech/pvault`):**
  [`AGPL-3.0-or-later`](https://github.com/Rexceltech/pvault/blob/v0.2.0/LICENSE);
  commercial dual licensing available via RexCelTech (`support@rexceltech.com`).
- **Pre-trained model weights (`pvvep08_v82_poe_c2_fold1.pvvep`):**
  [`CC-BY-NC-4.0`](https://creativecommons.org/licenses/by-nc/4.0/) (see
  `MODEL_LICENSE.md`). Non-commercial academic research and public benchmarking
  such as ProteinGym are explicitly permitted; commercial use requires a
  separate commercial license from RexCelTech.

All license and attribution notices are preserved inside the container image at
`/opt/program/LICENSE`, `/opt/program/MODEL_LICENSE.md`, and
`/opt/program/licenses/pvault/{LICENSE,NOTICE.md}`.

## Citation

Archived Zenodo software record: Concept DOI
[`10.5281/zenodo.25201269`](https://doi.org/10.5281/zenodo.25201269) (`v0.2.0`
version DOI [`10.5281/zenodo.25665005`](https://doi.org/10.5281/zenodo.25665005)).

```bibtex
@software{heffern_2026_pvault,
  author       = {Heffern, Graham and Joseph, Soumya},
  title        = {{pvault: Zero-Copy Referential Proteome \& 3D Structure Engine}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.2.0},
  doi          = {10.5281/zenodo.25201269},
  url          = {https://doi.org/10.5281/zenodo.25201269}
}
```
