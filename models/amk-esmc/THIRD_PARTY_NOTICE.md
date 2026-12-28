# VarCadence third-party notices

The image includes the following files in `/opt/program/`, alongside the
model card. The license for each component applies to that component.

| Component | Source and scope | File in this image |
| --- | --- | --- |
| ProteinGym wrapper and tests | [ProteinGym Models](https://github.com/ProteinGym/proteingym-models/blob/main/LICENSE), MIT | [LICENSE](LICENSE) |
| ESM-C 600M and tokenizer | [Biohub checkpoint](https://huggingface.co/biohub/ESMC-600M/tree/45ba85f9664ac065e37fe130fae1ecf43ba92b01), [MIT license](https://github.com/Biohub/esm/blob/0e49787c701f63416d39b0007a2ee4269e740620/LICENSE.md) and additional notices | [ESMC_LICENSE](ESMC_LICENSE) |
| AMK v4 method and code attribution | [CytoLex AAKG-M](https://github.com/CytoLex/AAKG-M/blob/32c0d171de2dc611b3438b09858b9cfd09515deb/LICENSE), Apache License 2.0 | [APACHE_LICENSE](APACHE_LICENSE) |

Biohub's [model card](https://huggingface.co/biohub/ESMC-600M/blob/45ba85f9664ac065e37fe130fae1ecf43ba92b01/README.md)
also points to the third-party notices reproduced below. Use of ESM-C
is subject to the [Biohub Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).
The image includes the checkpoint's model card at `data/esmc-600m/README.md`.

VarCadence adapts the supervised rank-based readout from CytoLex AMK v4.
The image contains no CytoLex checkpoints, prediction tables or feature
archives. Those assets have [separate terms](https://github.com/CytoLex/AAKG-M/blob/32c0d171de2dc611b3438b09858b9cfd09515deb/LICENSE-WEIGHTS.md).

## Biohub ESM upstream notice

This section reproduces [Biohub's THIRD_PARTY_NOTICE.md](https://github.com/Biohub/esm/blob/0e49787c701f63416d39b0007a2ee4269e740620/THIRD_PARTY_NOTICE.md).
Its dependency list describes the upstream ESM repository. VarCadence uses
the native Transformers loader. Its Python dependencies are recorded in
[uv.lock](uv.lock) and retain their respective licenses.

The code in this repository depends on the following third-party libraries:

| Library | License | Link |
|----------|----------|----------|
| flash-attn | BSD | https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE |
| PyTorch | BSD | https://github.com/pytorch/pytorch/blob/main/LICENSE |
| xformers | BSD | https://github.com/facebookresearch/xformers/blob/main/LICENSE |
| jaxtyping | MIT | https://github.com/patrick-kidger/jaxtyping/blob/main/LICENSE |
| einops | MIT | https://github.com/arogozhnikov/einops/blob/main/LICENSE |
| omegaconf | BSD | https://github.com/omry/omegaconf/blob/master/LICENSE |
| attrs | MIT | https://github.com/python-attrs/attrs/blob/main/LICENSE |
| scipy | BSD-3-Clause | https://github.com/scipy/scipy/blob/main/LICENSE.txt<br>https://github.com/scipy/scipy/blob/main/LICENSES_bundled.txt |
| lightning / torchmetrics | Apache 2.0 | https://github.com/Lightning-AI/torchmetrics/blob/master/LICENSE |
