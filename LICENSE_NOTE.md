# License note — read before using OrionGeno

This repository contains **only a Colab notebook and documentation**. It carries no OrionGeno code
or model weights; both are fetched at runtime from
[BGIResearch/OrionGeno](https://github.com/BGIResearch/OrionGeno) and
[BGI-Research/OrionGeno on Hugging Face](https://huggingface.co/BGI-Research/OrionGeno).

## OrionGeno is non-commercial only

OrionGeno is distributed under the **OrionGeno Non-Commercial License (Academic & Non-Commercial
Use Only)**. Per the upstream README:

> **Academic & Non-Commercial Use**: You are free to use, modify, and distribute the software
> strictly for non-commercial, academic, and scientific research purposes, in compliance with
> this license.
>
> **Commercial Use**: Any commercial utilization, including but not limited to selling the
> software, integrating it into commercial platforms, using it for enterprise internal
> production, or providing paid cloud services, is strictly prohibited without prior written
> permission and a separate commercial license from BGI-Research.

Commercial licensing inquiries: <yinpeng@genomics.cn>.

**This applies to the model weights as well as the code.** Annotations produced by OrionGeno are
derived from a non-commercially licensed model; if you intend to use them in a commercial
context, obtain a license from BGI-Research first.

The notebook cannot check or enforce this. Running it in Colab is running OrionGeno — the license
follows the tool, not the wrapper.

## Third-party tools invoked by the notebook

| Tool | License | Notes |
|---|---|---|
| [OrionGeno](https://github.com/BGIResearch/OrionGeno) | Non-Commercial (Academic & Non-Commercial Use Only) | Code **and** model weights |
| [mamba-ssm](https://github.com/state-spaces/mamba) / [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) | Apache-2.0 | Installed as prebuilt CUDA wheels |
| [XGBoost](https://github.com/dmlc/xgboost) / [SciPy](https://scipy.org) | Apache-2.0 / BSD-3-Clause | OrionGeno v1.1.2 embedded transcript filter dependencies |
| [gffread](https://github.com/gpertea/gffread) | MIT | CDS / protein FASTA extraction |
| [BUSCO](https://gitlab.com/ezlab/busco) | MIT | Completeness assessment |
| [compleasm](https://github.com/huangnengCSU/compleasm) | Apache-2.0 | Fast completeness assessment (alternative to BUSCO) |
| [miniprot](https://github.com/lh3/miniprot) | MIT | Genome-mode completeness (BUSCO & compleasm) |
| [HMMER](http://hmmer.org) | BSD-3-Clause | BUSCO dependency |
| [BBTools/BBMap](https://sourceforge.net/projects/bbmap/) | BSD-3-Clause | BUSCO genome mode only |
| [OrthoDB](https://www.orthodb.org) lineage datasets | CC-BY-4.0 | Downloaded by BUSCO |

## This wrapper

The notebook and documentation in this repository are offered under the MIT License. That covers
the wrapper only, and grants no rights whatsoever in OrionGeno or its weights.

## Citation

Liu L, Cai X, Wang S, et al. *Advancing ab initio genome annotation with OrionGeno.* bioRxiv. 2026.
doi:[10.64898/2026.04.26.720859](https://doi.org/10.64898/2026.04.26.720859)
