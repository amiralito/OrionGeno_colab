# OrionGeno Gene Prediction + BUSCO (Colab)

Batch *ab initio* gene prediction on Google Colab using
[OrionGeno](https://github.com/BGIResearch/OrionGeno) — a phylogeny-aware deep-learning gene
finder (bidirectional Mamba encoder + differentiable HMM) — with `gffread` conversion and
built-in **BUSCO** completeness assessment. Point it at a genome (or a whole folder of them)
and it returns per-genome GTF + GFF3 + CDS + protein FASTA, a prediction stats table, and
BUSCO scores, all from a single notebook with form-field inputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amiralito/OrionGeno_colab/blob/main/OrionGeno_gene_prediction.ipynb)

## Pipeline

```
genome FASTA  →   OrionGeno           →   GTF (+ repeat GTF)  →   gffread    →   BUSCO
(one or many)     (bidirectional Mamba    (gene, transcript,      GFF3 + CDS     (proteins and/or
                   + differentiable HMM,   exon, CDS, UTRs)       + protein       genome mode)
                   lineage checkpoint)                            FASTA
```

## What it does

- Runs OrionGeno over **one or many genomes** (recursive folder scan, upload, or URL).
- Builds a **self-contained OrionGeno environment** beside Colab's, with its own PyTorch pinned to
  the newest version the `mamba-ssm` / `causal-conv1d` CUDA wheels are published for, and runs
  `main.py` with that interpreter. Colab's own stack is never modified and **no session restart is
  ever needed**. The wheel URLs are probed live, so this keeps working as Colab and upstream move.
- Downloads only the **lineage checkpoint** you pick, caching it on Drive for later sessions.
- Handles **Turing GPUs**: OrionGeno hardcodes bfloat16, which the free T4 has no kernels for,
  so the notebook patches the dtype to be env-driven and selects `float16` on pre-Ampere cards.
- Names outputs after each genome and prefixes gene/transcript IDs (`oriongeno_`).
- Converts each GTF to **GFF3 + CDS + protein FASTA** with `gffread`.
- **Gzips** all outputs and sorts them into `gtf/`, `repeat/`, `gff/`, `cds/`, `protein/`, `log/`, `busco/`,
  inside a **timestamped run folder** so consecutive runs never overwrite each other.
- Builds a per-genome **stats table** (genes, transcripts, CDS, exons, exons/transcript, UTRs,
  protein-length distribution, total CDS).
- Scores completeness with **BUSCO** in proteins and/or genome mode and **compiles a summary table**.
- All code cells are collapsed to **form fields** (`cellView: form`); mount Google Drive to persist
  inputs, weights and outputs.

## Requirements

- Google Colab with a **GPU runtime** (`Runtime → Change runtime type → GPU`).
- **T4 (16 GB) works**; an **L4 / A100** is much faster and lets you raise the batch size.
- Compute capability **≥ 7.0** (Volta or newer). Pascal/Maxwell are not supported by the Mamba kernels.
- **Python 3.10–3.13**, including Colab's current 3.13 default. No conda and no restart: cell 2
  probes the published `mamba-ssm` / `causal-conv1d` release assets, picks the newest PyTorch minor
  they cover, and installs that into an isolated env at `/content/oriongeno-env`.
- **~4 GB of local disk** for that environment, rebuilt per session (~3–5 min).
- Genome FASTA only (`.fa/.fasta/.fna`, optionally `.gz`). No RNA-seq or protein evidence required.

## Quick start

1. Open the notebook in Colab and select a **GPU runtime**.
2. Run **cell 1** (runtime check), **cell 2** (install OrionGeno + kernels + gffread), **cell 3** (verify).
3. **Cell 4** — optionally mount Drive, set `WORKDIR`, and stamp this run's folder.
4. **Cell 5** — pick the lineage checkpoint, set options, and choose the genome input mode.
5. **Cell 6** — download the checkpoint; **cell 7** — collect/stage the genome(s).
6. **Cell 8** — run OrionGeno + gffread; **cell 9** — view the stats table.
7. **Cells 10–13** — configure and run BUSCO, then compress the results.

## Notebook cells

| Cell | Step |
|------|------|
| 1 | Check runtime — GPU, compute capability & Python |
| 2 | Install OrionGeno (isolated env + matched Mamba wheels, gffread, bf16→fp16 dtype patch) |
| 3 | Verify the install *inside that env* (imports, CUDA kernels, GPU, gffread) |
| 4 | Storage — mount Drive & stamp a timestamped run folder |
| 5 | Prediction parameters & genome input |
| 6 | Download the lineage checkpoint from Hugging Face |
| 7 | Collect genome(s) |
| 8 | Run OrionGeno + gffread → gzipped outputs into `gtf/ repeat/ gff/ cds/ protein/ log/` |
| 9 | Per-genome prediction stats table → `prediction_summary.tsv` |
| 10 | BUSCO options (mode toggles + lineage) |
| 11 | Install BUSCO (+ genome-mode tools if enabled) |
| 12 | Run BUSCO + compile `busco_summary.tsv` |
| 13 | Compress & save BUSCO run directories into `oriongeno_predictions/busco/` |

## Inputs & parameters (cell 5)

**Checkpoint** (`CHECKPOINT`) — the only thing that selects a model. Lineage-specific checkpoints
from [BGI-Research/OrionGeno](https://huggingface.co/BGI-Research/OrionGeno):

| Checkpoint | Size | Stored dtype |
|---|---|---|
| `oriongeno_plants` | 488 MB | float32 |
| `oriongeno_other_vertebrates` | 488 MB | float32 |
| `oriongeno_fungi`, `oriongeno_mammals`, `oriongeno_birds`, `oriongeno_fish`, `oriongeno_arthropods`, `oriongeno_other_invertebrates` | 244 MB | bfloat16 |

**Species conditioning** (`SPECIES_NAME`) — optional, e.g. `Arabidopsis_thaliana`. It looks up a
species embedding in OrionGeno's table of ~23,800 species and **does not select a checkpoint**.
A name that is not in the table makes OrionGeno abort mid-run with a `KeyError`, so cell 5 checks
the table first, lists same-genus alternatives, and drops the name rather than passing it on.

**Other**
- `ID_PREFIX` — prefix for gene/transcript IDs (default `oriongeno_`; carries into GFF3 and FASTA headers).
- `BATCH_SIZE` — `auto` picks from GPU memory (T4 → 2, L4/4090 → 4, A40 → 8, A100 80 GB → 16).
- `WINDOW_LENGTH` / `FLANK` — output window and context, in bases. Both must be multiples of 512
  (cell 5 asserts it; OrionGeno otherwise exits with status 1 and no explanation). The notebook uses
  512000 / 0, the values in OrionGeno's parameter guide; the argparse defaults in the code are
  640000 / 40000.
- `INFERENCE_DTYPE` — `auto` = bfloat16 on Ampere+, float16 on Turing. `float32` is the most
  conservative setting, though not a fully fp32 path: upstream casts the gene-probability buffer to
  fp16 regardless (`prediction_annotator.py`).
- `WANT_REPEATS` — also write the repeat-region GTF.
- `WANT_CODING`, `WANT_PROTEIN` — extract CDS / protein FASTA with `gffread`.

**Genome source** (`GENOME_SOURCE`)
- `drive_dir` — run on **every** FASTA found recursively under `GENOME_DIR`.
- `drive_file` — a single genome already on Drive (`GENOME_PATH`).
- `url` — download a genome from `GENOME_URL`.
- `upload` — upload from your machine.

## Why a separate environment

OrionGeno's speed comes from `mamba-ssm` / `causal-conv1d`, whose CUDA kernels are compiled against
one exact PyTorch minor and C++ ABI. Upstream publishes wheels a release or two behind Colab: as of
this writing Colab ships **torch 2.11**, while the newest wheels cover **torch 2.10**. Building the
kernels from source takes far longer than a Colab session usually lasts, and downgrading Colab's own
PyTorch forces a session restart and breaks its other GPU libraries.

So cell 2 does neither. It creates `/content/oriongeno-env` with `uv`, installs the newest PyTorch
the wheels cover plus OrionGeno's dependencies there, and cell 8 invokes `main.py` with that
interpreter. The notebook kernel keeps Colab's stack for everything else. When upstream publishes
wheels for a newer PyTorch, the resolver picks them up with no edit.

## Checkpoints & dtype

OrionGeno hardcodes `MODEL_INFERENCE_DTYPE = torch.bfloat16` in `prediction_annotator.py` (the
module the CLI actually imports) and in the parallel `eval_model_class.py`. Turing GPUs (T4, sm_75) — the free Colab tier — have no bfloat16
kernels in `mamba-ssm`/`causal-conv1d`, so cell 2 rewrites those two lines to read
`ORIONGENO_INFERENCE_DTYPE` from the environment, and cell 5 sets `float16` automatically when
the compute capability is below 8.0. The HMM layer always runs in float32, as upstream, and the
gene-probability buffer is cast to fp16 by upstream at every setting. Nothing else in the repo is
modified.

The stored checkpoint dtype is irrelevant to this: `from_pretrained` is called with the selected
inference dtype either way. Pick the checkpoint by **clade**, not by dtype.

## Outputs

Each run writes to its own timestamped folder under `WORKDIR` (Drive when mounted, else the ephemeral
session), so nothing is ever overwritten. The model checkpoint sits outside the run folders and is
downloaded once:

```
WORKDIR/
├── oriongeno_weights/checkpoints/<lineage>/        # cached model, shared by every run
└── runs/
    └── run_20260827-142530[_tag]/                  # stamped by cell 4
        ├── oriongeno_predictions/
        │   ├── gtf/        <genome>_oriongeno.gtf.gz        # primary output — includes UTR features
        │   ├── repeat/     <genome>_oriongeno.repeat.gtf.gz # only with WANT_REPEATS
        │   ├── gff/        <genome>_gff.gff3.gz
        │   ├── cds/        <genome>_cds.fasta.gz
        │   ├── protein/    <genome>_protein.fasta.gz
        │   ├── log/        <genome>.log
        │   └── busco/      <genome>_busco_{prot,genome}_<lineage>.zip + busco_summary.tsv
        ├── prediction_summary.tsv   # per-genome: genes, transcripts, CDS, exons, UTRs, protein lengths
        └── run_config.json          # checkpoint, parameters, genome list, package versions
```

The folder name is `run_<YYYYMMDD>-<HHMMSS>` in the timezone set in cell 4 (default `Europe/London`;
the Colab clock itself is UTC), plus an optional `RUN_TAG` suffix. **Re-run cell 4 to start a new
run folder**; re-running cells 8–13 alone keeps writing into the current one, which is what you want
when you only want to redo BUSCO against a different lineage.

The **GTF is the primary output** and is the only one carrying explicit `five_prime_UTR` /
`three_prime_UTR` features. `gffread` folds UTRs into the exon coordinates of the GFF3, so the GFF3
transcript models are complete but the standalone UTR features are not repeated there.

## BUSCO (cells 10–13)

- **proteins mode** — scores the predicted annotation; needs only HMMER (fast).
- **genome mode** — scores the assembly via miniprot; independent of the annotation. Needs bbtools +
  miniprot and is CPU-bound, so it is much slower (consider an HPC for whole genomes).
- **Lineage** — pick a dataset matching the clade of your checkpoint (plant, fungal, arthropod,
  vertebrate, or generic `eukaryota`), or choose `other` and type any dataset (`busco --list-datasets`).
  All genomes in a batch are scored against the same lineage in one pass.
- **Several lineages** — every BUSCO output is named with the lineage (`<genome>_busco_prot_<lineage>.zip`),
  so they never collide. Change `BUSCO_LINEAGE` in cell 10 and re-run cells 10–13: the new zips land
  beside the old ones and `busco_summary.tsv` **accumulates** the rows, keyed by genome + mode + lineage
  (re-running a lineage replaces its rows rather than duplicating them). One table, every lineage.
- BUSCO always runs in a **local** directory (`/content/busco_runs`) because it uses symlinks that the
  Drive FUSE mount does not support; cell 13 compresses each run into the run folder's
  `oriongeno_predictions/busco/`, next to `busco_summary.tsv`.

## Notes & gotchas

- **CUDA OOM** → lower `BATCH_SIZE` in cell 5 (T4 ≈ 2; 24 GB ≈ 4; 48 GB ≈ 8; 80 GB ≈ 16).
- **Host RAM pressure on fragmented assemblies** → add `ORIONGENO_SEQUENCE_GROUP_SIZE=4000000` and
  `ORIONGENO_PACK_TARGET_SIZE=10000000` to the `ENV` dict in cell 8.
- **`ImportError` in cell 3** → delete `/content/oriongeno-env` and re-run cell 2.
- **Cell 2 finds no wheels at all** → upstream has not published for this Python yet. Add the newest
  `(mamba-ssm, causal-conv1d)` release pair to `WHEEL_PAIRS` at the top of cell 2; nothing else needs
  changing, because every module OrionGeno imports (`modules/mamba_simple`, `mamba2`, `mamba2_simple`,
  `block`, `mha`, `mlp`, and the `RMSNorm` / `layer_norm_fn` / `rms_norm_fn` API) is byte-identical
  from 2.2.5 through 2.3.2.
- **"No space left on device"** → the env plus a large genome and its outputs can approach Colab's
  disk quota; delete `/content/run` between batches.
- **Empty or nonsensical predictions on a T4** → set `INFERENCE_DTYPE = "float32"` in cell 5 and rerun.
- **`WINDOW_LENGTH`/`FLANK` must be multiples of 512** — any other value exits 1 with no message in the log.
- **Genome basenames must be unique** across a `drive_dir` batch; the staged copies are salted with the
  source path so nothing is silently overwritten, and cell 7 refuses duplicate names outright.
- **Edit a hidden cell** → cell menu (⋮) → *Show code*.
- **Multi-GPU** (`main.py multi --devices 0,1,...`) is not wired up here — Colab gives one GPU.
- Results persist on Drive when mounted; otherwise the save cells offer downloads.

## Citation

If you use this notebook, please cite OrionGeno and the tools it depends on.

- **OrionGeno** — Liu L, Cai X, Wang S, Deng Y, Wu Y, Pan Y, Wang J, Zhang C, Xia H, Tan N, Su K,
  Liu Y, Zhou X, Liu L, Wei T, Zhang Y, Li Q, Li Y, Yin P, Xu X. *Advancing ab initio genome
  annotation with OrionGeno.* bioRxiv. 2026. doi:10.64898/2026.04.26.720859
- **Mamba** — Dao T, Gu A. *Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality.* ICML 2024.
- **gffread** — Pertea G, Pertea M. *GFF Utilities: GffRead and GffCompare.* F1000Research. 2020;9:304.
  doi:10.12688/f1000research.23297.2
- **BUSCO** — Manni M, Berkeley MR, Seppey M, Simão FA, Zdobnov EM. *BUSCO Update: Novel and
  Streamlined Workflows along with Broader and Deeper Phylogenetic Coverage for Scoring of Eukaryotic,
  Prokaryotic, and Viral Genomes.* Mol Biol Evol. 2021;38(10):4647–4654. doi:10.1093/molbev/msab199
- **miniprot** (BUSCO genome mode) — Li H. *Protein-to-genome alignment with miniprot.*
  Bioinformatics. 2023;39(1):btad014. doi:10.1093/bioinformatics/btad014
- **OrthoDB** (BUSCO lineage datasets) — Kuznetsov D, Tegenfeldt F, Manni M, et al. *OrthoDB v11.*
  Nucleic Acids Res. 2023;51(D1):D445–D451. doi:10.1093/nar/gkac998
- **HMMER** — hmmer.org · **BBTools/BBMap** — Bushnell B., sourceforge.net/projects/bbmap

```bibtex
@article{liu2026oriongeno,
  author  = {Liu, Lin and Cai, Xudong and Wang, Shengfu and Deng, Yuan and Wu, Yiwen and Pan, Youliang and Wang, Jieyu and Zhang, Chao and Xia, Haopeng and Tan, Nongzhang and Su, Kui and Liu, Yang and Zhou, Xuping and Liu, Longqi and Wei, Tong and Zhang, Yong and Li, Qiye and Li, Yuxiang and Yin, Peng and Xu, Xun},
  title   = {Advancing ab initio genome annotation with {OrionGeno}},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.04.26.720859}
}

@article{pertea2020gffread,
  author  = {Pertea, Geo and Pertea, Mihaela},
  title   = {{GFF} Utilities: {GffRead} and {GffCompare}},
  journal = {F1000Research},
  volume  = {9},
  pages   = {304},
  year    = {2020},
  doi     = {10.12688/f1000research.23297.2}
}

@article{manni2021busco,
  author  = {Manni, Mos{\`e} and Berkeley, Matthew R. and Seppey, Mathieu and Sim{\~a}o, Felipe A. and Zdobnov, Evgeny M.},
  title   = {{BUSCO} Update: Novel and Streamlined Workflows along with Broader and Deeper Phylogenetic Coverage},
  journal = {Molecular Biology and Evolution},
  volume  = {38},
  number  = {10},
  pages   = {4647--4654},
  year    = {2021},
  doi     = {10.1093/molbev/msab199}
}
```

## License & acknowledgements

This notebook is a convenience wrapper. **OrionGeno itself is released under a non-commercial
license (academic and non-commercial research only)** — see [`LICENSE_NOTE.md`](LICENSE_NOTE.md)
before using it in any commercial context. BUSCO, miniprot, gffread, HMMER and BBTools are the work
of their respective authors and carry their own licenses; please consult each upstream repository.
Model weights are downloaded from Hugging Face at runtime and remain subject to the OrionGeno license.
