# OrionGeno Gene Prediction + BUSCO / compleasm (Colab)

Batch *ab initio* gene prediction on Google Colab using
[OrionGeno v1.1.2](https://github.com/BGIResearch/OrionGeno) — a deep-learning eukaryotic gene
finder (bidirectional Mamba encoder + differentiable HMM + embedded XGBoost transcript filter) —
with lossless GTF export, `gffread` CDS/protein extraction, GPU-free threshold re-filtering,
built-in **BUSCO** and **compleasm** completeness assessment, and **QC plots**. Point it at a
genome (or a whole folder of them) and it returns per-genome native GFF3 (full scored candidates +
learned-filtered high-confidence models + secondary tracks), GTF, CDS, protein FASTA, filter score
tables, prediction & completeness tables, and publication-ready QC figures, all from a single
notebook with form-field inputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amiralito/OrionGeno_Colab/blob/main/OrionGeno_gene_prediction.ipynb)

## Pipeline

```
genome FASTA  →  OrionGeno v1.1.2      →  GFF3 (scored + filtered)  →  gffread   →  BUSCO /       →  QC plots
(one or many)    (Mamba + HMM +           + GPU-free re-filtering      CDS +        compleasm        (lengths,
                  XGBoost filter)         + lossless GTF               proteins     (prot/genome)     scores, bars)
```

## What it does

- Runs OrionGeno v1.1.2 over **one or many genomes** (recursive Drive folder scan, single file,
  upload, or URL; supports plain, `.gz`, and `.bz2` FASTA).
- Builds a **self-contained OrionGeno environment** beside Colab's, with its own PyTorch pinned to
  the newest version covered by both the `mamba-ssm` / `causal-conv1d` CUDA wheels and the host
  NVIDIA driver, plus `pyproject.toml`-aligned dependencies (`transformers>=4.57,<5`, `scipy`,
  `xgboost`, etc.) and a **pinned OrionGeno v1.1.2 commit** (`ORIONGENO_REF`, configurable to `"main"`).
  Colab's own stack is never modified and **no session restart is ever needed**.
- Downloads only the **v1.1.2 lineage checkpoint** you pick (weights + required `filter/` XGBoost
  assets), caching it on Drive across sessions.
- Handles **Turing GPUs**: OrionGeno hardcodes `bfloat16` CUDA autocast, which the free T4 has no
  kernels for, so cell 2 patches `oriongeno/prediction_annotator.py` to read `ORIONGENO_INFERENCE_DTYPE`
  and disable CUDA autocast for `float32`, while cell 5 selects `float16` automatically on
  pre-Ampere cards.
- Supports **learned XGBoost transcript filtering** (`learned` or `none`, optional custom score
  threshold) plus an interactive **GPU-free threshold sweep & re-filtering cell (cell 9)** that
  previews kept genes/transcripts across cutoffs in milliseconds and optionally promotes a chosen
  cutoff to primary GFF3/GTF/CDS/protein outputs.
- Supports **multi-track output** (`anno1,anno2`, `anno1`, or `all`), **non-standard genetic codes**
  (with Biopython translation fallback when `GENETIC_CODE != 1`), and automatic selection of
  **13-class HiTE TE repeats** (`1.1.2/Plants_TE`) vs **binary repeats** (other checkpoints).
- Prefixes gene/transcript/repeat IDs consistently (`oriongeno_`) across GFF3, GTF, FASTA headers,
  and `.filter_scores.tsv` sidecars (keeping GPU-free re-filtering compatible).
- **Resumable & disk-safe batches**: skips already-completed genomes after a disconnect
  (`SKIP_COMPLETED = True`), optionally continues past single-genome errors (`CONTINUE_ON_ERROR`),
  and optionally deletes uncompressed per-genome scratch (`CLEAN_LOCAL_AFTER_SAVE`,
  `CLEAN_STAGED_GENOME`) after saving to Drive to protect Colab's local disk quota.
- **Gzips** all outputs into `gff/`, `gtf/`, `repeat/`, `cds/`, `protein/`, `filter/`, `log/`,
  `busco/`, `compleasm/` inside a **timestamped run folder** so consecutive runs never overwrite
  each other.
- Builds a per-genome **stats table** (candidates vs filtered genes/transcripts, CDS, exons,
  exons/transcript, strand-aware 5'/3' UTR-bearing transcripts, protein lengths, total CDS Mb,
  repeats).
- Scores completeness with **BUSCO v6** and/or **compleasm** (`odb12.2` datasets; `compleasm` is
  5–10× faster in genome mode and needs no BBMap/Java), accumulating results side by side in
  `completeness_summary.tsv`.
- Generates multi-panel **QC plots** (`qc_summary.png` + `qc_summary.pdf` in cell 15): protein
  length distribution, XGBoost `learned_score` distribution with cutoff line, and stacked
  completeness bars.
- All code cells are collapsed to **form fields** (`cellView: form`); mount Google Drive to persist
  inputs, weights, and outputs (or download zip bundles & plots directly when Drive is off).

## Requirements

- Google Colab with a **GPU runtime** (`Runtime → Change runtime type → GPU`).
- **T4 (16 GB) works**; an **L4 / A100** is much faster and allows larger batch sizes.
- Compute capability **≥ 7.0** (Volta or newer). Pascal/Maxwell are not supported by Mamba kernels.
- **Python 3.10–3.13**, including Colab's default runtime. Cell 2 probes published `mamba-ssm` /
  `causal-conv1d` release assets and matching PyTorch CUDA wheels, building `/content/oriongeno-env`
  with `uv` (~4–5 GB local disk, ~3–5 min per session).
- Genome FASTA only (`.fa/.fasta/.fna/.fas`, optionally `.gz` or `.bz2`). No RNA-seq or protein
  evidence required.

## Quick start

1. Open the notebook in Colab and select a **GPU runtime**.
2. Run **cell 1** (runtime check), **cell 2** (install OrionGeno + kernels + gffread), **cell 3** (verify).
3. **Cell 4** — optionally mount Drive, set `WORKDIR`, and stamp this run's folder.
4. **Cell 5** — pick the v1.1.2 lineage checkpoint, set options, and choose the genome input mode.
5. **Cell 6** — download the checkpoint (+ `filter/` assets); **cell 7** — collect/stage genome(s).
6. **Cell 8** — run OrionGeno + gffread.
7. **Cell 9** *(optional)* — preview a threshold sweep or re-filter scored predictions with zero GPU.
8. **Cell 10** — view `prediction_summary.tsv`.
9. **Cells 11–14** — configure, install, run, and compress BUSCO and/or `compleasm`.
10. **Cell 15** — generate `qc_summary.png` and `qc_summary.pdf`.

## Notebook cells

| Cell | Step |
|------|------|
| 1 | Check runtime — GPU, compute capability, driver CUDA version, RAM, disk & Python |
| 2 | Install OrionGeno (pinned v1.1.2 ref, isolated env + matched Mamba/PyTorch wheels, filter deps, gffread, dtype patch) |
| 3 | Verify the install *inside that env* (imports, CUDA kernels, filter deps, dtype patch, GPU, gffread) |
| 4 | Storage — mount Drive & stamp a timestamped run folder |
| 5 | Prediction parameters, disk-cleanup toggles & genome input |
| 6 | Download the v1.1.2 lineage checkpoint (+ `filter/` assets) from Hugging Face |
| 7 | Collect & validate genome(s) |
| 8 | Run OrionGeno + gffread → gzipped outputs into `gff/ gtf/ repeat/ cds/ protein/ filter/ log/` |
| 9 | Re-filter scored predictions *(optional, GPU-free)* — threshold sweep preview + optional cutoff promotion |
| 10 | Per-genome prediction stats table → `prediction_summary.tsv` (+ zip download if Drive is off) |
| 11 | Completeness options — choose `busco`, `compleasm`, or `both` + modes + OrthoDB lineage |
| 12 | Install BUSCO / `compleasm` (+ `miniprot` / `bbmap` only when needed) |
| 13 | Run BUSCO / `compleasm` + compile `completeness_summary.tsv` (and `busco_summary.tsv`) |
| 14 | Compress & save BUSCO / `compleasm` run directories |
| 15 | QC plots & visual report → `qc_summary.png` + `qc_summary.pdf` |

## Inputs & parameters (cell 5)

**Checkpoint** (`CHECKPOINT`) — OrionGeno v1.1.2 lineage checkpoints on
[BGI-Research/OrionGeno](https://huggingface.co/BGI-Research/OrionGeno/tree/main/checkpoints/1.1.2)
(all stored in `bfloat16` and bundled with matched `filter/` XGBoost assets):

| Checkpoint | Weights size | Default window / flank | Gene tracks | Active repeat head |
|---|---|---|---|---|
| `1.1.2/Plants_TE` | 391 MB | `409600` / `45200` | `anno1`–`anno5` | `hite_repeat` (13-class TE) |
| `1.1.2/Fungi_Protists` | 280 MB | `40960` / `4520` | `anno1`–`anno2` | `repeat` (binary) |
| `1.1.2/Invertebrate` | 389 MB | `640000` / `40000` | `anno1`–`anno5` | `repeat` (binary) |
| `1.1.2/Vertebrate` | 389 MB | `640000` / `40000` | `anno1`–`anno5` | `repeat` (binary) |

*(Note: OrionGeno v1.1.2 removed `--species-name` conditioning and requires the v1.1.2 checkpoint
directories with `filter/` assets; legacy `v1.0.2` checkpoints do not include `filter/`.)*

**Other parameters**
- `GENE_TRACKS` — `anno1,anno2` (checkpoint default), `anno1` (faster single track), or `all`.
- `GENE_FILTER_MODE` — `learned` (default: scores all candidates and writes `.filtered.gff3`, used
  for GTF/CDS/protein/completeness) or `none` (scores candidates without removing any).
- `GENE_FILTER_THRESHOLD` — blank uses the checkpoint's calibrated cutoff; or enter a value in `0..1`.
- `ID_PREFIX` — prefix for gene/transcript/repeat IDs (default `oriongeno_`; applied consistently to
  GFF3, GTF, FASTA headers, and `.filter_scores.tsv`).
- `BATCH_SIZE` — `auto` delegates to OrionGeno's built-in VRAM-aware auto-batcher (with automatic
  CUDA OOM backoff), or set a positive integer (`1`, `2`, `4`, `8`, `16`).
- `WINDOW_LENGTH` / `FLANK` — `auto` uses each checkpoint's calibrated defaults from `config.json`.
  Manual overrides require `WINDOW_LENGTH` to be a multiple of 512 and `FLANK > 0` (`FLANK = 0` is
  unsupported in v1.1.2).
- `GENETIC_CODE` — NCBI translation table ID (default `1`; e.g., `6` for *Tetrahymena*). When not `1`,
  proteins are translated from extracted CDS using Biopython with the selected table instead of
  `gffread -y`.
- `INFERENCE_DTYPE` — `auto` = `bfloat16` on Ampere+, `float16` on Turing (T4). `float32` disables
  CUDA autocast entirely (slowest, most conservative).
- `WANT_REPEATS` — automatically uses `--output-hite-repeat True` on `1.1.2/Plants_TE` (13-class TE
  annotations) and `--output-repeat True` on the other checkpoints (binary repeats).
- `WANT_CODING`, `WANT_PROTEIN` — extract CDS / protein FASTA from the primary GFF3.
- `SKIP_COMPLETED` / `CONTINUE_ON_ERROR` — resume interrupted multi-genome batches cleanly.
- `CLEAN_LOCAL_AFTER_SAVE` / `CLEAN_STAGED_GENOME` — free local `/content` disk after each genome is
  gzipped to Drive (leave `CLEAN_STAGED_GENOME = False` if running genome-mode BUSCO/`compleasm` or
  re-extracting FASTA in cell 9).

**Genome source** (`GENOME_SOURCE`)
- `drive_dir` — run on **every** FASTA found recursively under `GENOME_DIR` (skips hidden files/folders).
- `drive_file` — a single genome already on Drive (`GENOME_PATH`).
- `url` — download a genome from `GENOME_URL` (handles query strings and checks FASTA header).
- `upload` — upload from your machine.

## Why a separate environment

OrionGeno's speed comes from `mamba-ssm` / `causal-conv1d`, whose CUDA kernels are compiled against
one exact PyTorch minor and C++ ABI. Upstream often publishes wheels a release or two behind Colab,
and OrionGeno v1.1.2 also pins `transformers>=4.57,<5` and `tokenizers>=0.22,<0.23` alongside
`scipy` and `xgboost`. Building Mamba kernels from source takes far longer than a Colab session, and
downgrading Colab's PyTorch forces a session restart and breaks preinstalled libraries.

Cell 2 checks out the pinned OrionGeno v1.1.2 commit (`ORIONGENO_REF`), creates
`/content/oriongeno-env` with `uv`, matches the newest Mamba wheels against both the host driver's
CUDA version and PyTorch's wheel index (`cu128`/`cu126`, `cxx11abiTRUE` for PyTorch ≥ 2.7), installs
OrionGeno's dependencies there, and cell 8 runs `main.py predict` with that interpreter.

## Checkpoints & dtype

OrionGeno hardcodes `MODEL_INFERENCE_DTYPE = torch.bfloat16` in `oriongeno/prediction_annotator.py`
and enters `torch.autocast(device_type="cuda", dtype=MODEL_INFERENCE_DTYPE)` during forward passes.
Turing GPUs (T4, `sm_75`) have no `bfloat16` kernels, and CUDA autocast does not accept `float32`.
Cell 2 patches `prediction_annotator.py` to read `ORIONGENO_INFERENCE_DTYPE` and disable CUDA
autocast when `float32` is chosen; cell 5 picks `float16` automatically when compute capability < 8.0.
The HMM layer always runs in `float32` as upstream.

## Outputs

Each run writes to its own timestamped folder under `WORKDIR`, so nothing is overwritten. Model
checkpoints sit outside the run folders and are downloaded once:

```
WORKDIR/
├── oriongeno_weights/checkpoints/1.1.2/<lineage>/  # cached weights + filter/, shared across runs
└── runs/
    └── run_20260827-142530[_tag]/                  # stamped by cell 4
        ├── oriongeno_predictions/
        │   ├── gff/        <genome>_oriongeno.filtered.gff3.gz  # primary filtered gene models (native GFF3)
        │   │               <genome>_oriongeno.gff3.gz           # all scored candidates
        │   │               <genome>_oriongeno.anno2*.gff3.gz    # secondary track(s) if selected
        │   ├── gtf/        <genome>_oriongeno.gtf.gz            # lossless GTF of primary annotation
        │   ├── repeat/     <genome>_oriongeno.{hite_repeat,repeat}.gff3.gz  # if WANT_REPEATS
        │   ├── cds/        <genome>_cds.fasta.gz
        │   ├── protein/    <genome>_protein.fasta.gz
        │   ├── filter/     <genome>_oriongeno*.filter_scores.tsv.gz + .filter.json
        │   ├── log/        <genome>.log (+ BUSCO / compleasm logs)
        │   ├── busco/      <genome>_busco_{prot,genome}_<lineage>.zip + busco_summary.tsv
        │   └── compleasm/  <genome>_compleasm_{prot,genome}_<lineage>.zip
        ├── prediction_summary.tsv       # candidates, filtered genes/tx, CDS, exons, 5'/3' UTRs, aa stats, repeats
        ├── refilter_threshold_sweep.tsv # gene/transcript counts across score cutoffs (cell 9)
        ├── completeness_summary.tsv     # unified BUSCO & compleasm table across all lineages (cell 13)
        ├── qc_summary.png / .pdf        # protein lengths, score distributions, completeness bars (cell 15)
        └── run_config.json              # checkpoint, parameters, genome list, package versions & git commit
```

## Completeness: BUSCO & compleasm (cells 11–14)

- **proteins mode** — scores the primary predicted proteome; needs only HMMER (fast).
- **genome mode** — scores the assembly via `miniprot`; independent of annotation.
- **`COMPLETENESS_TOOL = "compleasm"`** — drop-in faster alternative to BUSCO (`v0.2.10+`, supports
  `odb10`, `odb12`, and `odb12.2`); 5–10× faster in genome mode on Colab CPUs and needs no BBMap/Java.
  Choose `"both"` to compare BUSCO and `compleasm` side by side in `completeness_summary.tsv` and
  cell 15's QC plot.
- **Several lineages** — every zip carries tool + mode + lineage, and `completeness_summary.tsv`
  accumulates rows keyed by `(genome, tool, mode, lineage)` (saved incrementally after every run).
- Both tools run and cache OrthoDB datasets on local SSD (`/content/busco_runs`,
  `/content/compleasm_runs`) because BUSCO uses symlinks (unsupported on Drive FUSE) and thousands of
  tiny `.hmm` files (slow on Drive FUSE); cell 14 safely zips each run locally and copies it to Drive.

## Notes & gotchas

- **CUDA OOM** → keep `BATCH_SIZE = "auto"` (OrionGeno auto-sizes from VRAM and backs off on OOM) or
  set an explicit integer (`1` or `2`).
- **Host RAM pressure on fragmented assemblies** → add `ORIONGENO_SEQUENCE_GROUP_SIZE=4000000`,
  `ORIONGENO_PACK_TARGET_SIZE=10000000`, or `ORIONGENO_MAX_CHUNKS_PER_INFERENCE_GROUP=128` to the
  `ENV` dict in cell 8.
- **`ImportError` in cell 3** → delete `/content/oriongeno-env` and re-run cell 2.
- **Cell 2 finds no wheels** → upstream has not published for your Python version yet. Add the newest
  `(mamba-ssm, causal-conv1d)` release pair to `WHEEL_PAIRS` at the top of cell 2.
- **"No space left on device"** → enable `CLEAN_LOCAL_AFTER_SAVE = True` (and `CLEAN_STAGED_GENOME = True`
  when not running genome-mode completeness) in cell 5, or delete `/content/run` between batches.
- **Empty or suspicious predictions on a T4** → set `INFERENCE_DTYPE = "float32"` in cell 5 and rerun.
- **Genome basenames must be unique** across a `drive_dir` batch (after filename normalization); cell 7
  detects duplicates and refuses silent overwrites.
- **Edit a hidden cell** → cell menu (⋮) → *Show code*.
- **Multi-GPU** (`oriongeno multi --devices 0,1,...`) is not wired up here — Colab provides one GPU.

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
- **compleasm** — Huang N, Li H. *compleasm: a faster and more accurate reimplementation of BUSCO.*
  Bioinformatics. 2023;39(10):btad595. doi:10.1093/bioinformatics/btad595
- **miniprot** (genome mode) — Li H. *Protein-to-genome alignment with miniprot.*
  Bioinformatics. 2023;39(1):btad014. doi:10.1093/bioinformatics/btad014
- **OrthoDB** (lineage datasets) — Kuznetsov D, Tegenfeldt F, Manni M, et al. *OrthoDB v11.*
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

@article{huang2023compleasm,
  author  = {Huang, Neng and Li, Heng},
  title   = {compleasm: a faster and more accurate reimplementation of {BUSCO}},
  journal = {Bioinformatics},
  volume  = {39},
  number  = {10},
  pages   = {btad595},
  year    = {2023},
  doi     = {10.1093/bioinformatics/btad595}
}
```

## License & acknowledgements

This notebook is a convenience wrapper. **OrionGeno itself is released under a non-commercial
license (academic and non-commercial research only)** — see [`LICENSE_NOTE.md`](LICENSE_NOTE.md)
before using it in any commercial context. BUSCO, compleasm, miniprot, gffread, HMMER, BBTools,
XGBoost, and SciPy are the work of their respective authors and carry their own licenses; please
consult each upstream repository. Model weights are downloaded from Hugging Face at runtime and
remain subject to the OrionGeno license.
