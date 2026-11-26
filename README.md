# gpu-hbf-attachment-study: four ways to attach High Bandwidth Flash to a GPU

A cycle-level comparison of four GPU memory organizations for LLM inference, with the model
weights in **High Bandwidth Flash (HBF)**. One simulator, built from **Accel-Sim / GPGPU-Sim**
(GPU), **Ramulator 2** (HBM) and **HBF-Sim** (the flash device), runs all four; a configuration
file selects the organization. Workloads: one full **Qwen3-1.7B decode token** (1,819 kernels,
all 3.44 GB of weights in HBF) and **vectorAdd**.

| | Organization | How a flash request travels |
|---|---|---|
| **C1** | GPU + HBM only (baseline) | No flash: every address is HBM |
| **C2** | GPU + DRAM + HBF, **HBF-Sim as published** | The GPU memory controller sends flash requests through the DRAM queue; they share its 257 request slots |
| **C3** | GPU + HBM and HBF **side by side** | The GPU memory controller sends flash requests to a separate HBF port with its own queue and 257 request slots per partition (the same number as C2, so the two differ only in the path) |
| **C4** | **H3**: HBF **behind the HBM base die** (Ha et al., IEEE CAL 2026) | The GPU is unchanged and sees only HBM. The HBM base die routes flash addresses over a 10 ns die-to-die hop to the HBF stack; a 16 MiB **latency-hiding buffer (LHB)** in the base die holds the next weights |

## Quick check: reproduce the vectorAdd results (about 1 hour, including setup)

vectorAdd runs in minutes, so it is the fastest way to check the simulator on your own machine.
These commands rebuild everything from scratch and rerun the four vectorAdd runs of the report
(Ubuntu shown; on other Linux systems install Apptainer, git and Python ≥ 3.10 your own way).

```bash
# setup (once): Apptainer, the code, the container and the simulator
sudo apt-get update && sudo apt-get install -y software-properties-common git python3
sudo add-apt-repository -y ppa:apptainer/ppa && sudo apt-get update && sudo apt-get install -y apptainer
git clone https://github.com/lakshay18bansal/gpu-hbf-attachment-study.git   # on a network error, run it again
cd gpu-hbf-attachment-study
apptainer build --fakeroot accelsim.sif setup/accelsim.def   # 10-20 min; if refused: sudo apptainer build accelsim.sif setup/accelsim.def
export HBF_CONTAINER=$PWD/accelsim.sif                      # needed in every new terminal
simulator/build.sh                                          # 10-15 min, ends with "build OK"

# run C1, C2, C3 (257 slots) and C4 on vectorAdd, 4 at a time (about 30 min; C2 and C3 are the slow ones)
models/run_experiments.sh --jobs 4 vectoradd

# compare with the shipped results: every line must say PASS
python3 tools/check_vectoradd.py
```

Expected output (the vectorAdd numbers of the report):

```
       your cycles     shipped    vs C1   latency  LHB hits  match
C1          85,434      85,434    1.00x    0.37us         -  PASS
C2       3,377,812   3,377,812   39.54x   19.57us         -  PASS
C3       3,302,327   3,302,327   38.65x   19.29us         -  PASS
C4         120,403     120,403    1.41x    0.48us     97.8%  PASS
```

Your runs are in `runs/<run>/` (`summary.txt` has the main numbers); the shipped ones are in
[`results/vectoradd/`](results/vectoradd/). The full study (82 runs, about 110 core-hours) is in
[Reproduce every result](#reproduce-every-result-on-another-pc).

## Main result (one Qwen3-1.7B decode token, tR = 15 µs)

| Model | ms/token | tokens/s | vs C1 | Weight bandwidth |
|---|---|---|---|---|
| C1 HBM only | 29.33 | 34.1 | 1.00× | 117 GB/s |
| C2 shared controller | 236.03 | 4.2 | 8.05× | 14.6 GB/s |
| C3 side by side, 257 slots | 270.89\* | 3.7 | 9.24× | 12.7 GB/s |
| C4 H3 (LHB 16 MiB) | 29.11 | 34.4 | 0.99× | 118 GB/s |

\* Projected from one decoder layer, because the full run takes about a day:
C3 = C2 full × (C3 layer / C2 layer). `python3 tools/project_c3_full.py` recomputes it and shows
that the same projection is within 0.6% of the real full run for C4 and for C3 with its default
(unlimited) slot pool. That C3 variant, with 32,768 flash slots per partition, takes 91.85 ms (3.13×).

- Without latency hiding (C2, C3) a token is 8–9× slower: the GPU's request slots, sized for
  DRAM latency, cannot keep enough µs-latency flash reads in flight (`results/qwen3_layer13/*slots*`).
- H3 keeps HBM speed: 95.5% of flash requests hit the LHB and every weight page is read from
  NAND once. **This assumes, as the H3 paper does (Sec. III-C), that the order of weight reads is
  known in advance**; the simulator gives the LHB that order from the trace, so C4 is a best case.
- Once latency is hidden, the flash array's bandwidth (sub-arrays × 4 KiB / tR ≈ 140 GB/s here)
  is the only limit (tR 20 µs, 256 sub-arrays, lm_head).

**All results, sweeps and per-run files: [results/README.md](results/README.md).**

---

## For AI agents and maintainers: where everything is

| What | Where |
|---|---|
| Every result table and how each number is derived | `results/README.md` |
| One row per run (cycles, time, vs C1, HBF GB/s, LHB hits) | `results/summary.csv` |
| Per-run record (config, summary, per-kernel cycles, full log `run.log.xz`) | `results/<group>/<run>/` |
| The exact configuration of any run | `results/<group>/<run>/gpgpusim.config` + `memory.yaml` |
| How a configuration is assembled | `models/run.sh` (header) |
| Shared and per-model settings | `models/base/hbfsim_qwen3.config` (HBF-Sim, verbatim), `models/base/common.config`, `models/C*/config.overrides` |
| HBM device | `models/memory/hbm2e_slice8.py` (exported to `memory.yaml` at every run) |
| The list of experiments (run folder ↔ arguments) | `models/run_experiments.sh` |
| Validation checks and their output | `models/validate/check.py`, `results/vectoradd_validation/VALIDATION.md` |
| Simulator changes, as patches against upstream | `simulator/patches/` |
| Simulator source (modified) | `simulator/accel-sim-framework/gpu-simulator/gpgpu-sim/src/gpgpu-sim/` (`hbf_*` files, `l2cache.cc`, `ramulator_dram.*`, `dram_interface.h`) |

Conventions that hold everywhere:
- **Run folder name** = `<C>__<workload>[__tR<µs>][__lhb<MiB>][__sa<n>][__slots<n>]`; a missing
  tag means the default: tR 15 µs, LHB 16 MiB (C4 only), 512 sub-arrays, the model's own slots.
- **C4 always has its LHB** (it is part of H3); C1–C3 never have one. The LHB size is fixed
  (`--lhb-mib`, default 16) and does not change with tR. It is filled half at a time.
- **Time** = cycles / 1410 MHz (core clock). **vs C1** = cycles / C1 cycles of the same workload.
- **Numbers are read** from the last statistics block of `run.log` (or `run_stats.log`) by
  `models/validate/summarize.py`; never from intermediate kernels.
- **Data placement:** all 310 weight tensors are at 0x4000000000 (256 GiB) and up in the trace,
  which is the HBF window; KV cache and activations stay at their original (HBM) addresses. This
  placement comes with HBF-Sim's Qwen3 trace; `tools/remap_ranges.py` does it for vectorAdd.
- `runs/` (your own runs) is ignored by git; `results/` holds the shipped copies.
- `workloads/` must stay in place while runs are active: the simulator reads each kernel's trace
  when the kernel starts. `models/run.sh` refuses to start if a trace file is missing and marks a
  run that completed fewer kernels than listed as failed (`rc=4`).

## Configuration used

| Part | Setting | Source |
|---|---|---|
| GPU | 8 SMs at 1410 MHz, L1 32 KB, L2 8 MB (32 slices), 8 memory partitions, kernel launch 5,000 cycles | HBF-Sim's Qwen3 config (`models/base/hbfsim_qwen3.config`) |
| GPU request slots | 257 per memory partition (C2 and C4 share them between HBM and flash; C3 has 257 for HBM plus its own 257 for flash, set with `-gpgpu_hbf_credits 257`) | HBF-Sim's value (`common.config`) |
| HBM | HBM2E, 8 channels × 128 bit × 3,024 Mb/s = 387 GB/s, CL/RCD/RP 22, RC 72; front end 134.75 ns | Ramulator 2 (`models/memory/hbm2e_slice8.py`) |
| HBF | 1 stack, 512 GiB, 16 channels × 192 GB/s, 512 sub-arrays (all active), 4 KiB pages, 2 page buffers per sub-array, 4,096 admission entries; tR 15 µs, tPROG 200 µs | HBF-Sim (timings set in ns, `common.config`) |
| Flash front end | 134.75 ns for C2, C3, C4 (same as an HBM request) | `C*/config.overrides` |
| C4 link GPU ↔ HBM base die | 48.384 GB/s per partition, shared by HBM and flash data | H3 (BW1 = BW2) |
| C4 base die | router, queues of 64, D2D hop 10 ns per NAND operation | `C4_h3_hbf_behind_hbm/config.overrides` |
| C4 LHB | 16 MiB = 4,096 pages, filled 2,048 pages at a time, hit 33 ns | H3's 40 MB per 1 TB/s, scaled to 387 GB/s |

## Experiments

All are listed, with their exact arguments, in `models/run_experiments.sh`.

| Experiment | Workload | Varied | Result folder |
|---|---|---|---|
| Main comparison | full token | C1–C4 | `results/qwen3_full/C?__qwen3_full` |
| LHB size, full token | full token | C4 LHB 10 / 16 / 40 / 200 MiB | `results/qwen3_full/C4__qwen3_full*` |
| vectorAdd | vectorAdd | C1–C4 | `results/vectoradd/` |
| Flash read time | layer 13 | tR 3 / 5 / 10 / 15 / 20 µs, C1–C4 | `results/qwen3_layer13/*__tR*` |
| LHB size × tR | layer 13 | C4, LHB 2–200 MiB × tR 3–20 µs | `results/qwen3_layer13/C4__*` |
| Flash parallelism | layer 13 | 256 / 512 / 1,024 sub-arrays, C2–C4 | `results/qwen3_layer13/*__sa*` |
| Request slots | layer 13 | C2 with 4,096 slots, C3 with 257 | `results/qwen3_layer13/*__slots*` |
| C3 with 257 slots | vectorAdd, layer 13 | tR 3 / 5 / 10 / 20 µs, 256 / 1,024 sub-arrays | `results/*/C3__*__slots257` |
| C3 full token, 257 slots | projected | from the layer runs | `tools/project_c3_full.py` |
| 2 GiB of HBM | layer 13 | C1 (does not fit, rc=5), C2, C3 (257 slots), C4 | `results/hbm2g/` |
| Validation | vectorAdd | 23 request-level runs, 59 checks | `results/vectoradd_validation/` |

---

## Repository layout

```
.
├── README.md                this file
├── requirements.txt         Python packages (Python >= 3.10)
├── setup/                   install_ubuntu.sh (native dependencies), accelsim.def (Apptainer image)
├── simulator/
│   ├── build.sh             builds Ramulator 2, then the simulator
│   ├── run_sim.sh           runs the simulator (natively or in the container)
│   ├── accel-sim-framework/ Accel-Sim + GPGPU-Sim with the Ramulator bridge, HBF-Sim's flash
│   │                        device, the attach logic for C2/C3/C4 and the H3 base die + LHB
│   ├── ramulator2/          Ramulator 2 + GPGPU-Sim plugins (front end, FR-FCFS, mapper, counter)
│   └── patches/             the same changes as patches against the upstream commits
├── models/
│   ├── base/                HBF-Sim's qwen3.config (verbatim) + common.config (shared changes)
│   ├── memory/              Ramulator HBM2E device
│   ├── C1_hbm_only/ C2_hbf_dram/ C3_hbf_hbm_direct/ C4_h3_hbf_behind_hbm/   config.overrides
│   ├── run.sh               run one workload on one model
│   ├── run_experiments.sh   every experiment of the study, with a job limit
│   ├── status.sh            state of the runs in runs/
│   ├── compare.py           table / CSV of finished runs
│   └── validate/            run_validation.sh, check.py, summarize.py
├── workloads/
│   ├── qwen3_1p7b/trace/    HBF-Sim's Qwen3-1.7B trace (1,819 kernels), kernel lists, LHB order files
│   └── vectoradd/           vectorAdd traces (original, A and B in HBF, write tests)
├── tools/                   trace remapping, LHB order generator, run packaging
├── results/                 shipped results (see results/README.md)
└── references/              literature notes, HBF-Sim notes, the earlier first study
```

## Reproduce every result on another PC

Every run in `results/` has a command in `models/run_experiments.sh`; `all` runs all 82 of them
plus the validation runs. Finished runs are skipped, so the script can be stopped and restarted.

**Recommended route: the Apptainer container.** It is the tested route: a clean clone built in a
container made from `setup/accelsim.def` gives exactly the cycle counts in `results/`. The host then
needs only Apptainer, git and Python ≥ 3.10 (standard library only, no pip packages).

```bash
# 0. once per machine: Apptainer (Ubuntu; other systems: https://apptainer.org/docs/admin/main/installation.html)
sudo apt-get update && sudo apt-get install -y software-properties-common git python3
sudo add-apt-repository -y ppa:apptainer/ppa && sudo apt-get update && sudo apt-get install -y apptainer

# 1. code, container (downloads ~4 GB from Docker Hub, 10-20 min) and build (10-15 min)
git clone https://github.com/lakshay18bansal/gpu-hbf-attachment-study.git   # on a network error, run it again
cd gpu-hbf-attachment-study
apptainer build --fakeroot accelsim.sif setup/accelsim.def   # if --fakeroot is refused: sudo apptainer build accelsim.sif setup/accelsim.def
export HBF_CONTAINER=$PWD/accelsim.sif                      # needed in every new terminal
simulator/build.sh                                          # ends with "build OK"

# 2. quick check (about 5 min): must print "cycles 85,434" and "cycles 120,403",
#    the values in results/vectoradd/C1__vectoradd and C4__vectoradd
models/run.sh C1 vectoradd --force && head -2 runs/C1__vectoradd/summary.txt
models/run.sh C4 vectoradd --force && head -2 runs/C4__vectoradd/summary.txt

# 3. every experiment. Runs go to runs/, progress to runs/experiments.log. Set --jobs to the
#    number of CPU cores (each run needs one core and 0.5 GB of RAM). nohup keeps it running
#    after the terminal is closed.
nohup models/run_experiments.sh --jobs 8 all > experiments.out 2>&1 &
tail -F runs/experiments.log                                # Ctrl-C stops watching, not the runs

#    `all` takes about 110 core-hours; the longest single run (C2 full token) takes 21 h.
#    The same runs one group at a time:
#      models/run_experiments.sh --jobs 8 main        full token C1-C4, LHB 10/40/200 MiB, vectorAdd C1-C4
#      models/run_experiments.sh --jobs 8 layer       tR, LHB x tR, sub-array and slot sweeps on layer 13
#      models/run_experiments.sh --jobs 8 c3_257      C3 with 257 flash slots: vectorAdd, layer 13 and sweeps
#      models/run_experiments.sh --jobs 8 hbm2g       2 GiB of HBM (C1 does not fit; C2, C3, C4 with HBF)
#      models/run_experiments.sh --jobs 8 validation  23 runs + 59 checks -> runs/validation/VALIDATION.md (3 h)

# 4. when runs/experiments.log ends with "all done (all)": tables to compare with results/
models/status.sh                                            # every run should be "done"
models/compare.py "" --csv > my_summary.csv                 # compare with results/summary.csv
python3 tools/project_c3_full.py --dir runs                 # C3 full token with 257 slots: 270.89 ms
```

Notes:
- **Native build instead of the container** (Ubuntu 24.04 or 22.04, needs sudo): run
  `setup/install_ubuntu.sh --cuda` (apt packages, the CUDA 12.8 toolkit and a `.venv`), then
  `source .venv/bin/activate`, then steps 1–4 above without the `apptainer build` and
  `export HBF_CONTAINER` lines. The container route is the one checked against `results/`; a
  different compiler version can in principle change cycle counts slightly.
- The simulator is deterministic: the same build and configuration give the same cycle counts.
- `models/run_experiments.sh extra` runs two more full-token runs that `results/` does not need
  (about a day each): C3 with 257 slots, and C4 with 2 GiB of HBM.
- A run folder that already exists is not overwritten (add `--force` to `models/run.sh`);
  `run_experiments.sh` skips finished runs and restarts unfinished ones.

## Requirements

- **Hardware:** any x86-64 Linux machine (WSL2 works). No GPU is needed: the simulator replays traces.
- **Disk:** about 15 GB free: 5.3 GB for the container image, 0.5 GB for the repository and build,
  about 5 GB for all runs (a full-token run keeps up to 0.6 GB of logs).
- **Memory and cores:** 0.3–0.5 GB of RAM and one core per simulation running at the same time.
- **Software**, one of:
  - **Container (recommended):** Apptainer ≥ 1.1, git, Python ≥ 3.10 on the host (standard library only).
  - **Native:** Ubuntu 24.04 or 22.04, g++ ≥ 12 (installed on 22.04 by the script), cmake ≥ 3.17, make, bison, flex, zlib,
    libzstd-dev, xutils-dev, Python ≥ 3.10 with headers, CUDA toolkit 11.x or 12.x (only to compile).
    `setup/install_ubuntu.sh` installs all of them.

**Run times** (one core each): vectorAdd 2–30 min; layer 13: C1 10 min, C2 1 h, C3 30–60 min, C4 12 min;
full token: C1 5 h, C2 21 h, C3 10 h, C4 7–9 h.

## Install and build

```bash
git clone https://github.com/lakshay18bansal/gpu-hbf-attachment-study.git
cd gpu-hbf-attachment-study

# Option A: container (recommended; the host needs Apptainer, git and Python >= 3.10)
apptainer build --fakeroot accelsim.sif setup/accelsim.def   # or: sudo apptainer build accelsim.sif setup/accelsim.def
export HBF_CONTAINER=$PWD/accelsim.sif                      # in every new terminal

# Option B: native (Ubuntu 24.04 or 22.04)
setup/install_ubuntu.sh --cuda      # apt packages + CUDA toolkit + .venv (drop --cuda if CUDA is installed)
source .venv/bin/activate

simulator/build.sh                  # 10–15 min; ends with "build OK"
```
Rebuild after moving the repository: the binary finds Ramulator through an absolute path.

## Run

```bash
models/run.sh C1 vectoradd                         # quick test
models/run.sh C4 qwen3_layer13                     # one decoder layer on H3 (16 MiB LHB)
models/run.sh C3 qwen3_layer13 --tR-us 5           # another flash read time
models/run.sh C4 qwen3_layer13 --lhb-mib 40        # another LHB size
models/run.sh C2 qwen3_layer13 --subarrays 1024    # more flash parallelism
models/run.sh C2 qwen3_full                        # the full token (hours)

models/run_experiments.sh --jobs 4 all             # every experiment (skips finished runs)
models/validate/run_validation.sh --jobs 4         # validation runs + checks (writes VALIDATION.md)

models/status.sh qwen3_full                        # running / done / failed
models/compare.py qwen3_full                       # table of your runs
```

`models/run.sh <C1|C2|C3|C4> <workload> [options] [-- extra simulator options]`

| Option | Meaning |
|---|---|
| workload | `vectoradd`, `vectoradd_nohbf`, `qwen3_full`, `qwen3_layer13`, `qwen3_prologue`, `qwen3_tail`, `qwen3_layer:N`, `qwen3_kernel:ID`, or a path to a `kernelslist.g` |
| `--tR-us X` | NAND page read time in µs (default 15) |
| `--lhb-mib N` | C4 only: LHB size in MiB (default 16) |
| `--subarrays N` | flash sub-arrays working in parallel (default 512; a multiple of 16) |
| `--hbm-gib N` | HBM capacity: 16 (default), 4 or 2 GiB, same timings; a run whose data does not fit stops with rc=5 (checked against `workloads/*/footprint.json`) |
| `--out DIR`, `--force` | run folder; overwrite it |
| `--timeout SEC`, `--dry-run` | limit the run; only write the configuration |
| `-- -opt val ...` | any GPGPU-Sim/HBF option, applied last (e.g. `-- -gpgpu_dram_max_outstanding 4096`) |

| Variable | Meaning |
|---|---|
| `HBF_CONTAINER` | Apptainer image; build and runs use it when set |
| `HBF_RUNS` | where runs go (default `runs/`) |
| `CUDA_INSTALL_PATH` | CUDA toolkit for the native build (default `/usr/local/cuda`) |

Each run folder holds `run.log`, `rc`, `summary.txt`, `run_meta.json`, `gpgpusim.config`,
`memory.yaml` and `time.txt`. `python3 tools/package_run.py --log-xz runs/<run> -o <dir>` makes the
shareable copy used in `results/`.

## Limitations

- An 8-SM GPU slice (HBF-Sim's Qwen3 setup): its weight demand (~118 GB/s) is below the flash
  array's 140 GB/s, which is why C4 reaches HBM speed. A full-size GPU would need more flash bandwidth.
- tR is an assumption (no HBF silicon data); the sweep covers 3–20 µs.
- The LHB is given the order of weight reads from the trace (H3's assumption), and is modelled as an
  SRAM with a fixed 33 ns hit; C4 values below 1.00× come from this.
- One token, batch 1, 29-token context; energy is not modelled.
- The full-token time of C3 with 257 slots is projected from one decoder layer (see above).

## Provenance, licenses and citation

| Component | Upstream | License |
|---|---|---|
| Accel-Sim framework | github.com/accel-sim/accel-sim-framework (dev, `d930ad6`) | BSD-2-Clause (`simulator/accel-sim-framework/LICENSE`) |
| GPGPU-Sim | github.com/accel-sim/gpgpu-sim_distribution (`91880c53`) + the commits in `simulator/patches/gpgpu-sim/` | BSD-style (`.../gpgpu-sim/COPYRIGHT`) |
| pybind11 (Accel-Sim dependency) | github.com/pybind/pybind11 (`3beb376`) | BSD-3-Clause |
| Ramulator 2 | github.com/CMU-SAFARI/ramulator2 (`c6c7a5d`) + GPGPU-Sim plugins (`simulator/patches/ramulator2-gpgpusim.patch`) | MIT (`simulator/ramulator2/LICENSE`) |
| HBF-Sim (flash device, `hbf_*` files) | github.com/jager197/accel-sim-hbf, arXiv 2609.29246 | BSD-2-Clause |
| Qwen3-1.7B trace | HBF-Sim's artifact (`artifact/inputs/qwen3`) | model: Apache-2.0 |

If you use this work, please cite HBF-Sim (Li et al., arXiv 2609.29246), H3 (Ha et al., IEEE CAL
2026), Accel-Sim (Khairy et al., ISCA 2020) and Ramulator 2 (Luo et al., IEEE CAL 2023).
