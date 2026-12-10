# HE–FSS Boundary Experiments

A Windows x64 research implementation of a secure computation boundary combining CKKS affine computation, finite-precision conversion, integer ReLU, secure carry computation, and ciphertext return.

The repository includes:

- DCF and bidirectional OT for integer ReLU, with SCI integer ReLU as a comparison backend.
- Baseline, circuit-optimized, and native-optimized finite-boundary implementations.
- Authenticated channel establishment and random OT initialization piggybacking experiments.
- Demonstrations of preprocessing-party eavesdropping, record protection, and fractional residuals.
- A pre-extracted YOLOv8s first-layer Conv+BN workload, correctness tests, and statistical analysis tools.

The implemented scope is a single affine–ReLU boundary. Full-network encrypted YOLO inference and a uniform numerical or compositional security proof are outside this scope. The sample contains 4,096 outputs, each corresponding to a 27-term dot product. The original model retains SiLU; ReLU is evaluated separately at the selected boundary.

## Requirements

- Windows x64 and a CPU supporting AVX2, AES, and PCLMUL.
- Python **3.10 x64**.
- Rust **1.98.1** with the `x86_64-pc-windows-msvc` target.

The build scripts download pinned MSVC 14.44, Windows SDK, Clang 20.1.8, OpenSSL 3.0.16, and upstream dependencies using fixed URLs and SHA-256 checksums. Tools are stored outside the repository without a system-wide installation.

## Installation and build

Run these commands in PowerShell from the repository root. Python 3.10 must be available as `python`; alternatively, pass its absolute path to `-Python`.

```powershell
# Choose a dependency directory outside the repository.
$env:HEFSS_HOME = 'E:/he-fss-deps'

./scripts/install.ps1 -Python python -Build -Plot

# rustc and cargo must be on PATH, or under HEFSS_HOME/tools/rust/bin.
./scripts/build.ps1
./run.ps1 check
```

Replace `E:/he-fss-deps` with a suitable location on your computer. Set `HEFSS_HOME` again when opening a new PowerShell session.

If unset, `HEFSS_HOME` defaults to a sibling directory named `<repository-directory-name>-local`. It contains `venv`, `tools`, `sources`, `stage`, `cargo`, `build`, `native`, `downloads`, and `outputs`. Set `HEFSS_OUTPUT_DIR` to override the output location separately.

If using rustup, install and select the required toolchain from the repository root:

```powershell
rustup toolchain install 1.98.1-x86_64-pc-windows-msvc --profile minimal
rustup override set 1.98.1-x86_64-pc-windows-msvc
```

`./scripts/build.ps1 -Offline` skips native source and tool archive downloads. Cargo may still need network access if the locked crates are not cached.

| Dependency file | Purpose |
|---|---|
| `requirements.txt` | Core experiments |
| `requirements-dev.txt` | Core dependencies and tests |
| `requirements-build.txt` | Native build tools |
| `requirements-plot.txt` | Plotting |
| `requirements-extract.txt` | Optional model-based workload extraction |

**Core experiments use the included sample without installing PyTorch or Ultralytics.**

## Experiments

```powershell
# Tests, native backend checks, and both activation paths at both RTT settings.
./run.ps1 check

# One run per activation path and RTT condition: local and simulated 80 ms.
./run.ps1 real --check-only

# Five warm-ups and 20 measured runs per condition.
# Includes complete-boundary and embedded-ReLU statistics.
./run.ps1 real

# Small checks for three boundary variants and two carry-return variants.
./run.ps1 synthetic --smoke

# Full controlled implementation ablation.
./run.ps1 synthetic

# Standalone DCF/OT and SCI integer ReLU.
./run.ps1 relu --smoke

# Channel establishment and random OT initialization piggybacking.
./run.ps1 channel --smoke

# Eavesdropping and fractional-residual demonstrations.
./run.ps1 demos --smoke

# Exact numerical margins with separate protocol-output checks.
./run.ps1 good-event --check-only
```

Omit `--smoke` from `relu`, `channel`, or `demos` to run their repeated experiment configurations.

Generate statistics and plots from an experiment output directory:

```powershell
./run.ps1 stats --input 'E:/runs/experiment' --plot

# Use --functional for small functional-check batches.
./run.ps1 stats --input 'E:/runs/smoke-check' --functional --plot
```

Performance summaries use means and sample standard deviations. Functional-check batches establish execution and correctness for the tested cases and are not sufficient for performance conclusions.

### Outputs and resuming

Outputs default to `HEFSS_HOME/outputs`. Use `--output` to select a new directory:

```powershell
./run.ps1 real --check-only --output 'E:/runs/real-check'
```

The `check` command and real-workload batches support resuming interrupted runs. Repeat the same command and options with `--resume`:

```powershell
./run.ps1 real --check-only --output 'E:/runs/real-check' --resume
```

Progress is saved after each check. Failed records are retained and are not silently rerun. Use a new output directory after changing source code, configuration, or native DLLs.

## Workload and numerical conventions

The sample and its provenance metadata are stored at:

```text
results/workloads/yolov8s_bus_model0_f12_verified.npz
results/workloads/yolov8s_bus_model0_f12_verified.json
```

Experiment settings are in `configs/experiment.json`. The finite cosine table is in `configs/finite_cosine_p40.npy`.

The validated configuration uses a 32-bit integer ring, 12 fractional bits, and rounding to nearest with half-integer ties away from zero. Synthetic experiments use input scale `2^30` and rounding shift `58`. The real workload uses input scale `2^44`, conversion-input scale `2^38`, and rounding shift `66`. Finite decoding uses `p = 40`.

Changing configuration fields alone does not establish support for another numerical regime.

### Optional extraction

Install the extraction dependencies and provide a checkpoint and image:

```powershell
./scripts/install.ps1 -Python python -Extract
./run.ps1 extract --weights 'E:/models/yolov8s.pt' --image 'E:/images/bus.jpg' --output 'E:/runs/new-workload.npz'

# Optional Conv+BN and patch-mapping test.
& "$env:HEFSS_HOME/venv/Scripts/python.exe" -B -m pytest tests/optional/test_yolo_torch.py -q
```

Extraction performs CPU inference, folds BN into copied convolution parameters, and constructs fixed-point references. It does not train a model. Checkpoint and image hashes are recorded. See `THIRD_PARTY.md` for the provenance limitations of the included sample.

## Measurement conventions

Online timing starts when the client uploads the input ciphertexts and ends when the server finishes serializing the returned ciphertext in memory. Identity registration, initial input encryption, preprocessing, disk writes, and independent output validation are outside this interval.

Communication counts actual application frames once, including framing, authentication fields, nonces, and tags. TCP/IP headers are excluded.

A delay proxy schedules each received frame for forwarding after the configured one-way delay and preserves order within each direction. Dependency batches are derived from communication traces.

## Validation and known limitations

The `check` command exercises actual DCF, random OT, SCI, and garbled-circuit backends. It covers implementation variants, rounding and carry behavior, authenticated channels, both real-workload activation paths, and strict integer-reference checks. Results include per-step status, source and DLL hashes, and runtime loading paths.

The recorded Windows x64 validation dated **2026-11-04** passed 34 core tests, one optional convolution test, and 21 public-entry-point and recovery checks. Re-extraction reproduced 20 numerical and layout arrays exactly. See `VALIDATION.json` for the historical validation summary. The full formal performance matrix was not rerun in that validation.

A historical run reported all three numerical good-event predicates as true while its conversion outputs were incorrect. The root cause remains unresolved. Numerical-margin observations therefore require independent protocol-output validation. The `check`, `real`, and `good-event` entry points retain these output checks. A regression test is included in `tests/test_migration.py`.

The SCI adapter does not expose independent sign shares, so that check is marked unavailable. Conversion, ReLU, carry, and ciphertext-return checks remain part of the acceptance criteria.

Historical paper measurements are not bundled in this repository. Newly generated measurements must be identified by their own configuration and run provenance.

## Repository layout

```text
configs/             Experiment settings and pinned dependency sources
licenses/            Third-party license texts
results/workloads/   Pre-extracted workload and provenance
scripts/             Installation, native builds, extraction, and audits
src/                 Python orchestration and native C++/Rust adapters
tests/               Core regression tests and optional extraction tests
run.ps1              Experiment entry point
```

## Storage and licensing

Source files and the sample occupy approximately **1.75 MiB**, including a **1.21 MiB** workload archive. Environments, compilers, model checkpoints, and build artifacts are stored separately.

The external environment measured during the November 2026 validation occupied approximately **4.52 GiB** in logical file sizes, including optional CPU extraction packages and all download and build caches. Actual usage depends on installed options and cached artifacts.

Project adaptations and the included YOLO-derived workload are distributed under **AGPL-3.0**. Upstream components retain their respective licenses. See `LICENSE`, `THIRD_PARTY.md`, and `licenses/`.
