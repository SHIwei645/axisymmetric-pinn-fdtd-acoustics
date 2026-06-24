# Axisymmetric PINN/FDTD Acoustics

Research code for axisymmetric ocean-acoustic propagation experiments, including:

- frequency-domain PINN forward modelling for shallow-water acoustics;
- cylindrical-coordinate FDTD benchmarks with elastic seabed and PML variants;
- GPU-oriented PyTorch/CUDA FDTD optimization experiments;
- PINN/FDTD comparison utilities;
- tau-p based Scholte-wave extraction and polarization analysis scripts.

The repository is an early research release. Most scripts are experiment drivers rather than a polished library. They are published to make the numerical workflow auditable and reusable.

## Repository Layout

```text
src/       Python experiment and comparison scripts
cuda/      CUDA kernel prototypes
matlab/    MATLAB scripts for FDTD, tau-p, and Scholte analysis
docs/      Research notes and method summaries
```

Large generated arrays, binary receiver records, `.mat` outputs, plots, papers, and manuscript drafts are intentionally excluded.

## Python Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

GPU experiments require a PyTorch build that matches the local CUDA runtime.

## Typical Entry Points

- `src/fwd_pinn_freq.py`: frequency-domain PINN forward modelling.
- `src/compare_pinn_fdtd.py`: compare PINN outputs against FDTD references.
- `src/fdtd_analytical_verification.py`: homogeneous-medium analytical check.
- `src/fdtd_v7_stage*.py`: PyTorch GPU optimization stages.
- `matlab/tau_p_scholte_polarization.m`: tau-p Scholte extraction and polarization workflow.

## Data Policy

This public release contains source code and method notes only. It does not include private measured data, large binary simulation outputs, downloaded papers, or unpublished manuscript files. Scripts that reference such files expect users to provide their own local inputs.

## License

MIT. See `LICENSE`.
