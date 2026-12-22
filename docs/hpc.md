# HPC (Swinburne NT / OzSTAR)

The `hpc/` directory of the repository has Apptainer and Slurm templates for Swinburne's Ngarrgu Tindebeek cluster: a root-mapped Apptainer definition (`hpc/virgil_halophot.def`) and its build script (`hpc/build_halo_sif.sbatch`), and CPU and A100 survey scripts (`hpc/halophot_survey_cpu.sbatch`, `hpc/halophot_survey_gpu.sbatch`). Compute nodes have no internet access, so catalogue queries need `--offline` with a pre-cached table, and the cache must not be under `/fred/` (the CLI refuses this by default; see `--strict-hpc` in [Command line](cli.md)).

1. **Build the single-file `halo.sif` container on `trevor`** (internet access required):

    ```bash
    mkdir -p "$SCRATCH/logs"
    sbatch hpc/build_halo_sif.sbatch
    ```

    To build from branches rather than tags:

    ```bash
    MUNDEY_REF=dev TESSBKGD_REF=dev HALOPHOT_REF=dev sbatch hpc/build_halo_sif.sbatch
    ```

2. **Run CPU array or A100 GPU survey jobs on `tooarrana`:**

    ```bash
    mkdir -p "$SCRATCH/logs"
    sbatch hpc/halophot_survey_cpu.sbatch
    sbatch hpc/halophot_survey_gpu.sbatch
    ```

    For the full three-package pass (`mundey`, then `tessbkgd`, then `halophot`) after the `mundey prefetch` stage:

    ```bash
    sbatch --export=ALL,PIPELINE_MODE=full_e2e hpc/halophot_survey_cpu.sbatch
    sbatch --export=ALL,PIPELINE_MODE=full_e2e hpc/halophot_survey_gpu.sbatch
    ```

## One extraction per process

Run one extraction per process or per array task.

Use Python 3.12 or newer. Python 3.11 also works. It gets an older JAX, which can hang on a machine with 2 or 3 cores; `halophot` sets an XLA option when it is imported to prevent this. So import `halophot` before your script runs any JAX computation.
