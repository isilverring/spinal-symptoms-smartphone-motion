# Computational methods and data

Supplementary material for **Classifying Chronic Spinal Symptoms and Predicting Next-Day Smartphone Motion Proxies Using Public Survey and Digital Phenotyping Data**.

Version 1.0.0. Repository: https://github.com/isilverring/spinal-symptoms-smartphone-motion

The versioned research artifact includes the original public inputs and all
processed analysis files: https://github.com/isilverring/spinal-symptoms-smartphone-motion/releases/tag/v1.0.0.

## Environment

The recorded environment is Python 3.12.14. Dependency versions are listed
in `requirements.txt`; estimator configurations are recorded in
`model_configurations.json`. The Windows launcher creates an isolated
environment beside the complete package and installs the pinned dependencies.
Its `-PythonExecutable` argument identifies the Python executable, and
`-Compile` includes the PDF builds. pdfLaTeX is required only for compilation.

Windows execution from the complete package directory:

```powershell
./run_reproduction.ps1 -PythonExecutable python -Compile
```

Linux or macOS execution from the reproducibility directory:

```text
python3.12 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
../.venv/bin/python run_all.py
```

The numerical workflow is independent of TeX. With the pinned environment
already available, its entry point is `python run_all.py`.

## Source data

The original survey XPT files are in `nhanes_original`. The complete package
also contains `../reproduction_data/beiwe_2022_raw.zip`. The computational supplement
contains processed analysis inputs and conversion code. The original sensing
archive is included in the full research artifact and is available as `data.zip`
from https://doi.org/10.5281/zenodo.6471045. The download utility retrieves the
original archive from Zenodo and checks its size and SHA-256 identity:

```text
python fetch_data.py
```

Execution with an external sensing archive:

```text
python run_all.py --beiwe-archive ../data.zip
```

The numerical workflow operates offline once the dependencies and source
data are available.

## Analysis modules

| Module | Function |
| --- | --- |
| `run_all.py` | Workflow orchestration |
| `reconstruct_sensing.py` | Conversion of raw accelerometer records to hourly motion summaries |
| `nhanes_analysis.py` | Survey outcome construction, preprocessing, model fitting and sensitivity analyses |
| `sensing_aggregates.py` | Daily aggregation and prior-record feature construction |
| `sensing_analysis.py` | Participant-disjoint next-day motion-proxy analyses |
| `validate_results.py` | Independent checks of inputs, split membership, targets and performance measures |
| `make_figures.py` | ROC and calibration figures from saved predictions |
| `build_submission.py` | Manuscript table verification, figure synchronization and PDF compilation |

## Outputs and validation

`sensing_input` contains the hourly table and conversion manifest.
`nhanes_results` and `sensing_results` contain processed data, split
assignments, predictions and performance measures. Numerical validation results are
recorded in `validation_results.json`. `SHA256SUMS.txt` contains file-integrity
checksums.

Subsequent execution replaces generated outputs while retaining the raw
inputs and manuscript sources. Thread counts are fixed at four. Random
seeds and model settings are recorded in the code and configuration file.

The raw release contains 902 accelerometer files and 15,055,367 finite
samples. The coverage and date criteria yield 880 hourly summaries and
47 participant-days. Eligible hours contain at least 50 samples in five
distinct minute bins. Eighteen hourly records are excluded for insufficient
coverage and four for dates outside the study period.

Validation includes participant separation, training-derived target
cutoffs, performance measures recalculated from saved predictions and
an hourly motion summary reconstructed independently from raw samples.

## Manuscript compilation

Manuscript compilation is optional and requires the companion LaTeX sources.
The `--source` argument specifies their directory, and `--compile` includes
the PDF build. The code-and-data research artifact contains the numerical
workflow; the manuscript sources are distributed separately.
Compilation diagnostics and workflow execution summaries are written to a
`build` directory beside the package. The computational supplement and
manuscript sources are distributed as separate archives.

## Measurement definitions

The survey outcomes represent historical spinal pain, aching or stiffness.
The sensing outcomes represent relative categories of phone quiescence,
rather than validated sleep or sedentary measurements. Source variables,
aggregation rules and target definitions are specified in
`VARIABLE_MAPPING.md`; attribution and reuse terms are in
`DATA_ATTRIBUTION.md`.

## Software and data licences

The study software is distributed under Apache License 2.0 (`LICENSE`).
NHANES and Beiwe data retain their source terms, recorded in
`DATA_ATTRIBUTION.md`. Software citation metadata are in `CITATION.cff`.
