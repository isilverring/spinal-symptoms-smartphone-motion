# Spinal symptoms and smartphone motion

Computational supplement for *Classifying Chronic Spinal Symptoms and Predicting
Next-Day Smartphone Motion Proxies Using Public Survey and Digital Phenotyping
Data* by Mohammad Alkandari and Abdulwahab Almusailem, Kuwait University.

Version 1.0.0.

## Data and analyses

The survey analysis classifies historical chronic spinal symptoms in NHANES
2009-2010. The sensing analysis predicts relative next-day phone-motion
categories in the 2022 Sample Beiwe Dataset. The datasets are analyzed
independently. Phone-motion targets are exploratory measures without clinical
validation as sleep or sedentary outcomes.

| Path | Contents |
| --- | --- |
| `reproducibility/nhanes_original` | Original NHANES XPT inputs |
| `reproducibility/nhanes_results` | Survey data, split assignments, predictions and results |
| `reproducibility/sensing_input` | Hourly accelerometer summaries and conversion metadata |
| `reproducibility/sensing_results` | Daily features, predictions and results |
| `reproducibility/*.py` | Data conversion, model fitting, figures and numerical validation |
| `reproducibility/requirements.txt` | Pinned Python dependencies |
| `reproduction_data` | Original Beiwe archive in the full research artifact |

The [version 1.0.0 release](https://github.com/isilverring/spinal-symptoms-smartphone-motion/releases/tag/v1.0.0) includes
[`IEEE_TC_Research_Artifact_v1.0.0.zip`](https://github.com/isilverring/spinal-symptoms-smartphone-motion/releases/download/v1.0.0/IEEE_TC_Research_Artifact_v1.0.0.zip),
which contains the code, processed data and original public inputs. The source
repository contains the survey inputs and processed sensing data; the larger
original sensing archive is distributed in the release asset.

## Reproduction

The recorded environment is Python 3.12.14. From the repository or extracted
artifact directory, after creation of a Python virtual environment:

```text
python -m pip install -r reproducibility/requirements.txt
python reproducibility/fetch_data.py
python reproducibility/run_all.py
```

`fetch_data.py` verifies an archive already present in the research artifact;
otherwise it downloads the original public archive from Zenodo. Numerical
reproduction is independent of LaTeX. The optional manuscript-compilation
utility requires the separately distributed manuscript sources.

Validation of archived inputs, predictions and results:

```text
python reproducibility/validate_results.py
```

The methods, variable definitions and source terms are in
[`reproducibility/README.md`](reproducibility/README.md),
[`VARIABLE_MAPPING.md`](reproducibility/VARIABLE_MAPPING.md) and
[`DATA_ATTRIBUTION.md`](reproducibility/DATA_ATTRIBUTION.md).

## Citation and licensing

`CITATION.cff` contains the software citation. The study software is distributed
under Apache License 2.0. NHANES public-use data and the CC BY 4.0 Beiwe release
retain their source terms. Data attribution does not imply endorsement by the
source creators.
