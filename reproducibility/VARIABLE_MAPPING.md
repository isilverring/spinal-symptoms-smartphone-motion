# Variable definitions

## NHANES 2009-2010

The four XPT files are merged one-to-one by `SEQN` and restricted to ages 20-69. Questionnaire routing distinguishes structural skips from unresolved responses. Six unresolved primary outcomes are excluded; they are listed in `nhanes_results/run_manifest.json`.

| Analysis variable | Source or definition |
| --- | --- |
| `y` | At least one spinal site with a qualifying 3-month symptom history, from ARQ024A-D and ARQ010/ARQ020 routing |
| `y_alt` | At least two qualifying sites; one further unresolved record excluded |
| `age` | RIDAGEYR |
| `sex` | RIAGENDR: 1 male, 2 female; modeled categorically |
| `bmi` | BMXBMI |
| `poverty_ratio` | INDFMPIR |
| `sitting_minutes` | PAD680; 7777 and 9999 unavailable, 7 retained as a valid number of minutes |
| `vigorous_work` | PAQ605 |
| `moderate_work` | PAQ620 |
| `walk_bicycle` | PAQ635 |
| `vigorous_recreation` | PAQ650 |
| `moderate_recreation` | PAQ665 |
| `survey_weight` | WTMEC2YR; used only in the weighted sensitivity |
| `age_group` | 20-39, 40-54, 55-69; reporting only |

Activity answers are mapped from 1/2 to 1/0; unavailable answers remain missing. Numeric imputation, scaling and categorical encoding are fitted on training records separately for each candidate model.

## Sensing

Hourly acceleration magnitude is `sqrt(x*x+y*y+z*z)`. `movement_index` is its population standard deviation divided by its mean; `quiet_proxy` is `1/(1+movement_index)`. Eligible hours contain at least 50 finite samples and five recorded minute bins. Local aggregation uses America/New_York, UTC-04 during 21-28 March 2022.

`event_count` counts eligible hourly summaries, not raw accelerometer samples. `activity_mean`, `activity_std` and `activity_max` summarize the hourly movement index; standard deviation uses ddof=0. The other current predictors are observed night-hour count, recorded-minute count, raw sample count and weekend status. The run manifest lists the model predictors; daily exports also include descriptive coverage and acquisition variables.

Night quiescence is the mean hourly quiet proxy in local hours 22-04, requiring two observed hours. These hours are grouped within each local calendar date, rather than as a continuous overnight interval. Day quiescence uses hours 05-21, requiring four observed hours. Each target refers to the following consecutive calendar day. Low night quiescence uses the training 25th percentile; high day quiescence uses the training 75th percentile. Missing future observations are excluded.

Predictors add three previous observed-record lags and a mean over three previous observed records for eight current summaries and the two quiescence proxies. Gaps may exist in the lookback. Direct current quiescence columns, future outcomes, identifiers and dates are excluded. Forty windows per task are split by participant into 21 training, seven validation and 12 test windows. These proxies are not validated health outcomes.
