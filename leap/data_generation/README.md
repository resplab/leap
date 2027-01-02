# Data Generation

In this module, we generate the datasets used for the `LEAP` model. This only needs to be
run once, and in general, users may ignore this folder. It is mainly for developers to reference
and update if new data needs to be added.

## Antibiotic Data

The antibiotic prescription data is from the BC Ministry of Health and contains the total
number of courses of antibiotics dispensed to infants, stratified by year and sex, ranging from
2000 to 2018. This is a **private** dataset, so you will need to follow some extra steps to
obtain the data:

1. Obtain access to the GitHub repository: [leap-data](https://github.com/resplab/leap-data)
2. Download the data file:
   [bc_abx_dose_data.csv](https://github.com/resplab/leap-data/blob/main/bc_abx_dose_data.csv)
3. Save the file to: `leap/leap/original_data/private/bc_abx_dose_data.csv`

The data is formatted as follows:


| Column | Type | Description |
| --- | --- | --- |
| `n_abx` | `int` | the total number of courses of antibiotics prescribed in BC for infants for the given year and sex |
| `sex` | `str` | `"M"` or `"F"` |
| `year` | `int` | format `XXXX`, e.g `2000`, range `[2000, 2018]` |


### Generating Processed Data
To run the data processing for the antibiotic data, with data points taken every year:

```sh
cd LEAP
python3 leap/data_generation/antibiotic_data.py --time-delta P1Y
```

This will update the following data files:

1. `leap/processed_data/{time_delta_tag}/config.json`
2. `leap/processed_data/{time_delta_tag}/antibiotic_predictions.csv`

The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | --------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

### Processed Data

The output of the data generation for the `AntibioticExposure` module is a `.csv` file:

`antibiotic_predictions.csv`

Column |	Type | Description
-------- | ------- | ---------
`timepoint`	| `dt.datetime` | the date and time of the start of the time interval (e.g. `2020-01-01 00:00:00`)
`sex`	| `str` | one of `M` = male, `F` = female
`n_abx_μ` | `float` | the predicted number of antibiotics prescribed to infants at the given timepoint


## Birth Data

### Original Data

To obtain the population data for each year, we used two tables from `StatCan`:

#### 1. 1999 - 2021

For past years, we used 
[Table 17-10-00005-01 from StatCan](https://www150.statcan.gc.ca/t1/tbl1/en/cv.action?pid=1710000501).

The `*.csv` file can be downloaded from here:
[17100005-eng.zip](https://www150.statcan.gc.ca/n1/tbl/csv/17100005-eng.zip)

and is saved as:
`LEAP/leap/original_data/17100005.csv`

#### 2. 2021 - 2065:

For future years, we used
[Table 17-10-0057-01 from StatCan](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1710005701).

The `*.csv` file can be downloaded from here:
[17100057-eng.zip](https://www150.statcan.gc.ca/n1/tbl/csv/17100057-eng.zip).

and is saved as:
`LEAP/leap/original_data/17100057.csv`

### Generating Processed Data
To run the data processing for the population data, with data points taken every year:

```sh
cd LEAP
python leap/data_generation/birth_data.py --time-delta P1Y
```

This will update the following data files: 

1. `leap/processed_data/{time_delta_tag}/birth/birth_estimate.csv`
2. `leap/processed_data/{time_delta_tag}/birth/initial_population.csv`

The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | -------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

### Processed Data

The output of the data generation for the `Birth` module is two `.csv` files:

`birth_estimate.csv`

Column |	Type | Description
-------- | ------- | ---------
`timepoint`	| `dt.datetime` | the date and time of the start of the time interval (e.g. `2020-01-01 00:00:00`)
`province`	| `str` | 2-letter province or territory ID (e.g. `BC` = British Columbia, `AB` = Alberta, `CA` = Canada)
`N` | `int` | total number of births (both sexes) during the given time interval and in the given province
`prop_male` | `float` | proportion of births that are male
`projection_scenario` | `str` | ``past`` for historical data, or one of the projection scenario IDs for future data: <br><ul><li>`LG`: low-growth projection</li><li>`HG`: high-growth projection</li><li>`M1`: medium-growth 1 projection</li><li>`M2`: medium-growth 2 projection</li><li>`M3`: medium-growth 3 projection</li><li>`M4`: medium-growth 4 projection</li><li>`M5`: medium-growth 5 projection</li><li>`M6`: medium-growth 6 projection</li><li>`FA`: fast-aging projection</li><li>`SA`: slow-aging projection</li></ul>

`initial_population.csv`

Column |	Type | Description
-------- | ------- | ---------
`timepoint`	| `dt.datetime` | the date and time of the start of the time interval (e.g. `2020-01-01 00:00:00`)
`province`	| `str` | 2-letter province or territory ID (e.g. `BC` = British Columbia, `AB` = Alberta, `CA` = Canada)
`age` | `int` | age in years
`prop_male` | `float` | proportion of births that are male
`n_age` | `float` | number of people of the given age living in the given province during the given time interval
`n_birth` | `float` | number of births in the given province during the given time interval
`projection_scenario` | `str` | ``past`` for historical data, or one of the projection scenario IDs for future data: <br><ul><li>`LG`: low-growth projection</li><li>`HG`: high-growth projection</li><li>`M1`: medium-growth 1 projection</li><li>`M2`: medium-growth 2 projection</li><li>`M3`: medium-growth 3 projection</li><li>`M4`: medium-growth 4 projection</li><li>`M5`: medium-growth 5 projection</li><li>`M6`: medium-growth 6 projection</li><li>`FA`: fast-aging projection</li><li>`SA`: slow-aging projection</li></ul>

## Death Data

To obtain the mortality data for each year, we used one table from `StatCan`:

1. 1996 - 2021

For past years, we used
[Table 13-10-00837-01 from StatCan](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1310083701).

The `*.csv` file can be downloaded from here:
[13100837-eng.zip](https://www150.statcan.gc.ca/n1/tbl/csv/13100837-eng.zip).

and is saved as:
`LEAP/leap/original_data/13100837.csv`

2. 2021 - 2068

`StatCan` doesn't provide annual projections for death probabilities, but does provide a projection
for specific years (which we call calibration years). We use the `M3` projection scenario only.

We obtained this data from
the [Statistics Canada Population Projections Technical Report](https://www150.statcan.gc.ca/n1/pub/91-620-x/91-620-x2025001-eng.htm),
and saved it as three tables:

- `LEAP/leap/original_data/mortality_projections_table_3-1.csv`: mortality projection scenarios
- `LEAP/leap/original_data/mortality_projections_table_3-2.csv`: national projections
- `LEAP/leap/original_data/mortality_projections_table_5-2.csv`: provincial projections

The following equation can be used to obtain the probability of death in future time intervals:

```math
\sigma^{-1}(p(\text{sex}, \text{age}, \text{timepoint})) 
= \sigma^{-1}(p(\text{sex}, \text{age}, \text{timepoint}_0)) - e^{\beta(sex)(\text{timepoint} - \text{timepoint}_0) }
```

where $p(\text{sex}, \text{age}, \text{timepoint}_0)$ is the probability that a person of the
given sex and age will die in the final time interval of the collected (past) data (in our case, `2020`),
and $p(\text{sex}, \text{age}, \text{timepoint})$ is the probability of death
for a person of that age/sex in the time interval `[timepoint, timepoint + time_delta]`. 

The parameter $\beta(sex)$ is unknown, and so we first need to calculate it.
To do so, we set $year = \text{calibration\\_year}$, and use the `Brent` root-finding algorithm to
optimize $\beta(sex)$ such that the life expectancy in the calibration year (which is known)
matches the predicted life expectancy.

Once we have found $\beta(sex)$, we can use this formula to find the projected death probabilities.

To run the data generation for the mortality data:

```sh
cd LEAP
python3 leap/data_generation/death_data.py --time-delta P1Y
```

This will update the following data files: 

1. `leap/processed_data/{time_delta_tag}/death/life_table_{province}.csv`


The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | -------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

## Migration Data

`StatCan` does not contain immigration/emigration data broken down by the necessary
groups (age, sex, etc), so we do not have exact data for this category. Instead, we use the
following data files:

1. `leap/processed_data/{time_delta_tag}/death/life_table_{province}.csv` (generated by `death_data.py`)
2. `leap/processed_data/{time_delta_tag}/birth/initial_population.csv` (generated by `birth_data.py`)

The `life_table.csv` contains the probability of death during that time interval for each age, sex,
province, and projection scenario.

The `initial_population.csv` contains the number of people in a given age, sex, province,
and projection scenario, along with the number of births for that timepoint. This data is the net
number of people, factoring in death, immigration, and emigration.

To obtain the net migration, for anyone aged > 0, we compute the number of people in each age
group projected to die during that time interval based on the `prob_death` column in the
`life_table.csv`. Then we calculate the net change in people using the `n_age` column in the
`initial_population.csv`. We subtract the number of people who died from the net
population change to get the net number of people who migrated:

```python
delta_n = n - n_prev * (1 - prob_death)
```

<!--
**TODO**: The next part of the calculation is incorrect. `delta_N` is the change in population due
to migration. This model currently assumes that if `delta_N < 0`, 100% of migration is
emigration, and if `delta_N > 0`, 100% of migration is immigration. This has
led to the data being very inaccurate (for example, it appears as though people in their
90s are emigrating a lot and people in their 20s are not). This will be remedied in a
separate PR.
-->


To run the data generation for the migration data:

```sh
cd LEAP
python3 leap/data_generation/migration_data.py --time-delta P1Y
```

The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | -------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

## Exacerbation Calibration Data

The number of exacerbations in a given year is modelled using a Poisson distribution. The formula is:

```math
\begin{align}
N_{\text{exacerbations}} &\sim \text{Poisson}(\lambda) = \dfrac{\lambda^k e^{-\lambda}}{k!}
\end{align}
```

Here $\lambda$ is the expected number of exacerbations per year. To obtain $\lambda$, we must
perform a Poisson regression. The Poisson regression assumes that the value we are interested in
can be approximated using the following formula:

```math
\begin{align}
\ln(\lambda) &= \ln(\alpha) + \beta_0 + \beta_{a} a + \beta_{s} s + \sum_{i=1}^3 \beta_i c_i 
\end{align}
```

where:

* **$\alpha$: calibration multiplier**
* $a$: age
* $\beta_a$: age constant
* $s$: sex
* $\beta_s$: sex constant
* $c_i$: relative time spent in control level $i$
* $\beta_i$: control level constant


In the `exacerbation_data.py` file, we are interested in calculating $\alpha$. If we rewrite the
equation, the meaning of $\alpha$ becomes more apparent:

```math
\begin{align}
\lambda &= \alpha \cdot e^{\beta_0} e^{\beta_{a} a} e^{\beta_{s} s} \prod_{i=1}^3 e^{\beta_i c_i} 
\end{align}
```

How do we obtain $\alpha$? We again assume that the mean value has the same form as in a
Poisson regression, with the following formula:

```math
\begin{align}
\ln(\lambda_{C}) &= \sum_{i=1}^3 \gamma_i c_i 
\end{align}
```

* $\lambda_C$: the average number of exacerbations in a given year
* $c_i$: relative time spent in control level $i$
* $\gamma_i$: control level constant (different from $\beta_i$ above)

Here, the $\gamma_i$ values were calculated from the
[Economic Burden of Asthma (EBA) study](https://bmjopen.bmj.com/content/3/9/e003360.long)
and are given by:

```math
\begin{align}
\gamma_1 &:= 0.1880058 & \text{rate(exacerbation | fully controlled)}\\
\gamma_2 &:= 0.3760116 & \text{rate(exacerbation | partially controlled)}\\
\gamma_3 &:= 0.5640174 & \text{rate(exacerbation | uncontrolled)}
\end{align}
```

The number of exacerbations predicted by the model is then:

```math
\begin{align}
N_{\text{exac}}^{\text{(pred)}} &= \lambda_C \cdot N_{\text{asthma}}
\end{align}
```

* $N_{\text{asthma}}$: the number of people in a given year, age, sex with asthma

and number of hospitalizations is:

```math
\begin{align}
N_{\text{hosp}}^{\text{(pred)}} &= N_{\text{exac}}^{\text{(pred)}} \cdot P(\text{hosp})
\end{align}
```

* $N_{\text{exac}}^{\text{(pred)}}$: the predicted number of exacerbations (of any severity) for a
  given year, age, and sex
* $P(\text{hosp})$: the probability of hospitalization due to asthma given the patient has an
  asthma exacerbation

Finally, $\alpha$ can be computed:

```math
\begin{align}
\alpha(a, s, y) &= \dfrac{N_{\text{hosp}}(a, s, y)}{N_{\text{hosp}}^{\text{(pred)}}(a, s, y)}
\end{align}
```

To run the data generation for the exacerbation data:

```sh
cd LEAP
python3 leap/data_generation/exacerbation_data.py
```

## Asthma Incidence / Prevalence (Occurrence) Data

Initially there was a BC dataset and a Canadian dataset, but the incidence and prevalence rates
were very close, so we decided to just use the BC dataset and apply it to all provinces.

### British Columbia Ministry of Health Administrative Data

The asthma incidence and prevalence data was originally from a private database under the
BC Ministry of Health. This data had the following columns:

| Column | Type | Description |
| --- | --- | --- |
| `fiscal_year` | `str` | format "XXXX[A-z0-9]" |
| `age_group_desc` | `str` | format "X-Y years" or "<1 year" |
| `gender` | `str` | "M" or "F" |
| `incidence_numerator` | `float` | <!--TODO--> |
| `prevalence_numerator` | `float` | <!--TODO--> |
| `pop` | `int` | the number of people for a given age group, gender, and year |

<!-- TODO: prevalence / incidence calculation -->

This data was then processed and saved as `leap/original_data/private/asthma_inc_prev.csv`.

<div class="note" style='padding:15px; background-color:#E9D8FD; color:#69337A'>
<span>
<p style='text-align:left'>
<b>Note:</b></p>
<p>
This dataset is private, so please contact the developers regarding access.
</p>
</span>
</div>
</br>

The data is formatted as follows:

| Column | Type | Description |
| --- | --- | --- |
| `fiscal_year` | `int` | format `XXXX`, e.g `2000`, range `[2000, 2019]` |
| `age_group_desc` | `str` | format `"X-Y years"`, 5 year intervals |
| `gender` | `str` | `"M"` or `"F"` |
| `incidence` | `float` | the incidence of asthma in BC for a given year, age group, and sex, per 100 people |
| `prevalence` | `float` | the prevalence of asthma in BC for a given year, age group, and sex, per 100 people |

i.e.:

| fiscal_year | gender | age_group_desc | incidence | prevalence |
| --- | --- | --- | --- | --- |
| 2000 | F | 1-5 years | | |
| 2000 | F | 6-10 years | | |
| 2000 | F | 11-15 years | | |
| 2000 | F | 16-20 years | | |
| 2000 | F | 21-25 years | | |
| 2000 | F | 26-30 years | | |
| 2000 | F | 31-35 years | | |
| 2000 | F | 35-40 years | | |
| 2000 | F | 41-45 years | | |
| 2000 | F | 45-50 years | | |
| 2000 | F | 51-55 years | | |
| 2000 | F | 55-60 years | | |
| 2000 | F | 61-65 years | | |
| 2000 | M | 1-5 years | | |
| ... | ... | ... | | |
| 2019 | M | 61-65 years | | |

### Processing the Data

The BC Ministry of Health Administrative Dataset contains asthma incidence and prevalence data
for the years `2000-2019`, in 5-year age intervals. Since our model projects into the future, we
would like to be able to extend this data beyond `2019`. Our model also makes predictions at
1-year age intervals, not 5-year age intervals. To obtain these projections, we use a
`Generalized Linear Model (GLM)`. A `GLM` is a type of regression analysis which is a
generalized form of linear regression.
See the [GLM Documentation](https://resplab.github.io/leap/model/model-glm.html) for more
information on `GLMs`, and the
[Occurrence Model Documentation](https://resplab.github.io/leap/model/model-occurrence.html)
for more details on the `GLM` used for the occurrence data.


### Generating the Data

To run the data generation for the incidence/prevalence data:

```sh
cd LEAP
python3 leap/data_generation/occurrence_data.py --time-delta P1Y
```

This will update the file `leap/processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv`. This file
contains the predicted incidence and prevalence for each timepoint, sex, and age. The
`alpha_incidence` and `alpha_prevalence` columns are set to `0` until the calibration below is run.
This will also create 4 figures:

1. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_incidence_comparison.png`
2. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_incidence_predicted.png`
3. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_prevalence_comparison.png`
4. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_prevalence_predicted.png`

The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | -------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

## Asthma Incidence / Prevalence (Occurrence) Calibration

### Datasets

#### 1. Antibiotic Dose Data

The antibiotic prescription data is from the BC Ministry of Health and contains the total
number of courses of antibiotics dispensed to infants, stratified by year and sex, ranging from
2000 to 2018. This is a **private** dataset, so you will need to follow some extra steps to
obtain the data:

1. Obtain access to the GitHub repository: [leap-data](https://github.com/resplab/leap-data)
2. Download the data file:
   [bc_abx_dose_data.csv](https://github.com/resplab/leap-data/blob/main/bc_abx_dose_data.csv)
3. Save the file to: `leap/leap/original_data/private/bc_abx_dose_data.csv`

The data is formatted as follows:


| Column | Type | Description |
| --- | --- | --- |
| `n_abx` | `int` | the total number of courses of antibiotics prescribed in BC for infants for the given year and sex |
| `sex` | `str` | `"M"` or `"F"` |
| `year` | `int` | format `XXXX`, e.g `2000`, range `[2000, 2018]` |

#### 2. Past Birth Data

To create the antibiotic dose regression model, we needed to use the past birth data from
Statistics Canada (the same dataset used for the `birth_data.py` module):

[Table 17-10-00005-01 from StatCan](https://www150.statcan.gc.ca/t1/tbl1/en/cv.action?pid=1710000501).

The `*.csv` file can be downloaded from here:
[17100005-eng.zip](https://www150.statcan.gc.ca/n1/tbl/csv/17100005-eng.zip)

and is saved as:
`LEAP/leap/original_data/17100005.csv`

#### 3. Predictions from Occurrence Model 1

For the calibration, we need the predicted asthma prevalence / incidence from `Occurrence Model 1`,
$\eta$, which can be found at:

`leap/leap/processed_data/asthma_occurrence_predictions.csv`

The data is formatted as follows:

| Column | Type | Description |
| --- | --- | --- |
| `year` | `int` | format `XXXX`, e.g `2000`, range `[2000, 2019]` |
| `sex` | `str` | `"M"` or `"F"` |
| `age` | `int` | range `[3, 110]` |
| `incidence` | `float` | the incidence of asthma in BC for a given year, age group, and sex, per 100 people |
| `prevalence` | `float` | the prevalence of asthma in BC for a given year, age group, and sex, per 100 people |

#### 4. Asthma Reassessment Data

For the calibration, we need the asthma reassessment probabilities, which can be found at:

`leap/processed_data/{time_delta_tag}/asthma_reassessment.csv`

See [Reassessment Data](#reassessment-data) for how this file is generated and formatted.

### Processing the Data

See the
[Occurrence Model Documentation](https://resplab.github.io/leap/model/model-occurrence.html)
for more details on the occurrence calibration formulae.

### Generating the Data

To run the data generation for the incidence/prevalence calibration:

```sh
cd LEAP
python3 leap/data_generation/occurrence_calibration_data.py
```

This will update the file `leap/processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv`,
filling in the `alpha_incidence` and `alpha_prevalence` columns. The file is formatted as follows:

| Column | Type | Description |
| --- | --- | --- |
| `timepoint` | `datetime` | the start of the time interval, e.g. `2024-01-01` |
| `sex` | `str` | `"M"` or `"F"` |
| `age` | `int` | range `[3, 109]` |
| `incidence` | `float` | the asthma incidence predicted by `Occurrence Model 1` |
| `prevalence` | `float` | the asthma prevalence predicted by `Occurrence Model 1` |
| `alpha_incidence` | `float` | the correction term for the asthma incidence equation |
| `alpha_prevalence` | `float` | the correction term for the asthma prevalence equation |

The correction terms are `0` for ages above 63 and for timepoints before 2000. After 2026, the
incidence, prevalence, and correction terms are all held at their 2026 values.

This will also create 8 figures comparing the calibrated values for each risk factor level with
`Occurrence Model 1`, where `{y}` is `incidence` or `prevalence` and `{sex}` is `F` or `M`:

1. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_{y}_calibrated_{sex}_3_7.png`
2. `leap/data_generation/figures/{time_delta_tag}/occurrence/asthma_{y}_calibrated_{sex}_8_63.png`

If you want to rerun the optimization for the $\beta$ parameters, add the flag `--retrain-beta`:


```sh
cd LEAP
python3 leap/data_generation/occurrence_calibration_data.py --retrain-beta
```

This will update the file `leap/processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv` as described
above, and will also update `β_fhx_age` and `β_abx_age` in the `incidence` parameters in
`leap/processed_data/{time_delta_tag}/config.json`:

```json

{
    "incidence": {
        "parameters": {
            "β_fam_hist": {
                "β_fhx_age": 0.5
            },
            "β_abx": {
                "β_abx_age": -0.1
            }
        }
    }
}
```

<div class="note" style='padding:15px; background-color:#ffcaa2; color:#ff8020'>
<span>
<p style='text-align:left'>
<b>Note:</b></p>
<p>
Rerunning the beta parameters optimization is slow - could take up to 24 hours.
</p>
</span>
</div>
</br>



## Asthma Control Coefficients

The purpose of the ``control_data.py`` file is to perform ordinal regression with random effects
on the EBA dataset. The coefficients generated by this regression will then by used by the
``control.py`` module to make predictions about asthma control during the simulation.

### EBA Data

The data comes from the ``Economic Burden of Asthma (EBA) Study``, which enrolled asthmatic
patients aged ``1-85`` from BC. Data was taken every 3 months for 1 year, for a total of
5 data points per patient.

This is a private dataset, saved as ``df_EBA.csv``. To access the dataset, please contact one of the
``LEAP`` developers.

<table class="table">
  <thead>
    <tr>
      <th>Column</th>
      <th>Type</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code class="notranslate">studyId</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      8-digit patient ID
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">visit</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      The visit number. Visits were scheduled every 3 months for a year. A value in
      <code class="notranslate">[1, 5]</code>.
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">daytimeSymptoms</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      1 = yes, 2 = no, 3 = unknown
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">nocturnalSymptoms</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      1 = yes, 2 = no, 3 = unknown
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">inhalerUse</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      Has the patient had to use an inhaler since the last visit? <br>
      1 = yes, 2 = no, 3 = unknown
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">limitedActivities</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      1 = yes, 2 = no, 3 = unknown
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">exacerbations</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
      Has the patient had an asthma exacerbation since the last visit? <br>
      1 = yes, 2 = no, 3 = unknown
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">sex</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
      <td>
          0 = female, 1 = male
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">age</code></td>
      <td>
      <code class="notranslate">float</code>
      </td>
      <td>
      Age in years
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">ageAtAsthmaDx</code></td>
      <td>
      <code class="notranslate">float</code>
      </td>
      <td>
      Age at asthma diagnosis
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">time_since_Dx</code></td>
      <td>
      <code class="notranslate">float</code>
      </td>
      <td>
      Time since asthma diagnosis in years
      </td>
    </tr>
    <tr>
      <td><code class="notranslate">time_since_Dx_cat</code></td>
      <td>
      <code class="notranslate">int</code>
      </td>
        <td>
        The time since diagnosis is broken into 3 categories: <br>
        1 = 0 - 4.93 years <br>
        2 = 5.00 - 19.95 years <br>
        3 = 20.06 - 74.20 years
        </td>
    </tr>
  </tbody>
</table>


### Running the Regression

To run the data generation for the asthma control data:

```sh
cd LEAP
python3 leap/data_generation/control_data.py
```

## Reassessment Data

### Datasets

#### 1. Predictions from Occurrence Model 1

To calculate the reassessment data, we need the asthma incidence and prevalence predicted by
`Occurrence Model 1`, $\phi$, which can be found at:

`leap/processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv`

This file is generated by `occurrence_data.py`, so run that first with the same `--time-delta`.
The columns used here are:

| Column | Type | Description |
| --- | --- | --- |
| `timepoint` | `datetime` | the start of the time interval, starting at `1999-01-01` |
| `sex` | `str` | `"M"` or `"F"` |
| `age` | `int` | range `[3, 109]` |
| `incidence` | `float` | the asthma incidence predicted by `Occurrence Model 1` |
| `prevalence` | `float` | the asthma prevalence predicted by `Occurrence Model 1` |

### Processing the Data

The probability that a person with an asthma diagnosis at time $t$ retains it at time
$t + \Delta t$ is given by:

```math
\rho = \dfrac{
  \phi_{\text{prev}}(t + \Delta t)
  - \phi_{\text{inc}}(t + \Delta t) \cdot (1 - \phi_{\text{prev}}(t))
}{\phi_{\text{prev}}(t)}
```

where $\Delta t$ is the `--time-delta`. See the
[Reassessment Model Documentation](https://resplab.github.io/leap/model/model-reassessment.html)
for more details.

### Generating the Data

To run the data generation for the reassessment data:

```sh
cd LEAP
python3 leap/data_generation/reassessment_data.py --time-delta P1Y
```

This will update the file `leap/processed_data/{time_delta_tag}/asthma_reassessment.csv`. This file
contains the probability of keeping an asthma diagnosis after reassessment, and is formatted as
follows:

| Column | Type | Description |
| --- | --- | --- |
| `timepoint` | `datetime` | the start of the time interval. The first is `2000-01-01`; the last is `2043-01-01` for BC and `2066-01-01` for Canada |
| `province` | `str` | two-letter province ID, `"BC"` or `"CA"` |
| `age` | `int` | range `[4, 110]` |
| `sex` | `str` | `"M"` or `"F"` |
| `prob` | `float` | the probability that someone diagnosed with asthma will maintain their diagnosis when reassessed at the given timepoint, range `[0, 1]` |

The `--time-delta` argument must be in **ISO 8601** format:

ISO 8601 |	Meaning
-------- | -------
P1Y1M1DT1H1M1.1S	| 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
P40D	| 40 days
P1Y1D	| 1 year and 1 day
P3DT4H59M	| 3 days, 4 hours, and 59 minutes
PT2H30M	| 2 hours and 30 minutes
P1M	| 1 month
PT1M |	1 minute

## Utility Data

### Datasets

To calculate the disutility of having asthma, we first need to have the baseline utility
based on age and sex. We obtained our data from the study
[Canada population norms for the EQ-5D-5L](https://doi.org/10.1007/s10198-023-01570-1):
[Table 3](https://link.springer.com/article/10.1007/s10198-023-01570-1/tables/3).

This is saved as an Excel file under:
`leap/original_data/Table_3_Mean_(SD)_EQ-5D-5L_utilities_by_socio-demographic_characteristics.xlsx`.


### Generating the Data

To run the data generation for the utility data:

```sh
cd LEAP
python3 leap/data_generation/utility_data.py
```
