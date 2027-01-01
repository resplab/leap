import pandas as pd
import datetime as dt
import json
import numpy as np
from pandas.core.groupby.generic import DataFrameGroupBy
from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper
from scipy import optimize
import itertools
from leap.utils import get_data_path, get_time_delta_tag, date_range, TimeDelta, Age
from leap.data_generation.prevalence_calibration import optimize_prevalence_β_parameters, \
    compute_asthma_prevalence_λ, get_asthma_prevalence_correction
from leap.data_generation.incidence_calibration import inc_correction_calculator, \
    compute_odds_ratio_difference
from leap.data_generation.antibiotic_data import get_predicted_abx_data, generate_antibiotic_data
from leap.data_generation.utils import get_parser, get_max_timepoint, \
    split_ages, convert_age_to_int
from leap.logger import get_logger
from typing import Tuple, Dict, TypedDict, Literal
from scipy.stats import nbinom
from scipy.special import logit

pd.options.mode.copy_on_write = True

logger = get_logger(__name__, 20)

PROVINCE = "CA"
MAX_TIMEPOINT = dt.datetime(2065, 12, 31) # 2065 for CA; 2043 for BC
MIN_TIMEPOINT = dt.datetime(1999, 1, 1)
STABILIZATION_TIMEPOINT = dt.datetime(2025, 1, 1)
BASELINE_TIMEPOINT = dt.datetime(2000, 1, 1)
MAX_AGE = 63
MAX_ASTHMA_AGE = 62
MIN_ASTHMA_AGE = 3
MAX_ABX_AGE = 7
TIME_DELTA_OD = TimeDelta(years=1)
# odds ratio between asthma prevalence at age 3 and family history (CHILD Study)
OR_ASTHMA_AGE_3 = 1.13
# odds ratio between asthma prevalence at age 5 and family history (CHILD Study)
OR_ASTHMA_AGE_5 = 2.4
# beta parameter for the constant term in the odds ratio equation for family history
BETA_FHX_0 = np.log(OR_ASTHMA_AGE_3)
# beta parameter for the age term in the odds ratio equation for family history
BETA_FHX_AGE = (np.log(OR_ASTHMA_AGE_5) - np.log(OR_ASTHMA_AGE_3)) / 2
# beta parameter for the antibiotic dose term in the odds ratio equation for antibiotic courses
BETA_ABX_DOSE = 0.053
# beta parameter for the age term in the odds ratio equation for antibiotic courses
BETA_ABX_AGE = -0.225
# beta parameter for the constant term in the odds ratio equation for antibiotic courses
BETA_ABX_0 = 1.82581
# default beta parameters for the risk factors equations
β_RISK_FACTORS: Dict[str, Dict[str, float]] = {
    "fam_history": {
        "β_fhx_0": BETA_FHX_0,
        "β_fhx_age": BETA_FHX_AGE
    },
    "abx": {
        "β_abx_0": BETA_ABX_0, 
        "β_abx_age": BETA_ABX_AGE,
        "β_abx_dose": BETA_ABX_DOSE
    }
}
# the probability that one or more parents have asthma (CHILD Study)
PROB_FAM_HIST = 0.2927242


def load_occurrence_data(
    time_delta: TimeDelta,
    province: str = PROVINCE,
    min_timepoint: dt.datetime = MIN_TIMEPOINT,
    max_timepoint: dt.datetime = MAX_TIMEPOINT,
    max_asthma_age: int = MAX_ASTHMA_AGE,
    stabilization_timepoint: dt.datetime = STABILIZATION_TIMEPOINT
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the asthma incidence and prevalence data for the given province and timepoint range.

    Args:
        time_delta: The duration of time between data points.
        province: The province to load data for.
        min_timepoint: The minimum timepoint to load data for.
        max_timepoint: The maximum timepoint to load data for.
        max_asthma_age: The maximum age for asthma prediction (default is ``62``).
        stabilization_timepoint: The timepoint when asthma stabilization occurs (default is ``2025``).

    Returns:
        A tuple of two DataFrames.
        Details:

        1. Incidence dataframe with columns:

           * ``timepoint (dt.datetime)``: The date / time of the prediction.
           * ``age (int)``: The age of the individual in years, ranging from 3 to 110.
           * ``sex (str)``: One of ``"M"`` or ``"F"``.
           * ``incidence (float)``: The predicted asthma incidence for the given timepoint, age,
             and sex.
        2. Prevalence dataframe with columns:

           * ``timepoint (dt.datetime)``: The date / time of the prediction.
           * ``age (int)``: The age of the individual in years, ranging from 3 to 110.
           * ``sex (str)``: One of ``"M"`` or ``"F"``.
           * ``prevalence (float)``: The predicted asthma prevalence for the given timepoint, age,
             and sex.
    """

    df_asthma = pd.DataFrame(
        list(itertools.product(
            range(3, 111),
            ["F", "M"],
            list(date_range(min_timepoint, max_timepoint + time_delta, time_delta))
        )),
        columns=["age", "sex", "timepoint"]
    )

    time_delta_tag = get_time_delta_tag(time_delta)
    df_pred = pd.read_csv(
        get_data_path(f"processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv"),
        parse_dates=["timepoint"]
    )

    # Clip to the same bounds get_asthma_occurrence_prediction used to apply per-row
    df_asthma["age_capped"] = df_asthma["age"].clip(upper=max_asthma_age)
    df_asthma["timepoint_capped"] = df_asthma["timepoint"].clip(upper=stabilization_timepoint)

    df_pred.rename(
        columns={"age": "age_capped", "timepoint": "timepoint_capped"},
        inplace=True
    )

    df_asthma = pd.merge(
        df_asthma, df_pred, how="left", on=["age_capped", "sex", "timepoint_capped"]
    )
    df_asthma.drop(columns=["age_capped", "timepoint_capped"], inplace=True)

    # At age 3, incidence == prevalence (no prior population to have "become incident" from)
    df_asthma["incidence"] = df_asthma["prevalence"].where(df_asthma["age"] == 3, df_asthma["incidence"])
    df_asthma["province"] = province

    df_incidence = df_asthma[["timepoint", "age", "sex", "incidence"]].copy()
    df_prevalence = df_asthma[["timepoint", "age", "sex", "prevalence"]].copy()

    return df_incidence, df_prevalence


def load_reassessment_data(
    time_delta: TimeDelta,
    province: str = PROVINCE
) -> pd.DataFrame:
    """Load the asthma reassessment data for the given province.

    Args:
        province: The province to load data for.

    Returns:
        A DataFrame containing the reassessment data.
        Columns:

        * ``timepoint (dt.datetime)``: The date / time of the reassessment.
        * ``age (int)``: The age of the individual in years, a value in ``[4, 110]``.
        * ``sex (str)``: One of ``"M"`` or ``"F"``.
        * ``province (str)``: The two-letter code for the province, e.g. ``"CA"``.
        * ``prob (float)``: The probability that someone diagnosed with asthma previously
          will maintain their asthma diagnosis in the given time interval, i.e. between
          ``[timepoint, timepoint + time_delta]``; a value in ``[0, 1]``.
    """
    time_delta_tag = get_time_delta_tag(time_delta)
    df_reassessment = pd.read_csv(
        get_data_path(f"processed_data/{time_delta_tag}/asthma_reassessment.csv"),
        parse_dates=["timepoint"]
    )
    df_reassessment = df_reassessment.loc[df_reassessment["province"] == province]

    df_reassessment = df_reassessment.drop(columns=["province"])

    return df_reassessment


def load_family_history_data(β_fam_history: Dict[str, float] | None = None) -> pd.DataFrame:
    """Load the family history data for the given province.

    Args:
        β_fam_history: A dictionary of two beta parameters for the odds ratio calculation:

            * ``β_fhx_0``: The beta parameter for the constant term in the equation
            * ``β_fhx_age``: The beta parameter for the age term in the equation.

    Returns:
        A dataframe containing the family history odds ratios.
        It contains the following columns:

        * ``age (int)``: The age of the individual. Ranges from ``3`` to ``5``.
        * ``fam_history (int)``: Whether or not there is a family history of asthma:

          - ``0``: neither parent has asthma, 
          - ``1``: one or more parents has asthma.

        * ``odds_ratio (float)``: The odds ratio for asthma prevalence based on family
          history and age. The odds ratio is calculated based on the ``CHILD`` study data.
    """

    df_fam_history_or = pd.DataFrame(
        list(itertools.product(range(3, 6), [0, 1])),
        columns=["age", "fam_history"]
    )

    df_fam_history_or["odds_ratio"] = df_fam_history_or.apply(
        lambda x: calculate_odds_ratio_fam_history(x["age"], x["fam_history"], β_fam_history),
        axis=1
    )

    return df_fam_history_or


def load_abx_exposure_data(β_abx: Dict[str, float] | None = None) -> pd.DataFrame:
    """Load the antibiotic exposure data.

    Args:
        β_abx: A dictionary of 3 beta parameters for the odds ratio calculation:

            * ``β_abx_0``: The beta parameter for the constant term in the equation
            * ``β_abx_age``: The beta parameter for the age term in the equation
            * ``β_abx_dose``: The beta parameter for the antibiotic dose term in the equation.

    Returns:
        A dataframe with the odds ratios of asthma prevalence given the number of courses of
        antibiotics taken during the first year of life.
        It contains the following columns:

        * ``age (int)``: The age of the individual. An integer in ``[3, 8]``.
        * ``abx_dose (int)``: The number of antibiotic courses taken in the first year of life,
          an integer in ``[0, 5]``, where 5 indicates 5 or more courses.
        * ``odds_ratio (float)``: The odds ratio for asthma prevalence based on antibiotic
          exposure during the first year of life and age. The odds ratio is calculated based on
          the ``CHILD`` study data.
    """

    df_abx_or = pd.DataFrame(
        list(itertools.product(range(3, 9), range(0, 4))),
        columns=["age", "n_abx"]
    )

    df_abx_or["odds_ratio"] = df_abx_or.apply(
        lambda x: calculate_odds_ratio_abx(x["age"], x["n_abx"], β_abx),
        axis=1
    )
    return df_abx_or


def compute_antibiotic_dose_prob(
    birth_year: int,
    sex: str,
    model_abx: GLMResultsWrapper,
    time_delta: TimeDelta
) -> pd.DataFrame:
    """Compute the probability of number of courses of antibiotics during infancy.

    Args:
        birth_year: The birth year of the person.
        sex: The sex of the infant, one of ``"M"`` or ``"F"``.
        model_abx: The fitted ``Negative Binomial`` model for the number of courses of antibiotics.
            This model was fitted using BC Ministry of Health data on antibiotic prescriptions.
        time_delta: The duration of time between data points.

    Returns:
        A dataframe with the probability of the number of courses of antibiotics,
        ranging from ``0 - 5+``.
        Columns:

        * ``n_abx (int)``: The number of courses of antibiotics, an integer in ``[0, 5]``,
          where ``5`` indicates 5 or more courses.
        * ``prob (float)``: The probability that a person of the given sex and birth year
          was given ``n_abx`` courses of antibiotics during the first year of their life.
    """

    if sex == "M":
        birth_year = min(2028 - 1, birth_year)
    else:
        birth_year = min(2025 - 1, birth_year)

    df = pd.DataFrame({
        "timepoint": [dt.datetime(birth_year, 1, 1)], "sex": [sex], "n_abx": [1]
    })

    # Get the predicted average number of courses of antibiotics
    df = get_predicted_abx_data(
        model=model_abx,
        time_delta=time_delta,
        df=df
    )

    # μ: average number of courses of antibiotics
    # θ: dispersion parameter
    μ = df["n_abx_μ"].iloc[0]
    θ = 1 / model_abx.family.alpha
    p = θ / (θ + μ)

    # Calculate probability of 0, 1, 2, 3, 4, 5+ courses of antibiotics via negative binomial
    prob = nbinom.pmf(list(range(0, 5)), n=θ, p=p)
    prob = np.append(prob, 1 - prob.sum())
    df = pd.DataFrame({
        "n_abx": list(range(0, 6)),
        "prob": prob
    })
    return df




def calculate_odds_ratio_abx(
    age: int,
    dose: int,
    β_abx: Dict[str, float] | None = None
) -> float:
    r"""Calculate the odds ratio for asthma prevalence based on antibiotic exposure.

    .. math::

        \log(\omega_{\text{abx}}(d_{\lambda})) =
            \begin{cases}
            \beta_{\text{abx}_0} + 
            \beta_{\text{abx}_\text{age}} \cdot \min(a^{(i)}, 7) +
            \beta_{\text{abx}_\text{dose}} \cdot \min(d_{\lambda}^{(i)}, 3)
            && d_{\lambda} > 0 \text{ and } a^{(i)} \leq 7 \\ \\
            0 && \text{otherwise}
            \end{cases}

    where:

    * :math:`\beta_{\text{abx}_0}`, :math:`\beta_{\text{abx}_\text{age}}`, and
      :math:`\beta_{\text{abx}_\text{dose}}` are constant coefficients
    * :math:`a^{(i)}` is the age
    * :math:`d_{\lambda}` is the number of courses of antibiotics taken during the first year of
      life

    Args:
        age: The age of the individual in years.
        dose: The number of antibiotic courses taken in the first year of life,
            an integer in ``[0, 5]``, where 5 indicates 5 or more courses.
        β_abx: The parameters for the odds ratio calculation. If ``None``, the default
            parameters are used. Dictionary keys:

            * ``β_abx_0``: The beta parameter for the constant term in the equation
            * ``β_abx_age``: The beta parameter for the age term in the equation
            * ``β_abx_dose``: The beta parameter for the antibiotic dose term in the equation.

    Returns:
        A float representing the odds ratio for asthma prevalence based on antibiotic
        exposure and age.
    """
    if β_abx is None:
        β_abx = β_RISK_FACTORS["abx"]

    if dose == 0 or age > MAX_ABX_AGE:
        return 1.0
    else:
        return np.exp(
            β_abx["β_abx_0"] + 
            β_abx["β_abx_age"] * min(age, MAX_ABX_AGE) + 
            β_abx["β_abx_dose"] * min(dose, 3)
        )


def calculate_odds_ratio_fam_history(
    age: int,
    fam_hist: int,
    β_fam_hist: Dict[str, float] | None = None
) -> float:
    """Calculate the odds ratio for asthma prevalence based on family history.

    Args:
        age: The age of the individual in years.
        fam_hist: Whether or not there is a family history of asthma:

            * ``0``: neither parent has asthma
            * ``1``: one or more parents has asthma

        β_fam_hist: The beta parameters for the odds ratio calculation:

            * ``β_fhx_0``: The beta parameter for the constant term in the odds ratio equation
            * ``β_fhx_age``: The beta parameter for the age term in the odds ratio equation.
    
    Returns:
        A float representing the odds ratio for asthma prevalence based on family
        history and age.
    """
    if β_fam_hist is None:
        β_fam_hist = β_RISK_FACTORS["fam_history"]

    if age < MIN_ASTHMA_AGE or fam_hist == 0:
        return 1.0
    else:
        return np.exp(
            β_fam_hist["β_fhx_0"] + β_fam_hist["β_fhx_age"] * (min(age, 5) - MIN_ASTHMA_AGE)
        )


def calculate_odds_ratio_risk_factors(
    fam_hist: int,
    age: int,
    dose: int,
    β_risk_factors: Dict[str, Dict[str, float]] | None = None
) -> float:
    """Calculate the odds ratio for asthma prevalence based on family history and antibiotic exposure.

    Args:
        fam_hist: Whether or not there is a family history of asthma:

            * ``0``: neither parent has asthma
            * ``1``: one or more parents has asthma

        age: The age of the individual in years.
        dose: The number of antibiotic courses taken in the first year of life,
            an integer in ``[0, 5]``, where 5 indicates 5 or more courses.
        β_risk_factors: A dictionary of beta parameters for the risk factor equations.
            Must contain the following keys:

            * ``fam_history``: A dictionary with the beta parameters for the family history
              odds ratio calculation. Must contain the keys ``β_fhx_0`` and ``β_fhx_age``.
            * ``abx``: A dictionary with the beta parameters for the antibiotic exposure
              odds ratio calculation. Must contain the keys ``β_abx_0``, ``β_abx_age``,
              and ``β_abx_dose``.

    Returns:
        The odds ratio for asthma prevalence based on family history and antibiotic exposure.
    """
    if β_risk_factors is None:
        β_risk_factors = β_RISK_FACTORS

    if age < MIN_ASTHMA_AGE:
        return 1.0
    else:
        odds_ratio_fam_history = calculate_odds_ratio_fam_history(
            age, fam_hist, β_risk_factors.get("fam_history", None)
        )
        odds_ratio_abx = calculate_odds_ratio_abx(age, dose, β_risk_factors.get("abx", None))
        return odds_ratio_fam_history * odds_ratio_abx
    

def risk_factor_generator(
    timepoint: dt.datetime,
    age: int,
    sex: str,
    model_abx: GLMResultsWrapper,
    time_delta: TimeDelta,
    β_fam_history: Dict[str, float] | None = None,
    β_abx: Dict[str, float] | None = None
) -> pd.DataFrame:
    """Compute the combined antibiotic exposure and family history odds ratio.

    Args:
        timepoint: The current timepoint.
        age: The age of the person in years.
        sex: One of ``"M"`` or ``"F"``.
        model_abx: The fitted ``Negative Binomial`` model for the number of courses of antibiotics.
        β_fam_history: A dictionary of 2 beta parameters for the calculation of the odds
            ratio of having asthma given family history:

            * ``β_fhx_0``: The beta parameter for the constant term in the equation.
            * ``β_fhx_age``: The beta parameter for the age term in the equation.
        β_abx: A dictionary of 3 beta parameters for the calculation of the odds
            ratio of having asthma given antibiotic exposure during infancy:

            * ``β_abx_0``: The beta parameter for the constant term in the equation.
            * ``β_abx_age``: The beta parameter for the age term in the equation.
            * ``β_abx_dose``: The beta parameter for the antibiotic dose term in the equation.
        time_delta: The duration of time between data points.

    Returns:
        A dataframe with the combined probabilities and odds ratios for the antibiotic exposure
        and family history risk factors.
        Columns:

        * ``fam_history (int)``: Whether or not there is a family history of asthma.

          - ``0``: neither parent has asthma
          - ``1``: one or more parents has asthma
        * ``abx_exposure (int)``: The number of antibiotic courses taken in the first year of
          life; an integer in ``[0, 5]``, where 5 indicates 5 or more courses.
        * ``timepoint (dt.datetime)``: The given timepoint.
        * ``sex (str)``: One of ``M`` or ``F``.
        * ``age (int)``: The age of the person in years.
        * ``prob (float)``: The probability of antibiotic exposure * probability of one or
          more parents having asthma given that the person has asthma.
        * ``odds_ratio (float)``: The odds combined odds ratio:

          .. code:: python

            odds_ratio = odds_ratio_abx * odds_ratio_fam_history
    """


    birth_year = timepoint.year - age
    df_abx_prob = compute_antibiotic_dose_prob(max(birth_year, 2000), sex, model_abx, time_delta)

    # combine n_abx = 3, 4, 5+ into 3+
    df_abx_prob.loc[df_abx_prob["n_abx"] == 3, "prob"] = df_abx_prob.loc[
        df_abx_prob["n_abx"] >= 3, "prob"
    ].sum()
    df_abx_prob = df_abx_prob[df_abx_prob["n_abx"] <= 3]
    df_abx_prob.rename(columns={"prob": "prob_abx"}, inplace=True)

    # select the given age if <= 5, otherwise select age == 5
    df_fam_history_or = load_family_history_data(β_fam_history)
    df_fam_history_or_age = df_fam_history_or.loc[df_fam_history_or["age"] == min(age, 5)]
    df_fam_history_or_age = df_fam_history_or_age[["fam_history", "odds_ratio"]]
    df_fam_history_or_age.rename(columns={"odds_ratio": "odds_ratio_fam_hist"}, inplace=True)
  
    # select the given age if <= 8, otherwise select age == 8
    # filter out n_abx > 3
    df_abx_or = load_abx_exposure_data(β_abx)
    df_abx_or_age = df_abx_or.loc[df_abx_or["age"] == min(age, MAX_ABX_AGE + 1)]
    df_abx_or_age = df_abx_or_age[["n_abx", "odds_ratio"]]
    df_abx_or_age.rename(columns={"odds_ratio": "odds_ratio_abx"}, inplace=True)
    df_abx_or_age = df_abx_or_age.loc[df_abx_or_age["n_abx"] <= 3]

    # family history probabilities (from the CHILD study)
    df_fam_history_prob = pd.DataFrame({
        "fam_history": [0, 1],
        "prob_fam": [1 - PROB_FAM_HIST, PROB_FAM_HIST]
    })
       
    df_risk_factors = pd.DataFrame(
        list(itertools.product([0, 1], range(0, 4))),
        columns=["fam_history", "n_abx"]
    )
    df_risk_factors["timepoint"] = [timepoint] * df_risk_factors.shape[0]
    df_risk_factors["sex"] = [sex] * df_risk_factors.shape[0]
    df_risk_factors["age"] = [age] * df_risk_factors.shape[0]

    df_risk_factors = pd.merge(
        df_risk_factors,
        df_fam_history_prob,
        how="left",
        on="fam_history"
    )
    df_risk_factors = pd.merge(
        df_risk_factors,
        df_abx_prob,
        how="left",
        on="n_abx"
    )
    df_risk_factors = pd.merge(
        df_risk_factors,
        df_fam_history_or_age,
        how="left",
        on="fam_history"
    )
    df_risk_factors = pd.merge(
        df_risk_factors,
        df_abx_or_age,
        how="left",
        on="n_abx"
    )
    df_risk_factors["prob"] = df_risk_factors.apply(
        lambda x: x["prob_fam"] * x["prob_abx"],
        axis=1
    )
    df_risk_factors["odds_ratio"] = df_risk_factors.apply(
        lambda x: x["odds_ratio_fam_hist"] * x["odds_ratio_abx"],
        axis=1
    )
    df_risk_factors = df_risk_factors[
        ["fam_history", "n_abx", "timepoint", "sex", "age", "prob", "odds_ratio"]
    ]
    return df_risk_factors


def generate_risk_factor_data(
    model_abx: GLMResultsWrapper,
    time_delta: TimeDelta,
    min_timepoint: dt.datetime,
    max_timepoint: dt.datetime,
    max_age: int = MAX_AGE
) -> DataFrameGroupBy:
    """Generate the risk factor data for every timepoint, sex, and age.

    Args:
        model_abx: The fitted ``Negative Binomial`` model for the number of courses of antibiotics.
        time_delta: The duration of time between data points.
        min_timepoint: The first timepoint.
        max_timepoint: The last timepoint.
        max_age: The maximum age.

    Returns:
        A set of dataframes grouped by timepoint, sex, and age.
        Each entry is a dataframe with the following columns:

        * ``fam_history (int)``: ``0`` = neither parent has asthma, ``1`` = one or more parents
          has asthma
        * ``n_abx (int)``: the number of courses of antibiotics taken in the first year of
          life, an integer in ``[0, 3]``, where ``3`` indicates 3 or more courses
        * ``timepoint (dt.datetime)``: the timepoint
        * ``sex (str)``: ``M`` = male, ``F`` = female
        * ``age (int)``: the age in years
        * ``prob (float)``: the probability of the given family history and number of courses
          of antibiotics
        * ``odds_ratio (float)``: the combined odds ratio for family history and antibiotics
    """
    df = pd.concat([
        risk_factor_generator(timepoint, age, sex, model_abx, time_delta)
        for timepoint, sex, age in itertools.product(
            date_range(min_timepoint, max_timepoint + time_delta, time_delta),
            ["F", "M"],
            range(MIN_ASTHMA_AGE, max_age + 1)
        )
    ])
    return df.groupby(["timepoint", "sex", "age"])


ResultsPrevalence = TypedDict(
    "ResultsPrevalence", 
    {
        "α": float,
        "β": list[float] | np.ndarray,
        "φ_λ": list[float] | np.ndarray,
        "φ": float
    }
)

def calibrate_asthma_prevalence(
    timepoint: dt.datetime,
    sex: str,
    age: int,
    df_risk_factors: DataFrameGroupBy,
    df_prevalence: pd.DataFrame
) -> ResultsPrevalence:
    r"""Calibrate the asthma prevalence for the given timepoint, age, and sex.

    Our goal is to find the correction term for the asthma prevalence, :math:`\alpha`, which is
    given by:

    .. math::

        \alpha = \sum_{\lambda=1}^{n} p(\lambda) \cdot \beta_{\lambda}

    where:

    * :math:`p(\lambda)` is the probability of risk factor level :math:`\lambda`,
      ``risk_factor_prob[λ]``
    * :math:`\beta_{\lambda}` is the parameter for risk factor level :math:`\lambda`,
      ``asthma_prev_risk_factor_params[λ]``

    To do so, we need to determine :math:`\beta_{\lambda}` for each risk factor level. In order to
    find the :math:`\beta_{\lambda}` parameters, we minimize the following equation:

    .. math::

        \min(\Delta) = \min(| \varphi - \phi |)

    where:

    * :math:`\varphi` is the predicted / calibrated asthma prevalence
    * :math:`\phi` is the target asthma prevalence, ``asthma_prev_target``, from the model of
      the BC Ministry of Health data.

    We have :math:`\phi` from the occurrence model, so we only need to find :math:`\varphi`. We can
    write :math:`\varphi` in terms of :math:`\varphi_{\lambda}`, the predicted asthma prevalence at
    risk factor level :math:`\lambda`:

    .. math::

        \varphi = \sum_{\lambda=0}^{n} p(\lambda) \cdot \varphi_{\lambda}

    We also already know :math:`p(\lambda)`, the probability of risk factor level :math:`\lambda`.
    We can express :math:`\varphi_{\lambda}` finally as:

    .. math::

        \varphi_{\lambda} &= \sigma(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha) \\
        \beta_{\phi} &= \sigma^{-1}(\phi)

    where:

    * :math:`\omega_{\lambda}` is the odds ratio for risk factor level :math:`\lambda`,
      ``odds_ratio_target[λ]``
    * :math:`\alpha` is the correction term for the asthma prevalence

    Putting everything together, the calibrated asthma prevalence is given by:

    .. math::

        \varphi = \sum_{\lambda=0}^{n} p(\lambda) \cdot \sigma\left(\sigma^{-1}(\phi) +
            \log(\omega_{\lambda}) - \sum_{\gamma=1}^{n} p(\gamma) \cdot \beta_{\gamma}\right)

    
    Args:
        timepoint: The timepoint for the calibration.
        sex: One of ``M`` = male, ``F`` = female.
        age: The age in years.
        df_risk_factors: A set of dataframes grouped by timepoint, sex, and age. Each entry is a
            dataframe with the following columns:

            * ``fam_history (int)``: ``0`` = neither parent has asthma, ``1`` = one or more parents
              has asthma
            * ``n_abx (int)``: the number of courses of antibiotics taken in the first year of
              life, an integer in ``[0, 3]``, where ``3`` indicates 3 or more courses
            * ``timepoint (dt.datetime)``: the timepoint
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``age (int)``: the age in years
            * ``prob (float)``: the probability of the given family history and number of courses
              of antibiotics
            * ``odds_ratio (float)``: the combined odds ratio for family history and antibiotics

        df_prevalence: A dataframe with the prevalence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prevalence (float)``: the prevalence of asthma for the given timepoint, age, and sex

    Returns:
        A dictionary containing the calibrated asthma prevalence for the given timepoint, age,
        and sex.
        The dictionary has the following keys:

        * ``α (float)``: The prevalence correction factor.
        * ``β (list[float])``: A vector of the beta parameters for the risk factors.
        * ``φ_λ (list[float])``: A vector of the calibrated asthma prevalence for each risk
          factor combination ``λ`` for the current timepoint.
        * ``φ (float)``: The calibrated asthma prevalence for the current timepoint.
    """

    risk_set = df_risk_factors.get_group((timepoint, sex, age))

    if age > MAX_ABX_AGE:
        # group the all the antibiotic levels into one
        # only two risk levels: family history = {0, 1}
        risk_set = risk_set.groupby(["fam_history", "timepoint", "sex", "age"]).agg(
            prob=("prob", "sum"),
            odds_ratio=("odds_ratio", "mean")
        ).reset_index()

    # target asthma prevalence from Model 1: BC Ministry of Health
    asthma_prev_target = df_prevalence.loc[
        (df_prevalence["age"] == age) &
        (df_prevalence["timepoint"] == timepoint) &
        (df_prevalence["sex"] == sex)
    ]["prevalence"].iloc[0]

    # add target asthma prevalence to the risk set dataframe
    risk_set["prev"] = [asthma_prev_target] * risk_set.shape[0]

    # compute beta parameters for the prevalence correction
    asthma_prev_risk_factor_params = optimize_prevalence_β_parameters(
        asthma_prev_target=asthma_prev_target,
        odds_ratio_target=risk_set["odds_ratio"].to_list(),
        risk_factor_prob=risk_set["prob"].to_list()
    )

    # compute calibrated asthma prevalence using optimized beta parameters
    risk_set["calibrated_prev"] = compute_asthma_prevalence_λ(
        asthma_prev_risk_factor_params=asthma_prev_risk_factor_params,
        odds_ratio_target=risk_set["odds_ratio"].to_list(),
        risk_factor_prob=risk_set["prob"].to_list(),
        β_phi=logit(asthma_prev_target)
    )

    prev_correction = get_asthma_prevalence_correction(
        asthma_prev_risk_factor_params, risk_set["prob"].to_list()
    )

    return {
        "α": prev_correction,
        "β": asthma_prev_risk_factor_params,
        "φ_λ": risk_set["calibrated_prev"].to_list(),
        "φ": np.dot(risk_set["prob"].to_numpy(), risk_set["calibrated_prev"].to_numpy())
    }


ResultsIncidence = TypedDict(
    "ResultsIncidence", 
    {
        "α": float,
        "φ_λ": list[float] | np.ndarray,
        "φ_prev_λ": list[float] | np.ndarray,
        "risk_sets": Dict[Literal["inc", "past_prev"], pd.DataFrame]
    }
)


def calibrate_asthma_incidence(
    timepoint: dt.datetime,
    sex: str,
    age: Age,
    df_risk_factors: DataFrameGroupBy,
    df_incidence: pd.DataFrame,
    df_prevalence: pd.DataFrame,
    time_delta: TimeDelta,
    β_risk_factors: Dict[str, Dict[str, float]] = β_RISK_FACTORS,
    min_timepoint: dt.datetime = MIN_TIMEPOINT
) -> ResultsIncidence:
    """Calibrate the asthma incidence for the given timepoint, age, and sex.

    Args:
        timepoint: The timepoint for the calibration.
        age: The age of the person. May be a non-integer number of years.
        sex: One of ``M`` = male, ``F`` = female.
        df_risk_factors: A set of dataframes grouped by timepoint, sex, and age. Each entry is a
            dataframe with the following columns:

            * ``fam_history (int)``: ``0`` = neither parent has asthma, ``1`` = one or more parents
              has asthma
            * ``n_abx (int)``: the number of courses of antibiotics taken in the first year of
              life, an integer in ``[0, 3]``, where ``3`` indicates 3 or more courses
            * ``timepoint (dt.datetime)``: the timepoint
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``age (int)``: the age in years
            * ``prob (float)``: the probability of the given family history and number of courses
              of antibiotics
            * ``odds_ratio (float)``: the combined odds ratio for family history and antibiotics

        df_incidence: A dataframe with the incidence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``incidence (float)``: the incidence of asthma for the given timepoint, age, and sex.

        df_prevalence: A dataframe with the prevalence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prevalence (float)``: the prevalence of asthma for the given timepoint, age, and
              sex.

        β_risk_factors: A dictionary of beta parameters for the risk factor equations:
            
            * ``fam_history``: A dictionary with the beta parameters for the family history
              odds ratio calculation. Must contain the keys ``β_fhx_0`` and ``β_fhx_age``.
            * ``abx``: A dictionary with the beta parameters for the antibiotic exposure
              odds ratio calculation. Must contain the keys ``β_abx_0``, ``β_abx_age``,
              and ``β_abx_dose``.

        min_timepoint: The minimum timepoint to consider for the calibration.
        time_delta: The duration of time between data points.

    Returns:
        A dictionary containing the calibrated asthma incidence for the given timepoint, age,
        and sex.
        The dictionary has the following keys:

        * ``α``: The incidence correction factor.
        * ``φ_λ``: A vector of the calibrated asthma incidence for each risk factor
          combination ``λ`` for the current timepoint.
        * ``φ_prev_λ``: A vector of the calibrated asthma prevalence for each risk factor
          combination ``λ`` for the previous timepoint.
        * ``risk_sets``: A dictionary with two keys:

          - ``inc``: A dataframe with the incidence risk factors and their probabilities.
          - ``past_prev``: A dataframe with the risk factors and their probabilities and
            odds ratios for the previous timepoint.
    """

    if timepoint < BASELINE_TIMEPOINT or age == MIN_ASTHMA_AGE:
        return {
            "α": np.nan,
            "φ_λ": [],
            "φ_prev_λ": [],
            "risk_sets": {
                "inc": pd.DataFrame(),
                "past_prev": pd.DataFrame()
            }
        }

    risk_set = df_risk_factors.get_group((timepoint, sex, age.years))

    if age > MAX_ABX_AGE:
        # group the all the antibiotic levels into one
        # only two risk levels: family history = {0, 1}
        risk_set = risk_set.groupby(["fam_history", "timepoint", "sex", "age"]).agg(
            prob=("prob", "sum"),
            odds_ratio=("odds_ratio", "mean")
        ).reset_index()

    # Previous age, one time step prior
    age_prev = age - time_delta.total_years()

    # target asthma incidence for current timepoint and age from BC Ministry of Health data
    risk_set["inc"] = [df_incidence.loc[
        (df_incidence["age"] == age.years) &
        (df_incidence["timepoint"] == timepoint) &
        (df_incidence["sex"] == sex)
    ]["incidence"].iloc[0]] * risk_set.shape[0]

    # target asthma prevalence for the previous timepoint and age from BC Ministry of Health data
    past_asthma_prev_target = df_prevalence.loc[
        (df_prevalence["age"] == age_prev.years) &
        (df_prevalence["timepoint"] == max(min_timepoint, timepoint - time_delta)) &
        (df_prevalence["sex"] == sex) 
    ]["prevalence"].iloc[0]

    past_risk_set = df_risk_factors.get_group(
        (max(min_timepoint, timepoint - time_delta), sex, age_prev.years)
    )

    if age_prev.years > MAX_ABX_AGE:
        # group the all the antibiotic levels into one
        # only two risk levels: family history = {0, 1}
        past_risk_set = past_risk_set.groupby(["fam_history"]).agg(
            prob=("prob", "sum"),
            odds_ratio=("odds_ratio", "mean")
        )
    elif age.years > MAX_ABX_AGE:
        prev_calibration_past = calibrate_asthma_prevalence(
            timepoint=max(min_timepoint, timepoint - time_delta),
            sex=sex,
            age=age_prev.years,
            df_risk_factors=df_risk_factors,
            df_prevalence=df_prevalence
        )
        past_risk_set["asthma_prev_cal_λ"] = prev_calibration_past["φ_λ"]
        past_risk_set["asthma_prev_cal"] = prev_calibration_past["φ"]
        past_risk_set["no_asthma_prev_cal"] = past_risk_set.apply(
            lambda x: (1 - x["asthma_prev_cal_λ"]) * x["prob"], axis=1
        )
        odds_ratio_past = (
            past_risk_set.loc[past_risk_set["fam_history"] == 0, "no_asthma_prev_cal"].sum() *
            past_risk_set.loc[past_risk_set["fam_history"] == 1, "asthma_prev_cal"].sum() /
            (past_risk_set.loc[past_risk_set["fam_history"] == 0, "asthma_prev_cal"].sum() *
            past_risk_set.loc[past_risk_set["fam_history"] == 1, "no_asthma_prev_cal"].sum())
        )
        past_risk_set = past_risk_set.groupby(["fam_history"]).agg(
            prob=("prob", "sum")
        ).reset_index()
        past_risk_set["odds_ratio"] = [1, odds_ratio_past]


    inc_risk_set = df_risk_factors.get_group((timepoint, sex, age.years))

    if age.years > MAX_ABX_AGE:
        # select only antibiotic dose = 0
        inc_risk_set = inc_risk_set.loc[inc_risk_set["n_abx"] == 0]


    inc_risk_set["odds_ratio"] = inc_risk_set.apply(
        lambda x: calculate_odds_ratio_risk_factors(
            fam_hist=x["fam_history"],
            age=x["age"],
            dose=x["n_abx"],
            β_risk_factors=β_risk_factors
        ),
        axis=1
    )
    
    if age.years <= MAX_ABX_AGE:
        inc_risk_set["prob"] = inc_risk_set.apply(
            lambda x: x["prob"] / inc_risk_set["prob"].sum(),
            axis=1
        )

    asthma_inc_correction, asthma_inc_calibrated, asthma_prev_calibrated_past = \
        inc_correction_calculator(
        asthma_inc_target=risk_set["inc"].iloc[0],
        asthma_prev_target_past=past_asthma_prev_target,
        odds_ratio_target_past=past_risk_set["odds_ratio"],
        risk_factor_prob_past=past_risk_set["prob"],
        risk_set=inc_risk_set
    )

    return {
        "α": asthma_inc_correction,
        "φ_λ": asthma_inc_calibrated,
        "φ_prev_λ": asthma_prev_calibrated_past,
        "risk_sets": {
            "inc": inc_risk_set,
            "past_prev": past_risk_set
        }
    }


def compute_mean_diff_log_OR(
    β_risk_factors_age: list[float],
    df: pd.DataFrame,
    df_risk_factors: DataFrameGroupBy,
    df_incidence: pd.DataFrame,
    df_prevalence: pd.DataFrame,
    df_reassessment: pd.DataFrame,
    time_delta: TimeDelta,
    min_timepoint: dt.datetime = MIN_TIMEPOINT
) -> float:

    """Compute the mean difference in log odds ratio for the given model and data.

    Args:
        β_risk_factors_age: A list of two beta parameters, ``β_fhx_age`` and ``β_abx_age``.
        df: A dataframe with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female

        df_risk_factors: A set of dataframes grouped by timepoint, sex, and age. Each entry is a
            dataframe with the following columns:

            * ``fam_history (int)``: ``0`` = neither parent has asthma, ``1`` = one or more parents
              has asthma
            * ``n_abx (int)``: the number of courses of antibiotics taken in the first year of
              life, an integer in ``[0, 3]``, where ``3`` indicates 3 or more courses
            * ``timepoint (dt.datetime)``: the timepoint
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``age (int)``: the age in years
            * ``prob (float)``: the probability of the given family history and number of courses
              of antibiotics
            * ``odds_ratio (float)``: the combined odds ratio for family history and antibiotics

        df_incidence: A dataframe with the incidence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``incidence (float)``: the incidence of asthma for the given timepoint, age, and sex.

        df_prevalence: A dataframe with the prevalence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prevalence (float)``: the prevalence of asthma for the given timepoint, age, and
              sex.

        df_reassessment: A dataframe with the reassessment of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prob (float)``: the probability that someone diagnosed with asthma previously
              will maintain their asthma diagnosis at the given timepoint.

        min_timepoint: The minimum timepoint to consider for the calibration.
        time_delta: The duration of time between data points.

    Returns:
        The mean difference in log odds ratio for the given model and data.
    """
    β_risk_factors = {
        "fam_history": {
            "β_fhx_0": BETA_FHX_0,
            "β_fhx_age": β_risk_factors_age[0]
        },
        "abx": {
            "β_abx_0": BETA_ABX_0,
            "β_abx_age": β_risk_factors_age[1],
            "β_abx_dose": BETA_ABX_DOSE
        }
    }

    inc_calibration_results = df.apply(
        lambda x: calibrate_asthma_incidence(
            x["timepoint"], x["sex"], Age(value=x["age"]), df_risk_factors, df_incidence,
            df_prevalence, time_delta, β_risk_factors, min_timepoint
        ),
        axis=1
    )

    df["mean_log_diff_OR"] = df.apply(
        lambda x: compute_odds_ratio_difference(
            risk_factor_prob_past=inc_calibration_results[x.name]["risk_sets"]["past_prev"]["prob"].to_numpy(),
            odds_ratio_target_past=inc_calibration_results[x.name]["risk_sets"]["past_prev"]["odds_ratio"].to_numpy(),
            asthma_prev_calibrated_past=inc_calibration_results[x.name]["φ_prev_λ"],
            asthma_inc_calibrated=inc_calibration_results[x.name]["φ_λ"],
            odds_ratio_target=inc_calibration_results[x.name]["risk_sets"]["inc"]["odds_ratio"].to_numpy(),
            ra_target=df_reassessment.loc[
                (df_reassessment["age"] == x["age"]) &
                (df_reassessment["timepoint"] == x["timepoint"]) &
                (df_reassessment["sex"] == x["sex"])
            ]["prob"].iloc[0],
        ),
        axis=1
    )

    mean_diff_log_OR = df["mean_log_diff_OR"].mean()
    logger.info(
        f"Tried β_fhx_age = {β_risk_factors_age[0]:.7f}, β_abx_age = {β_risk_factors_age[1]:.7f}: "
        f"mean difference in log odds ratio = {mean_diff_log_OR:.7f}"
    )
    return mean_diff_log_OR


def beta_params_age_optimizer(
    time_delta: TimeDelta,
    df_risk_factors: DataFrameGroupBy,
    df_incidence: pd.DataFrame,
    df_prevalence: pd.DataFrame,
    df_reassessment: pd.DataFrame,
    baseline_timepoint: dt.datetime = BASELINE_TIMEPOINT,
    stabilization_timepoint: dt.datetime = STABILIZATION_TIMEPOINT,
    max_age: int = MAX_AGE,
    min_timepoint: dt.datetime = MIN_TIMEPOINT,
    β_risk_factors_age: list[float] = [
        β_RISK_FACTORS["fam_history"]["β_fhx_age"], β_RISK_FACTORS["abx"]["β_abx_age"]
    ]
) -> None:
    """Optimize the risk factor beta parameters for the age terms.

    Saves ``β_fhx_age`` and ``β_abx_age`` to the ``incidence`` parameters in
    ``processed_data/{time_delta_tag}/config.json``.

    Args:
        time_delta: The duration of time between data points.
        df_risk_factors: A set of dataframes grouped by timepoint, sex, and age. Each entry is a
            dataframe with the following columns:

            * ``fam_history (int)``: ``0`` = neither parent has asthma, ``1`` = one or more parents
              has asthma
            * ``n_abx (int)``: the number of courses of antibiotics taken in the first year of
              life, an integer in ``[0, 3]``, where ``3`` indicates 3 or more courses
            * ``timepoint (dt.datetime)``: the timepoint
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``age (int)``: the age in years
            * ``prob (float)``: the probability of the given family history and number of courses
              of antibiotics
            * ``odds_ratio (float)``: the combined odds ratio for family history and antibiotics

        df_incidence: A dataframe with the incidence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``incidence (float)``: the incidence of asthma for the given timepoint, age, and sex.

        df_prevalence: A dataframe with the prevalence of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prevalence (float)``: the prevalence of asthma for the given timepoint, age, and
              sex.

        df_reassessment: A dataframe with the reassessment of asthma, with the following columns:

            * ``timepoint (dt.datetime)``: the timepoint
            * ``age (int)``: the age in years
            * ``sex (str)``: ``M`` = male, ``F`` = female
            * ``prob (float)``: the probability that someone diagnosed with asthma previously
              will maintain their asthma diagnosis at the given timepoint.

        baseline_timepoint: The baseline timepoint for the calibration.
        stabilization_timepoint: The stabilization timepoint for the calibration.
        max_age: The maximum age to consider for the calibration.
        min_timepoint: The minimum timepoint to consider for the calibration.
        β_risk_factors_age: A list of two beta parameters, ``β_fhx_age`` and ``β_abx_age``, to be
            used as the initial values in the optimization.
    """

    df = pd.DataFrame(
        list(itertools.product(
            list(date_range(
                baseline_timepoint, stabilization_timepoint + 2 * time_delta, time_delta
            )),
            ["F", "M"],
            range(4, max_age + 1)
        )),
        columns=["timepoint", "sex", "age"]
    )

    logger.info(
        f"Fitting β_fhx_age and β_abx_age using {df.shape[0]} combinations of timepoint, sex, and "
        f"age ({df['timepoint'].min():%Y-%m-%d} to {df['timepoint'].max():%Y-%m-%d}, "
        f"ages 4 to {max_age}). "
        "This is slow: each pair of values tried is printed below."
    )

    res = optimize.minimize(
        fun=compute_mean_diff_log_OR,
        x0=β_risk_factors_age,
        args=(
            df, df_risk_factors, df_incidence, df_prevalence, df_reassessment, time_delta,
            min_timepoint
        ),
        method="BFGS",
        options={"maxiter": 1, "disp": False, "gtol": 1e-2}
    )

    logger.info(
        f"Finished after {res.nfev} tries: {res.message}\n"
        f"    β_fhx_age: {β_risk_factors_age[0]:.7f} -> {res.x[0]:.7f}\n"
        f"    β_abx_age: {β_risk_factors_age[1]:.7f} -> {res.x[1]:.7f}\n"
        f"    mean difference in log odds ratio: {res.fun:.7f}"
    )

    config_path = get_data_path(f"processed_data/{get_time_delta_tag(time_delta)}/config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    config["incidence"]["parameters"]["β_fam_hist"]["β_fhx_age"] = res.x[0]
    config["incidence"]["parameters"]["β_abx"]["β_abx_age"] = res.x[1]

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def generate_occurrence_calibration_data(
    time_delta: TimeDelta,
    province: str = PROVINCE,
    min_timepoint: dt.datetime = MIN_TIMEPOINT,
    max_timepoint: dt.datetime = MAX_TIMEPOINT,
    baseline_timepoint: dt.datetime = BASELINE_TIMEPOINT,
    stabilization_timepoint: dt.datetime = STABILIZATION_TIMEPOINT,
    max_age: int = MAX_AGE,
    retrain_beta: bool = False
):
    """Generate the occurrence calibration data for the given province and timepoint range.

    Saves the corrections to the ``alpha_incidence`` and ``alpha_prevalence`` columns of
    ``processed_data/asthma_occurrence_predictions.csv``.

    Args:
        time_delta: The duration of time between data points.
        province: The province to load data for.
        min_timepoint: The minimum timepoint to load data for.
        max_timepoint: The maximum timepoint to load data for.
        baseline_timepoint: The baseline timepoint for the calibration.
        stabilization_timepoint: The stabilization timepoint for the calibration.
        max_age: The maximum age to consider for the calibration.
        retrain_beta: If ``True``, re-run the fit for the ``β_risk_factors``. Otherwise, load
            the saved parameters from ``config.json``.
    """

    max_timepoint = get_max_timepoint(min_timepoint, max_timepoint, time_delta)
    df_incidence, df_prevalence = load_occurrence_data(
        time_delta=time_delta,
        province=province,
        min_timepoint=min_timepoint,
        max_timepoint=max_timepoint,
        stabilization_timepoint=stabilization_timepoint
    )

    df_reassessment = load_reassessment_data(time_delta=time_delta, province=province)

    model_abx: GLMResultsWrapper = generate_antibiotic_data(
        time_delta=time_delta, return_type="model"
    ) # type: ignore
    df_risk_factors = generate_risk_factor_data(
        model_abx=model_abx,
        time_delta=time_delta,
        min_timepoint=min_timepoint,
        max_timepoint=stabilization_timepoint + time_delta,
        max_age=max_age
    )

    if retrain_beta:
        beta_params_age_optimizer(
            time_delta=time_delta,
            df_risk_factors=df_risk_factors,
            df_incidence=df_incidence,
            df_prevalence=df_prevalence,
            df_reassessment=df_reassessment,
            baseline_timepoint=baseline_timepoint,
            stabilization_timepoint=stabilization_timepoint,
            max_age=max_age
        )
    
    time_delta_tag = get_time_delta_tag(time_delta)
    with open(
        get_data_path(f"processed_data/{time_delta_tag}/config.json"), "r", encoding="utf-8"
    ) as f:
        params = json.load(f)["incidence"]["parameters"]

    β_risk_factors = {
        "fam_history": {
            "β_fhx_0": BETA_FHX_0,
            "β_fhx_age": params["β_fam_hist"]["β_fhx_age"]
        },
        "abx": {
            "β_abx_0": BETA_ABX_0,
            "β_abx_age": params["β_abx"]["β_abx_age"],
            "β_abx_dose": BETA_ABX_DOSE
        }
    }

    # Fill in the corrections in the predictions dataframe
    df_occ_pred = pd.read_csv(
        get_data_path(f"processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv"),
        parse_dates=["timepoint"]
    )
    df = df_occ_pred.astype({"alpha_incidence": float, "alpha_prevalence": float})
    max_calibrated_timepoint = stabilization_timepoint + time_delta
    mask = df["timepoint"].between(baseline_timepoint - time_delta, max_calibrated_timepoint) & (df["age"] <= max_age)

    df.loc[mask, "alpha_prevalence"] = df.loc[mask].apply(
        lambda x: calibrate_asthma_prevalence(
            timepoint=x["timepoint"],
            sex=x["sex"],
            age=x["age"],
            df_risk_factors=df_risk_factors,
            df_prevalence=df_prevalence
        )["α"], axis=1
    )

    # Split the ages so that age and time move forward together
    df = split_ages(
        df, time_delta, TIME_DELTA_OD, []
    )

    mask = df["timepoint"].between(baseline_timepoint, max_calibrated_timepoint) & (df["age"] < max_age + 1)
    df.loc[mask, "alpha_incidence"] = df.loc[mask].apply(
        lambda x: calibrate_asthma_incidence(
            timepoint=x["timepoint"],
            sex=x["sex"],
            age=x["age"],
            df_risk_factors=df_risk_factors,
            df_incidence=df_incidence,
            df_prevalence=df_prevalence,
            time_delta=time_delta,
            β_risk_factors=β_risk_factors,
            min_timepoint=min_timepoint
        )["α"], axis=1
    )

    # Set incidence = prevalence for age = 3
    mask = mask & (df["timepoint"] >= BASELINE_TIMEPOINT) & (df["age"] == MIN_ASTHMA_AGE)
    df.loc[mask, "alpha_incidence"] = df.loc[mask, "alpha_prevalence"]

    # Convert the ages back to integers
    df = convert_age_to_int(
        df, 
        {
            "incidence": "first",
            "prevalence": "first",
            "alpha_incidence": "mean",
            "alpha_prevalence": "first"
        },
        ["timepoint", "sex"]
    )

    # Hold the corrections constant after the last calibrated timepoint
    columns = ["alpha_incidence", "alpha_prevalence"]
    df[columns] = df[columns].where(df["timepoint"] <= max_calibrated_timepoint)
    df[columns] = df.sort_values("timepoint").groupby(["sex", "age"])[columns].ffill()

    df.to_csv(
        get_data_path(f"processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv"),
        index=False
    )

    
if __name__ == "__main__":
    parser = get_parser()
    args = next(g for g in parser._action_groups if g.title == "ARGUMENTS")
    args.add_argument(
        "-r",
        "--retrain-beta",
        dest="retrain_beta",
        required=False,
        action="store_true",
        help="""
            If set, re-run the fit for the β_risk_factors. Otherwise, load the saved parameters
            from a json file.
        """
    )
    args = parser.parse_args()
    logger.message(
        f"Calibrating the asthma occurrence model. Retrain beta parameters? {args.retrain_beta}"
    )
    generate_occurrence_calibration_data(
        retrain_beta=args.retrain_beta,
        time_delta=TimeDelta(iso_string=args.time_delta)
    )