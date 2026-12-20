.. _occurrence-model:

========================
Asthma Occurrence Model
========================

This document describes the asthma occurrence model, which is used to predict the incidence and
prevalence of asthma in British Columbia. The model is divided into two parts:

.. list-table::
   :widths: 33 67
   :header-rows: 1

   * - Model
     - Description
   * - :ref:`occurrence-model-1`
     - A :ref:`Generalized Linear Model <generalized-linear-models>` that predicts asthma incidence
       and prevalence based on age, sex, and timepoint.
   * - :ref:`occurrence-model-2`
     - A model that incorporates risk factors such as family history and
       antibiotic use during infancy to predict asthma incidence and prevalence, along with the
       results from the first model.


.. _occurrence-model-1:

Occurrence Model 1: Crude Occurrence
=====================================

In the first model, we will use data collected from the ``BC Ministry of Health`` on the
incidence and prevalence of asthma in British Columbia. We will use this data to fit a 
:ref:`Generalized Linear Model <generalized-linear-models>` to predict the incidence and prevalence of asthma
based on the age, sex, and timepoint. However, asthma occurrence doesn't just depend on someone's age or
sex, but it also depends on risk factors such as family history and antibiotic use during
infancy. We will address these in the second model: :ref:`occurrence-model-2`.

Datasets
*****************

The BC Ministry of Health Administrative Dataset contains asthma incidence and prevalence data
for the years ``2000-2019``, in 5-year age intervals. 

The data is formatted as follows:

.. raw:: html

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
        <td><code class="notranslate">year</code></td>
        <td>
          <code class="notranslate">int</code>
        </td>
        <td>
          format <code>XXXX</code>, e.g <code>2000</code>, range <code>[2000, 2019]</code>
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">age</code></td>
        <td>
          <code class="notranslate">int</code>
        </td>
        <td>
          The midpoint of the age group, e.g. 3 for the age group 1-5 years
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">sex</code></td>
        <td>
          <code class="notranslate">int</code>
        </td>
        <td>
          1 = Female, 2 = Male
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">incidence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The incidence of asthma in BC for a given year, age group, and sex
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">prevalence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The prevalence of asthma in BC for a given year, age group, and sex
        </td>
      </tr>
    </tbody>
    </table>

The ``incidence`` is defined for a given year, age group, and sex (in BC):

.. math::

    y_{\text{inc}}
        := \dfrac{
            \text{# people diagnosed with asthma during the year}
        }{
            \text{# people who did not have asthma at beginning of year}
        }

and the ``prevalence`` is defined for a given year, age group, and sex (in BC):

.. math::

    y_{\text{prev}}
        := \dfrac{
            \text{# people living with asthma during the year}
        }{
            \text{# people in the population at the beginning of the year}
        }


Assumptions
****************

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Assumption
     - Description
   * - **Age**
     - The training data contains 5-year age bands up to a maximum midpoint of 63 years.
       For ages :math:`> 63`, incidence and prevalence are assumed to remain constant at the
       rates predicted for age 63.
   * - **Timepoint**
     - Incidence and prevalence trends are predicted for all timepoints using the
       fitted GLM. At runtime, the timepoint is capped at ``2026-01-01`` so that incidence and
       prevalence remain constant at the ``2026`` rates for all subsequent timepoints.


Model: Generalized Linear Model
****************************************************

Since our model projects into the future, we would like to be able to extend this data beyond
``2019``. Our model also makes predictions at customized age intervals, not 5-year age intervals.
To obtain these projections, we use a :ref:`Generalized Linear Model <generalized-linear-models>`
with a :ref:`Poisson Distribution with Log Link <glm-example-poisson-log-link>`.

Probability Distribution
---------------------------------------

.. math::

    P(Y = y) = p(y; \mu^{(i)}) = \dfrac{(\mu^{(i)})^{y} ~ e^{-\mu^{(i)}}}{y!}


.. info:: Probability Distribution: Poisson
  :collapsible:

  When fitting a ``GLM``, first you must choose a distribution for the ``response variable``. In our
  case, the response variable is the asthma prevalence or incidence. Incidence and prevalence are
  counts of the number of people diagnosed with asthma and the number of people with asthma,
  respectively, in a given time interval (a year, in our case). Since these are counts, we need a
  discrete probability distribution. The ``Poisson distribution`` is a good choice for our data.


Link Function
-----------------

.. math::

    \log(\phi^{(i)}) = \eta^{(i)}

.. info:: Link Function: Log Link
  :collapsible:

  We also need to choose a ``link function``. Recall that the link function :math:`g(\mu^{(i)})`
  is used to relate the mean to the predicted value :math:`\eta^{(i)}`:

  .. math::

    g(\mu^{(i)}) &= \eta^{(i)} \\
    \mu^{(i)} &= E(Y | X = x^{(i)})

  How do we choose a link function? Well, we are free to choose any link function we like, but there
  are some constraints. For example, in the Poisson distribution, the mean is always positive.
  However, :math:`\eta^{(i)}` can be any real number. Therefore, we need a link function that maps
  positive numbers to real numbers. The ``log link function`` is a good choice for this:

  .. math::

    g(\mu^{(i)}) = \log(\mu^{(i)}) = \eta^{(i)}


Formula
-----------------

Now that we have our distribution and link function, we need to decide on a formula for the
linear predictor, :math:`\eta^{(i)} = \log(\phi^{(i)})`. The log link means we are modelling
:mref:`\log(\phi_{\text{inc}}) <phi-inc>` for incidence and
:mref:`\log(\phi_{\text{prev}}) <phi-prev>` for prevalence.
We are permitted to use linear combinations of functions of the features in our dataset.

Incidence
^^^^^^^^^^

Let's start with ``incidence``. We want a formula using ``age``, ``sex``, and ``timepoint``.
Since asthma depends on factors such as pollution and antibiotic use, and these factors change
over time, it follows that asthma incidence should depend on the timepoint. Antibiotic use
also depends on age, so we should include age in our formula. Finally, there is a sex difference
in asthma incidence, so we should include sex in our formula.

.. TODO: Why was this formula chosen?


.. math::

    \log(:anchor:`phi-inc` \phi_{\text{inc}}^{(i)}) = \beta_0 + \beta_{\text{sex}} \cdot s^{(i)} 
      + \beta_{\text{time}} \cdot t^{(i)} + \beta_{\text{time,sex}} \cdot t^{(i)} \cdot s^{(i)}
      + \sum_{k=1}^{5} \left(
          \beta_{\text{age},k} \cdot (a^{(i)})^k + \beta_{\text{age,sex},k} \cdot (a^{(i)})^k \cdot s^{(i)}
        \right)


where:

.. list-table::
   :class: long-table
   :header-rows: 1

   * - Variable
     - Description
     - Indices
     - Term
   * - :mref:`\phi_{\text{inc}}^{(i)} <phi-inc>`
     - predicted incidence for individual :math:`i`
     -
     -
   * - :math:`a^{(i)}`
     - the age of individual :math:`i`
     -
     -
   * - :math:`t^{(i)}`
     - the timepoint of individual :math:`i`
     -
     -
   * - :math:`s^{(i)}`
     - the sex of individual :math:`i`
     -
     -
   * - :math:`\beta_0`
     - intercept
     -
     - :math:`1`
   * - :math:`\beta_{\text{sex}}`
     - sex main effect
     -
     - :math:`s^{(i)}`
   * - :math:`\beta_{\text{time}}`
     - timepoint main effect
     -
     - :math:`t^{(i)}`
   * - :math:`\beta_{\text{time,sex}}`
     - timepoint :math:`\times` sex interaction
     -
     - :math:`t^{(i)} \cdot s^{(i)}`
   * - :math:`\beta_{\text{age},k}`
     - age polynomial terms
     - :math:`k \in \{1, \ldots, 5\}`
     - :math:`(a^{(i)})^k`
   * - :math:`\beta_{\text{age,sex},k}`
     - age :math:`\times` sex interaction terms
     - :math:`k \in \{1, \ldots, 5\}`
     - :math:`(a^{(i)})^k \cdot s^{(i)}`



There are :math:`4 + 5 + 5 = 14` coefficients in the incidence model.

.. info:: Math: Incidence Formula
  :collapsible:

  Using a more compact notation, we can express the incidence model as follows:

  .. math::

      \log(\phi_{\text{inc}}^{(i)}) = 
          \sum_{m=0}^1 \beta_{01m} \cdot t^{(i)} \cdot (s^{(i)})^m +
          \sum_{k=0}^{5} \sum_{m=0}^{1} \beta_{k0m} \cdot (a^{(i)})^k \cdot (s^{(i)})^m


  where :math:`\beta_{k\ell m}` is the coefficient for the feature
  :math:`(a^{(i)})^k \cdot (t^{(i)})^{\ell} \cdot (s^{(i)})^m`



Prevalence
^^^^^^^^^^^

Next we have the ``prevalence``. We again want a formula using ``age``, ``sex``, and ``timepoint``.
Since asthma prevalence depends on the number of people who have asthma, and this number changes
over time, we should include timepoint in our formula. Asthma prevalence also depends on age,
so we should include age in our formula. Finally, there is a sex difference
in asthma incidence and hence prevalence, so we should include sex in our formula.


.. math::

    \begin{align}
        :anchor:`phi-prev` \log(\phi_{\text{prev}}^{(i)}) &= \beta_0 + \beta_{\text{sex}} \cdot s^{(i)} \\
        &+ \sum_{k=1}^{5} \left( 
            \beta_{\text{age},k} \cdot (a^{(i)})^k 
            + \beta_{\text{age,sex},k} \cdot (a^{(i)})^k  \cdot s^{(i)}  
        \right) \\
        &+ \sum_{\ell=1}^{2} \left( \beta_{\text{time},\ell} \cdot (t^{(i)})^\ell + \beta_{\text{time,sex},\ell} \cdot (t^{(i)})^\ell \cdot s^{(i)} \right) \\
        &+ \sum_{\ell=1}^{2} \sum_{k=1}^{5} \left( \beta_{\text{age,time},k,\ell} \cdot (a^{(i)})^k  \cdot (t^{(i)})^\ell
        + \beta_{\text{age,time,sex},k,\ell} \cdot (a^{(i)})^k  \cdot (t^{(i)})^\ell \cdot s^{(i)} \right)
    \end{align}


where:

.. list-table::
   :class: long-table
   :header-rows: 1

   * - Variable
     - Description
     - Indices
     - Term
   * - :mref:`\phi_{\text{prev}}^{(i)} <phi-prev>`
     - predicted prevalence for individual :math:`i`
     -
     -
   * - :math:`a^{(i)}`
     - the age of individual :math:`i`
     -
     -
   * - :math:`t^{(i)}`
     - the timepoint of individual :math:`i`
     -
     -
   * - :math:`s^{(i)}`
     - the sex of individual :math:`i`
     -
     -
   * - :math:`\beta_0`
     - intercept
     -
     - :math:`1`
   * - :math:`\beta_{\text{sex}}`
     - sex main effect
     -
     - :math:`s^{(i)}`
   * - :math:`\beta_{\text{age},k}`
     - age polynomial terms
     - :math:`k \in \{1, \ldots, 5\}`
     - :math:`(a^{(i)})^k`
   * - :math:`\beta_{\text{age,sex},k}`
     - age :math:`\times` sex interactions
     - :math:`k \in \{1, \ldots, 5\}`
     - :math:`(a^{(i)})^k \cdot s^{(i)}`
   * - :math:`\beta_{\text{time},\ell}`
     - timepoint polynomial terms
     - :math:`\ell \in \{1, 2\}`
     - :math:`(t^{(i)})^\ell`
   * - :math:`\beta_{\text{time,sex},\ell}`
     - timepoint :math:`\times` sex interactions
     - :math:`\ell \in \{1, 2\}`
     - :math:`(t^{(i)})^\ell \cdot s^{(i)}`
   * - :math:`\beta_{\text{age,time},k,\ell}`
     - age :math:`\times` timepoint interactions
     - :math:`k \in \{1, \ldots, 5\}`, :math:`\ell \in \{1, 2\}`
     - :math:`(a^{(i)})^k \cdot (t^{(i)})^\ell`
   * - :math:`\beta_{\text{age,time,sex},k,\ell}`
     - age :math:`\times` timepoint :math:`\times` sex interactions
     - :math:`k \in \{1, \ldots, 5\}`, :math:`\ell \in \{1, 2\}`
     - :math:`(a^{(i)})^k \cdot (t^{(i)})^\ell \cdot s^{(i)}`

There are :math:`(1 + 1 + 5 + 5) + (2 + 2 + 10 + 10) = 36` coefficients in the prevalence model.

.. info:: Math: Prevalence Formula
  :collapsible:

  Using a more compact notation, the prevalence formula can be written as:

  .. math::

      \log(\phi^{(i)}) = \sum_{k=0}^{5} \sum_{\ell=0}^2 \sum_{m=0}^1 \beta_{k \ell m} 
          \cdot (a^{(i)})^k \cdot (t^{(i)})^{\ell} \cdot (s^{(i)})^m

  where :math:`\beta_{k\ell m}` is the coefficient for the feature
  :math:`(a^{(i)})^k \cdot (t^{(i)})^{\ell} \cdot (s^{(i)})^m`


Processed Data
*****************

The processed data produced by this model is stored in ``asthma_occurrence_predictions.csv``
(under the ``time_delta_<days>`` directory, where ``<days>`` is the number of days in the
simulation's time step — e.g. ``time_delta_365`` for yearly intervals). The data contains predicted asthma incidence and
prevalence at 1-year age intervals, for each timepoint and sex. The variables are:

.. raw:: html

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
        <td><code class="notranslate">timepoint</code></td>
        <td><code class="notranslate">datetime</code></td>
        <td>
          The start of the time interval, e.g. <code>2024-01-01</code>
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">sex</code></td>
        <td><code class="notranslate">str</code></td>
        <td>
          <code class="notranslate">"F"</code> = Female,
          <code class="notranslate">"M"</code> = Male
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">age</code></td>
        <td><code class="notranslate">int</code></td>
        <td>
          Age in years
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">incidence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          Predicted asthma incidence for the given time interval, age, and sex.
          Used as \(\phi_{\text{inc}}\) in <a href="#occurrence-model-2">Model 2</a>.
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">prevalence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          Predicted asthma prevalence for the given time interval, age, and sex.
          Used as \(\phi_{\text{prev}}\) in <a href="#occurrence-model-2">Model 2</a>.
        </td>
      </tr>
    </tbody>
  </table>


.. _occurrence-model-2:

Occurrence Model 2: Risk Factors
=================================

:ref:`Model 1 <occurrence-model-1>` produces incidence / prevalence predictions for each
age, sex, and timepoint, but it does not account for individual risk factors within those strata.
In reality, individuals differ in ways that affect their asthma risk — most notably whether a parent
has asthma, and whether they received antibiotics in early life. :ref:`Model 2 <occurrence-model-2>`
builds on :ref:`Model 1 <occurrence-model-1>` by incorporating these risk factors, so that the
simulation can assign each agent an individualised probability of asthma incidence or prevalence
rather than a population average.

This is done in two phases:

.. md-tab-set::
    :class: lp-tab-set
    :name: ref_this_tab_set

    .. md-tab-item:: **1. Data Generation** (run once, before simulation)

        For every combination of age,
        sex, and timepoint, a calibration term :math:`\alpha` is computed that ensures the
        population-weighted average of the risk-factor-adjusted probabilities still matches the
        target rates :mref:`\phi_{\text{prev}} <phi-prev>` and :mref:`\phi_{\text{inc}} <phi-inc>`
        from :ref:`Model 1 <occurrence-model-1>`.

        Within the data generation phase, there is a fixed order of operations across 3 steps.
        Computing :math:`\alpha` requires knowing :math:`\log(\omega_{\text{fhx}})` and
        :math:`\log(\omega_{\text{abx}})` for each risk factor combination :math:`\lambda` at each
        (age, sex, timepoint) stratum, since these determine the individual-level probabilities that must be
        population-weighted to match the :ref:`Model 1 <occurrence-model-1>` targets
        :mref:`\phi_{\text{prev}} <phi-prev>` and :mref:`\phi_{\text{inc}} <phi-inc>`. The log-odds
        ratios depend on age-dependent slope parameters :math:`\beta_{\lambda,\text{age}}`, which
        are known from the literature for prevalence but must be estimated for incidence — which
        creates the following sequence:

        1. **Prevalence Calibration:** 
            The age-dependent odds ratio beta coefficients
            (:math:`\beta_{\text{fhx,age}}`, :math:`\beta_{\text{abx,age}}`) for prevalence are
            derived directly from the literature, so :math:`\log(\omega_{\text{fhx}})` and
            :math:`\log(\omega_{\text{abx}})` are fully determined at each age. 
            ``Broyden-Fletcher-Goldfarb-Shanno (BFGS)`` then solves for :math:`\alpha_{\text{prev}}`
            per stratum as the value that makes the population-weighted average of the individual
            prevalence probabilities match the :ref:`Model 1 <occurrence-model-1>` target
            :mref:`\phi_{\text{prev}} <phi-prev>`.

        2. **Incidence** :math:`\beta_{\lambda,\text{age}}` **Estimation:**
            Because no published studies provide age-dependent odds ratio slopes for incidence,
            these are estimated by optimisation
            under two constraining assumptions: the intercept :math:`\beta_0` and antibiotic dose
            coefficient :math:`\beta_{\text{abx,dose}}` in the incidence odds ratio equations are inherited
            directly from the prevalence values and held fixed — only the age slopes
            :math:`\beta_{\text{fhx,age}}` and :math:`\beta_{\text{abx,age}}` are free to vary; and
            the prevalence and incidence family history odds ratios are equal at age 3. This
            second assumption is guaranteed because both family history equations share the beta
            coefficient :math:`\beta_{\text{fhx,0}}`, and the family history age term is zero at
            age 3. The antibiotic age term is not zero at age 3, so the prevalence and incidence
            antibiotic odds ratios are not equal there. The optimiser is initialised from the
            prevalence beta coefficients and finds the age coefficients that simultaneously
            satisfy two conditions: 

            (i) the average incidence across risk factor combinations :math:`\lambda`, weighted
                by the probability :math:`p(\lambda \mid A = 0, t-1)` that an agent without asthma
                at the previous timepoint has risk factor combination :math:`\lambda`, matches
                :mref:`\phi_{\text{inc}} <phi-inc>` from :ref:`Model 1 <occurrence-model-1>` in each
                (age, sex, timepoint) stratum; and
            (ii) the odds ratios implied by the :ref:`contingency tables <optimizing-beta-parameters>`
                 simulated forward one timepoint from the calibrated prevalence distribution at age
                 :math:`t-1` match the literature-derived prevalence odds ratios across age groups.
                
            The converged :math:`\beta` coefficients are saved to ``occurrence_calibration_parameters.json``.

        3. **Incidence Calibration:** 
            With the estimated :math:`\beta_{\lambda,\text{age}}` coefficients
            from **Step 2**, :math:`\log(\omega_{\text{fhx}})` and :math:`\log(\omega_{\text{abx}})` for
            incidence are fully determined. BFGS then solves for :math:`\alpha_{\text{inc}}` per
            stratum: the value that makes the population-weighted average of the at-risk incidence
            probabilities match the :ref:`Model 1 <occurrence-model-1>` target :mref:`\phi_{\text{inc}} <phi-inc>`.

    .. md-tab-item::  **2. Simulation** (at runtime)

        Each agent's individual risk factors are combined with
        :math:`\alpha` from the lookup table to produce a personalised asthma probability on every
        simulated timepoint of life. 





The diagram below summarises how the components relate, from the :ref:`Model 1 <occurrence-model-1>`
targets through the calibration steps to the personalised probabilities used at runtime.

.. md-mermaid::

    ---
    config:
      flowchart:
        wrappingWidth: 450
        padding: 5
    ---

    flowchart TD
        M1["<b>Model 1 Predicted Occurrence</b><br/>$$\phi_{\text{prev}} \text{ and } \phi_{\text{inc}}$$"]
        LIT["<b>Literature ORs (prevalence)</b>"]

        subgraph OFFLINE["Data generation (run once)"]
            direction TB
            S1["<b>Step 1 — Prevalence Calibration</b><br/>
            $$\varphi_{\text{prev}} = \sum_{\lambda} p(\lambda) \sigma(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha) $$"]
            S2["<b>Step 2 — Incidence β_age Estimation</b><br/>optimise $$\quad \beta_{fhx_{age}}, \beta_{abx_{age}}$$"]
            S3["<b>Step 3 — Incidence Calibration</b><br/>
            $$\varphi_{\text{inc}} = \sum_\lambda p(\lambda \mid A = 0, t-1) \cdot \varphi_{\text{inc},\lambda}$$"]
            S1 -->|"calibrated prevalence at age $$~ t-1$$"| S2
            S2 -->|"$$\beta_{fhx_{age}}, \beta_{abx_{age}}$$"| S3
        end

        direction LR
        SIMP["<b>Simulation: Prevalence</b><br/>
        $$\text{logit}(\varphi_{\text{prev}}) = \text{logit}(\phi_{\text{prev}}) + \log(\omega_{\text{fhx}}) + \log(\omega_{\text{abx}}) - \alpha_{\text{prev}}$$
        "]
        SIMI["<b>Simulation: Incidence</b><br/>
        $$\text{logit}(\varphi_{\text{inc}}) = \text{logit}(\phi_{\text{inc}}) + \log(\omega_{\text{fhx}}) + \log(\omega_{\text{abx}}) - \alpha_{\text{inc}}$$
        "]

        M1 -->|"$$\phi_{\text{prev}}$$"| S1
        LIT --> S1
        M1 -->|"$$\phi_{\text{inc}}$$ target + literature prevalence ORs"| S2
        M1 -->|"$$\phi_{\text{inc}}$$"| S3
        S1 -->|"$$\alpha_{\text{prev}}$$"| SIMP
        S3 -->|"$$\alpha_{\text{inc}}$$"| SIMI
        M1 -->|"$$\phi_{\text{inc}}$$"| SIMI
        M1 -->|"$$\phi_{\text{prev}}$$"| SIMP
        S3 ~~~ SIMP
        S3 ~~~ SIMI

        classDef target fill:#e3f2fd,stroke:#1565c0,color:#0d2b45;
        classDef lit fill:#fff3e0,stroke:#e65100,color:#3a2400;
        classDef sim fill:#e8f5e9,stroke:#2e7d32,color:#10300f;
        class M1 target;
        class LIT lit;
        class SIMP sim;
        class SIMI sim;


Model: Risk Factors
******************************

We want to incorporate the effects of family history and antibiotic use on asthma incidence and
prevalence.

.. raw:: html

  <table class="table">
    <thead>
      <tr>
          <th>Risk Factor</th>
          <th>Values</th>
          <th>Description</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Family History</td>
        <td>
          A value in <code class="notranslate">{0, 1}</code>
        </td>
        <td>
          <code class="notranslate">1</code>: at least one parent has asthma<br>
          <code class="notranslate">0</code>: neither parent has asthma
        </td>
      </tr>
      <tr>
        <td>Antibiotic Dose</td>
        <td>
          An integer in <code class="notranslate">[0, 3]</code>
        </td>
        <td>
          This variable represents the number of courses of antibiotics taken during the first
          year of life. The maximum value is 3, since the likelihood of taking more than 3 courses
          of antibiotics in the first year of life is very low. The upper value of 3 indicates
          3 or more courses of antibiotics taken during the first year of life.
        </td>
      </tr>
    </tbody>
    </table>

Before we begin, let us define some terms. We have two risk factors we are interested in:
family history and antibiotic use. There are :math:`2 * 4 = 8` possible combinations of these two
risk factors:


.. raw:: html

  <table class="table">
    <thead>
      <tr>
          <th>&lambda;</th>
          <th>Family History</th>
          <th>Antibiotic Dose</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code class="notranslate">0</code></td>
        <td><code class="notranslate">0</code></td>
        <td><code class="notranslate">0</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">1</code></td>
        <td><code class="notranslate">1</code></td>
        <td><code class="notranslate">0</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">2</code></td>
        <td><code class="notranslate">0</code></td>
        <td><code class="notranslate">1</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">3</code></td>
        <td><code class="notranslate">1</code></td>
        <td><code class="notranslate">1</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">4</code></td>
        <td><code class="notranslate">0</code></td>
        <td><code class="notranslate">2</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">5</code></td>
        <td><code class="notranslate">1</code></td>
        <td><code class="notranslate">2</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">6</code></td>
        <td><code class="notranslate">0</code></td>
        <td><code class="notranslate">3</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">7</code></td>
        <td><code class="notranslate">1</code></td>
        <td><code class="notranslate">3</code></td>
      </tr>
    </tbody>
    </table>

.. info:: Math: Risk Factor Notation
  :collapsible:

  We can represent each combination as a vector of the form:

  .. math::

    \begin{bmatrix}
      f_{\lambda} \\
      d_{\lambda}
    \end{bmatrix}

  where :math:`f_{\lambda}` is the family history and :math:`d_{\lambda}` is the antibiotic dose.


The effect of each risk factor on asthma risk is expressed as an **odds ratio (OR)** sourced
from external published studies. An odds ratio of :math:`\omega` means that a person with the
risk factor has :math:`\omega` times the odds of having asthma compared to a person without it.

.. info:: Math: Odds Ratio Definition
  :collapsible:

  We define the odds ratio for a given risk factor as:

  .. math::

    \omega(r=k) = \dfrac{
      P(A = 1 \mid r = k) \,/\, P(A = 0 \mid r = k)
    }{
      P(A = 1 \mid r = 0) \,/\, P(A = 0 \mid r = 0)
    }

  where :math:`A` is the asthma incidence or prevalence and :math:`r` is the risk factor. Each
  :math:`P(A = 1 \mid r) \,/\, P(A = 0 \mid r)` is the odds of asthma given :math:`r`.


We work in log-odds (logit) space rather than probability space because log-odds are additive:
if the risk factors don't interact, the combined effect is simply the sum of their individual
log-odds contributions. Because the odds ratios of non-interacting risk factors are multiplicative,
their logarithms are additive:

.. math::

  \log(\omega_{\lambda}) = \log(\omega_{\text{fhx}}) + \log(\omega_{\text{abx}})


.. info:: Math: Combining Odds Ratios
  :collapsible:

  To combine odds ratios, we have:

  .. math::

    \omega_{\lambda} &= \omega(f = f_{\lambda}, d = d_{\lambda}) \\
    &= \dfrac{
        P(A = 1 \mid f = f_{\lambda}, d = d_{\lambda}) / P(A = 0 \mid f = f_{\lambda}, d = d_{\lambda})
    }{P(A = 1 \mid f = 0, d = 0) / P(A = 0 \mid f = 0, d = 0)}

  Multiplying the top and bottom by the odds of asthma for :math:`f = 0, d = d_{\lambda}` splits
  this into two ratios:

  .. math::

    \omega_{\lambda} &= \dfrac{
        P(A = 1 \mid f = f_{\lambda}, d = d_{\lambda}) / P(A = 0 \mid f = f_{\lambda}, d = d_{\lambda})
    }{
        P(A = 1 \mid f = 0, d = d_{\lambda}) / P(A = 0 \mid f = 0, d = d_{\lambda})
    } \cdot \\
    & \dfrac{
        P(A = 1 \mid f = 0, d = d_{\lambda}) / P(A = 0 \mid f = 0, d = d_{\lambda})
    }{
        P(A = 1 \mid f = 0, d = 0) / P(A = 0 \mid f = 0, d = 0)
    }

  We assume that family history and antibiotic exposure do not interact: having a parent with
  asthma raises a child's risk by the same relative amount whether or not they had antibiotics.
  Antibiotics don't make family history matter more or less. That is, the first ratio is the same
  at every antibiotic dose:

  .. math::

    \dfrac{
        P(A = 1 \mid f = f_{\lambda}, d = d_{\lambda}) / P(A = 0 \mid f = f_{\lambda}, d = d_{\lambda})
    }{
        P(A = 1 \mid f = 0, d = d_{\lambda}) / P(A = 0 \mid f = 0, d = d_{\lambda})
    }
    =
    \dfrac{
        P(A = 1 \mid f = f_{\lambda}, d = 0) / P(A = 0 \mid f = f_{\lambda}, d = 0)
    }{
        P(A = 1 \mid f = 0, d = 0) / P(A = 0 \mid f = 0, d = 0)
    }

  Applying this to the first ratio:

  .. math::

    \omega_{\lambda} &= \dfrac{
        P(A = 1 \mid f = f_{\lambda}, d = 0) / P(A = 0 \mid f = f_{\lambda}, d = 0)
    }{
        P(A = 1 \mid f = 0, d = 0) / P(A = 0 \mid f = 0, d = 0)
    } \cdot \\
    & \dfrac{
        P(A = 1 \mid f = 0, d = d_{\lambda}) / P(A = 0 \mid f = 0, d = d_{\lambda})
    }{
        P(A = 1 \mid f = 0, d = 0) / P(A = 0 \mid f = 0, d = 0)
    } \\
    &= \omega(f = f_{\lambda}) \cdot \omega(d = d_{\lambda})

  where :math:`\omega(f = f_{\lambda})` is the odds ratio for family history with no antibiotic
  exposure, and :math:`\omega(d = d_{\lambda})` is the odds ratio for antibiotic dose
  :math:`d_{\lambda}` with no family history. These match the adjusted odds ratios reported in
  :cite:`patrick2020` and :cite:`lee2024`.

  Since these are multiplicative, the log of the odds ratios is additive:

  .. math::

    \log(\omega_{\lambda}) = \log(\omega(f = f_{\lambda})) +
      \log(\omega(d = d_{\lambda}))


.. _occurrence-model-2-prevalence:

Prevalence
--------------------------------------------

Applying individual risk factor odds ratios directly to the :ref:`Model 1 <occurrence-model-1>` log-odds would shift the
population-weighted average probability away from the target :mref:`\phi_{\text{prev}} <phi-prev>`. The calibration
term :math:`\alpha` corrects for this: it is a single scalar per (age, sex, timepoint) stratum that
shifts the baseline log-odds so that the population-weighted average of
:mref:`\varphi_{\text{prev}} <varphi-prev>` across all 8 risk factor combinations matches
:mref:`\phi_{\text{prev}} <phi-prev>`. It plays the same role as an intercept correction in a
regression model.

The predicted prevalence for an individual agent is:

.. math::

    \texttip{:anchor:`varphi-prev` \varphi_{\text{prev}}^{(i)}}{
      predicted prevalence for individual agent
    } 
    = \sum_{\lambda} \texttip{p(\lambda)}{probability of risk factor combination :math:`\lambda`} 
    \texttip{\varphi_{\lambda}^{(i)}}{predicted prevalence for risk factor combination :math:`\lambda`}


where :mref:`\varphi_{\lambda}^{(i)} <varphi-prev-lambda>` is given by:

.. math::

  \text{logit}(\texttip{:anchor:`varphi-prev-lambda` \varphi_{\lambda}^{(i)}}{
    predicted prevalence for risk factor combination :math:`\lambda`
  })
  = \text{logit}(\texttip{\phi_{\text{prev}}^{(i)}}{
    predicted prevalence from :ref:`Model 1 <occurrence-model-1>` for individual agent
  }) 
  + \log(\omega_{\text{fhx}}) 
  + \log(\omega_{\text{abx}}) 
  - \texttip{\alpha}{correction term}


.. list-table::
   :class: long-table
   :widths: 20 18 12 50
   :header-rows: 1

   * - Variable
     - Domain
     - Role
     - Description
   * - :mref:`\varphi_{\text{prev}}^{(i)} <varphi-prev>`
     - probability :math:`\in [0, 1]`
     - Output
     - predicted asthma prevalence for an individual agent; we want this to be as close as
       possible to the prevalence from :ref:`Model 1 <occurrence-model-1>`, :mref:`\phi_{\text{prev}} <phi-prev>`.
   * - :math:`p(\lambda)`
     - probability :math:`\in [0, 1]`
     - Input
     - the probability of the risk factor combination indexed by :math:`\lambda`
   * - :mref:`\varphi_{\lambda}^{(i)} <varphi-prev-lambda>`
     - probability :math:`\in [0, 1]`
     - Intermediate
     - the predicted asthma incidence or prevalence from the model for the risk factor combination
       indexed by :math:`\lambda`
   * - :mref:`\phi_{\text{prev}}^{(i)} <phi-prev>`
     - probability :math:`\in [0, 1]`
     - Input
     - predicted prevalence from :ref:`Model 1 <occurrence-model-1>` for this individual agent;
       depends only on age, sex, and timepoint.
   * - :math:`\log(\omega_{\text{fhx}})`
     - log-odds :math:`\in \mathbb{R}`
     - Input
     - log-odds ratio for family history of asthma; from :cite:`patrick2020`
   * - :math:`\log(\omega_{\text{abx}})`
     - log-odds :math:`\in \mathbb{R}`
     - Input
     - log-odds ratio for antibiotic exposure in infancy; from :cite:`lee2024`
   * - :math:`\alpha`
     - log-odds :math:`\in \mathbb{R}`
     - Intermediate
     - per-stratum correction / calibration term for incidence; looked up from
       ``asthma_occurrence_predictions.csv`` at runtime


.. info:: Math: Prevalence Formula
  :collapsible:

  Solving for :mref:`\varphi^{(i)}_{\lambda} <varphi-prev-lambda>`:

  .. math::

    \sigma^{-1}(\varphi_{\lambda}^{(i)}) &= \sigma^{-1}(\phi^{(i)}) + \log(\omega(f = f_{\lambda})) 
    + \log(\omega(d = d_{\lambda})) - \alpha \\
    \sigma(\sigma^{-1}(\varphi_{\lambda}^{(i)})) &= \sigma\left(\sigma^{-1}(\phi^{(i)}) + \log(\omega(f = f_{\lambda})) 
    + \log(\omega(d = d_{\lambda})) - \alpha\right) \\
    \varphi_{\lambda}^{(i)} &= \sigma\left(\beta_{\phi} + \log(\omega(f = f_{\lambda}) \cdot \omega(d = d_{\lambda})) - \alpha\right) \\
    &= \sigma\left(\beta_{\phi} + \log(\omega(f = f_{\lambda},  d = d_{\lambda})) - \alpha\right) \\
    &= \sigma\left(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha\right)

  where :math:`\sigma(x)` is the :ref:`logistic function <logistic>`,
  :math:`\sigma^{-1}(x)` is the :ref:`logit function <logit>`, and
  :math:`\beta_{\phi} = \sigma^{-1}(\phi^{(i)})` is determined by the output of 
  :ref:`Model 1 <occurrence-model-1>`.


Age-dependent Odds Ratios for Prevalence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For prevalence, all odds ratio coefficients — including the age-dependent slopes — are fully
determined by the literature before calibration runs. The log-odds ratios for each risk factor are
age-dependent — their functional forms and fixed coefficients are derived from external published
studies. 

Antibiotic Exposure
~~~~~~~~~~~~~~~~~~~~

The antibiotic log-odds ratio was derived in :cite:`lee2024` using a random effects
meta-regression model. It applies only to children aged 7 or under who received antibiotics
in infancy, and is zero otherwise:

.. math::

  \log(\omega(d_{\lambda})) =
    \begin{cases}
      \beta_{\text{abx}_0} +
      \beta_{\text{abx}_\text{age}} \cdot \min(a^{(i)}, 7) +
      \beta_{\text{abx}_\text{dose}}  \cdot \min(d^{(i)}, 3)
      & d^{(i)} > 0 \text{ and } a^{(i)} \leq 7 \\[6pt]
      0 & \text{otherwise}
    \end{cases}

All three coefficients are sourced directly from the Lee et al. meta-regression, which estimated age
as an explicit covariate.


.. list-table::
   :widths: 20 20 60
   :header-rows: 1

   * - Variable
     - Value
     - Description
   * - :math:`a^{(i)}`
     - integer :math:`\in [0, 7]`
     - age of the individual agent
   * - :math:`d^{(i)}`
     - integer :math:`\in [0, 3]`
     - number of courses of antibiotics taken during the first year of life (capped at 3)
   * - :math:`\beta_{\text{abx}_0}`
     - :math:`1.826`
     - constant coefficient from :cite:`lee2024`
   * - :math:`\beta_{\text{abx}_\text{age}}`
     - :math:`-0.225`
     - constant coefficient from :cite:`lee2024`
   * - :math:`\beta_{\text{abx}_\text{dose}}`
     - :math:`0.053`
     - constant coefficient from :cite:`lee2024`
   * - :math:`\log(\omega(d_{\lambda}))`
     - log-odds :math:`\in \mathbb{R}`
     - log-odds ratio for antibiotic exposure in infancy; from :cite:`lee2024`


Family History
~~~~~~~~~~~~~~~~

The family history log-odds ratio was derived from the ``CHILD Study``
:cite:`patrick2020` using logistic regression. See :ref:`family-history-model` for how the
family history risk factor is assigned to agents and how :math:`p = 0.2927` is estimated from
the same study. The log-odds ratio applies to all ages but the age-dependent component plateaus at age 5:

.. math::

  \log(\omega(f_{\lambda})) = 
    \beta_{\text{fhx}_0} \cdot f^{(i)} +
    \beta_{\text{fhx}_\text{age}} \cdot (\min(a^{(i)}, 5) - 3) \cdot f^{(i)}


Both coefficients are derived from the two empirical odds ratios reported in
:cite:`patrick2020` at ages 3 and 5 — :math:`OR = 1.13` at age 3 and :math:`OR = 2.40` at age 5.
The age-dependent :math:`\beta` coefficient is the linear interpolation between those two points on
the log-odds ratio scale:

* :math:`\beta_{\text{fhx}_0} = \log(1.13) = 0.122`
* :math:`\beta_{\text{fhx}_\text{age}} = \dfrac{\log(2.40) - \log(1.13)}{2} = 0.377`

For ages above 5, the odds ratio is held constant at the age-5 value.

.. list-table::
   :widths: 20 20 60
   :header-rows: 1

   * - Variable
     - Value
     - Description
   * - :math:`a^{(i)}`
     - integer :math:`\in [0, 5]`
     - age of the individual agent
   * - :math:`f^{(i)}`
     - integer :math:`\in [0, 1]`
     - family history of asthma; 1 = at least one parent has asthma,
       0 = neither parent has asthma
   * - :math:`\beta_{\text{fhx}_0}`
     - :math:`0.122`
     - constant coefficient from :cite:`patrick2020`
   * - :math:`\beta_{\text{fhx}_\text{age}}`
     - :math:`0.377`
     - constant coefficient from :cite:`patrick2020`
   * - :math:`\log(\omega(f_{\lambda}))`
     - log-odds :math:`\in \mathbb{R}`
     - log-odds ratio for family history of asthma; from :cite:`patrick2020`


Solving for the Correction Term
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The only quantity calibrated for prevalence is the correction term :math:`\alpha`, which shifts the
population-weighted average onto the :ref:`Model 1 <occurrence-model-1>` target
:mref:`\phi_{\text{prev}}^{(i)} <phi-prev>`.
We want to find a correction term :math:`\alpha` such that the predicted population-weighted
average asthma prevalence :mref:`\varphi_{\text{prev}} <varphi-prev>` is as close as possible to
the target asthma prevalence :mref:`\phi_{\text{prev}} <phi-prev>` from
:ref:`Model 1 <occurrence-model-1>`. To do this, we use the
``Broyden-Fletcher-Goldfarb-Shanno (BFGS)`` algorithm to minimize the absolute difference between
:mref:`\varphi_{\text{prev}} <varphi-prev>` and :mref:`\phi_{\text{prev}} <phi-prev>`. The
correction term :math:`\alpha` is solved once, prior to runtime:

.. math::

    \varphi_{\text{prev}} &= \sum_{\lambda=0}^{n} p(\lambda) \varphi_{\lambda} \\
    &= \sum_{\lambda=0}^{n} p(\lambda) \sigma(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha) 


.. info:: Math: Variables for Correction Term
  :collapsible:

  .. list-table::
    :widths: 25 75
    :header-rows: 1

    * - Variable
      - Description
    * - :math:`\sigma(x)`
      - logistic function
    * - :math:`\beta_{\phi} = \sigma^{-1}(\phi^{(i)})`
      - determined by the output of the first model
    * - :math:`p(\lambda)`
      - the probability of the risk factor combination indexed by :math:`\lambda`
    * - :mref:`\phi^{(i)} <phi-prev>`
      - predicted asthma prevalence from the first model
    * - :mref:`\varphi_{\lambda}^{(i)} <varphi-prev-lambda>`
      - predicted asthma prevalence from the model for the risk factor combination
        indexed by :math:`\lambda`
    * - :math:`\varphi^{(i)} = \sum_{\lambda=0}^{n} p(\lambda) \varphi_{\lambda}^{(i)}`
      - predicted asthma prevalence for the model. We want this to be as close as
        possible to :mref:`\phi^{(i)} <phi-prev>`.
    * - :math:`\alpha`
      - correction term for asthma prevalence


.. _occurrence-model-2-incidence:

Incidence
--------------------------------------------

The incidence formula has the same structure as prevalence, but applies only to the at-risk
population — agents who do not currently have asthma. The predicted incidence for an
individual agent is:


.. math::

    \texttip{:anchor:`varphi-inc` \varphi_{\text{inc}}^{(i)}}{predicted incidence for individual agent} 
    = \sum_{\lambda} \texttip{p(\lambda \mid A = 0, t-1)}{
      probability that an agent without asthma at the previous timepoint has risk factor
      combination :math:`\lambda`
    } 
    \texttip{\varphi_{\lambda}^{(i)}}{predicted incidence for risk factor combination :math:`\lambda`}


where :mref:`\varphi_{\lambda}^{(i)} <varphi-inc-lambda>` is given by:

.. math::

  \text{logit}(\texttip{:anchor:`varphi-inc-lambda` \varphi_{\lambda}^{(i)}}{predicted incidence for risk factor combination :math:`\lambda`})
  = \text{logit}(\texttip{\phi_{\text{inc}}^{(i)}}{
    predicted incidence from :ref:`Model 1 <occurrence-model-1>` for individual agent
  }) 
  + \log(\omega_{\text{fhx}}) 
  + \log(\omega_{\text{abx}}) 
  - \texttip{\alpha}{correction term}


.. list-table::
   :class: long-table
   :widths: 20 18 12 50
   :header-rows: 1

   * - Variable
     - Domain
     - Role
     - Description
   * - :mref:`\varphi_{\text{inc}}^{(i)} <varphi-inc>`
     - probability :math:`\in [0, 1]`
     - Output
     - predicted asthma incidence for an individual agent; we want this to be as close as
       possible to the incidence from :ref:`Model 1 <occurrence-model-1>`, :mref:`\phi_{\text{inc}} <phi-inc>`.
   * - :math:`p(\lambda \mid A = 0, t-1)`
     - probability :math:`\in [0, 1]`
     - Input
     - the probability that an agent without asthma at the previous timepoint has the risk factor
       combination indexed by :math:`\lambda`
   * - :mref:`\varphi_{\lambda}^{(i)} <varphi-inc-lambda>`
     - probability :math:`\in [0, 1]`
     - Intermediate
     - the predicted asthma incidence from the model for the risk factor combination indexed by :math:`\lambda`
   * - :mref:`\phi_{\text{inc}}^{(i)} <phi-inc>`
     - probability :math:`\in [0, 1]`
     - Input
     - predicted incidence from :ref:`Model 1 <occurrence-model-1>` for this individual agent;
       depends only on age, sex, and timepoint.
   * - :math:`\log(\omega_{\text{fhx}})`
     - log-odds :math:`\in \mathbb{R}`
     - Input
     - log-odds ratio for family history of asthma; from :cite:`patrick2020`
   * - :math:`\log(\omega_{\text{abx}})`
     - log-odds :math:`\in \mathbb{R}`
     - Input
     - log-odds ratio for antibiotic exposure in infancy; from :cite:`lee2024`
   * - :math:`\alpha`
     - log-odds :math:`\in \mathbb{R}`
     - Intermediate
     - per-stratum correction / calibration term for prevalence; looked up from ``asthma_occurrence_predictions.csv`` at runtime


.. info:: Math: Incidence Formula
  :collapsible:

  Solving for :mref:`\varphi^{(i)}_{\lambda} <varphi-inc-lambda>`:

  .. math::

    \sigma^{-1}(\varphi_{\lambda}^{(i)}) &= \sigma^{-1}(\phi^{(i)}) + \log(\omega(f = f_{\lambda})) 
    + \log(\omega(d = d_{\lambda})) - \alpha \\
    \sigma(\sigma^{-1}(\varphi_{\lambda}^{(i)})) &= \sigma\left(\sigma^{-1}(\phi^{(i)}) + \log(\omega(f = f_{\lambda})) 
    + \log(\omega(d = d_{\lambda})) - \alpha\right) \\
    \varphi_{\lambda}^{(i)} &= \sigma\left(\beta_{\phi} + \log(\omega(f = f_{\lambda}) \cdot \omega(d = d_{\lambda})) - \alpha\right) \\
    &= \sigma\left(\beta_{\phi} + \log(\omega(f = f_{\lambda},  d = d_{\lambda})) - \alpha\right) \\
    &= \sigma\left(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha\right)

  where :math:`\sigma(x)` is the :ref:`logistic function <logistic>`,
  :math:`\sigma^{-1}(x)` is the :ref:`logit function <logit>`, and
  :math:`\beta_{\phi} = \sigma^{-1}(\phi^{(i)})` is determined by the output of 
  :ref:`Model 1 <occurrence-model-1>`.

.. _optimizing-beta-parameters:

Calibrating Age-Dependent Odds Ratios
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unlike prevalence, there are no published studies that directly estimate the age-dependent
slopes of :math:`\log(\omega_{\text{fhx}})` and :math:`\log(\omega_{\text{abx}})` for
incidence. Instead, the slopes are estimated by optimisation under two constraining
assumptions:

* The intercept :math:`\beta_0` and antibiotic dose coefficient :math:`\beta_{\text{abx,dose}}`
  in the incidence odds ratio equations are **inherited from prevalence** and held fixed. Only the age
  slopes :math:`\beta_{\text{fhx,age}}` and :math:`\beta_{\text{abx,age}}` are free to vary.
* The prevalence and incidence family history odds ratios are **equal at age 3**. This is
  guaranteed because both family history equations share the beta coefficient
  :math:`\beta_{\text{fhx,0}}`, and the family history age term is zero at age 3. It does not
  hold for antibiotics: the antibiotic age term is not zero at age 3, so the prevalence and
  incidence antibiotic odds ratios differ there whenever the two equations have different beta
  coefficients :math:`\beta_{\text{abx,age}}`.

The optimiser is initialised from the corresponding prevalence slope values and must
simultaneously satisfy two conditions:

1. The average incidence across risk factor combinations :math:`\lambda`, weighted by the
   probability :math:`p(\lambda \mid A = 0, t-1)` that an agent without asthma at the previous
   timepoint has risk factor combination :math:`\lambda`, matches
   the :ref:`Model 1 <occurrence-model-1>` target :mref:`\phi_{\text{inc}} <phi-inc>` in each
   (age, sex, timepoint) stratum.
2. The odds ratios implied by the contingency tables — simulated forward one timepoint from the calibrated
   prevalence distribution at age :math:`t-1` — match the literature-derived prevalence odds ratios
   across age groups.

Condition 2 ensures that introducing individual-level incidence risk does not distort the
aggregate odds ratio structure established by the prevalence literature.
See :ref:`contingency-tables` for an introduction to contingency tables and worked examples.

To evaluate condition 2, we track a cohort across one timepoint using contingency tables of
risk factor combination :math:`\lambda` against asthma diagnosis. The labels :math:`t=0` and
:math:`t=1` denote two consecutive timepoints. The procedure is:

1. **Build the baseline table at** :math:`t=0` so that its odds ratio equals the (literature-anchored)
   prevalence odds ratio at the previous timepoint.
2. **Step forward one timepoint** by applying reassessment to those who already had asthma and
   **new incidence — computed with the candidate age-slopes** :math:`\beta_{\lambda,\text{age}}` —
   to those who did not, producing the combined table at :math:`t=1`.
3. **Compare** the odds ratio of that combined table (the prevalence odds ratio the model actually
   produces at age :math:`a`) against the target prevalence odds ratio, and adjust
   :math:`\beta_{\lambda,\text{age}}` until they match.

The four tables below build this up step by step, and the diagram summarises the flow.

.. md-mermaid::

    flowchart LR
        BASE["<b>Baseline table (t=0)</b><br/>built from literature-based<br/>prevalence OR"]
        NEW["<b>New diagnoses (t=1)</b><br/>incidence with candidate $$~\beta_{age}$$"]
        EX["<b>Existing diagnoses (t=1)</b><br/>reassessment with prob $$~\rho$$"]
        COMB["<b>Combined table (t=1)</b><br/>prevalence at age a:<br/> evaluate prevalence OR vs target prevalence OR"]

        BASE -->|"no asthma at t=0"| NEW
        BASE -->|"had asthma at t=0"| EX
        NEW --> COMB
        EX --> COMB
        COMB -.->|"adjust $$~\beta_{age}$$"| NEW

        classDef base fill:#e3f2fd,stroke:#1565c0,color:#0d2b45;
        classDef mid fill:#fff3e0,stroke:#e65100,color:#3a2400;
        classDef comb fill:#e8f5e9,stroke:#2e7d32,color:#10300f;
        class BASE base;
        class NEW,EX mid;
        class COMB comb;


Baseline Contingency Table (t=0)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

    <table class="table">
        <thead>
        <tr>
            <th></th>
            <th>asthma +</th>
            <th>asthma -</th>
            <th></th>
        </tr>
        </thead>
        <tbody>
        <tr>
            <td>risk factor &lambda; +</td>
            <td><code class="notranslate">a0</code></td>
            <td><code class="notranslate">b0</code></td>
            <td><code class="notranslate">n1</code></td>
        </tr>
        <tr>
            <td>risk factor &lambda; -</td>
            <td><code class="notranslate">c0</code></td>
            <td><code class="notranslate">d0</code></td>
            <td><code class="notranslate">n0</code></td>
        </tr>
        <tr>
            <td></td>
            <td><code class="notranslate">n2</code></td>
            <td></td>
            <td><code class="notranslate">n</code></td>
        </tr>
        </tbody>
    </table>


Since the table is :math:`2 \times 2`, we compare one risk factor combination at a time against the
no-risk-factor baseline (:math:`\lambda = 0`, i.e. no family history and no antibiotic
exposure). For ages 7 and under, this produces 7 separate tables — one for each non-baseline
combination. The non-binary nature of antibiotic dose is handled implicitly through the
:math:`\lambda` indexing: dose levels 1, 2, and 3 each appear as distinct combinations and are
each compared independently against the baseline rather than against each other.

Above age 7, antibiotic exposure no longer affects asthma risk (its odds ratio is 1), so the
risk factor combinations collapse to family history alone. This leaves a single table: family
history against no family history.

We want to calculate :math:`a_0`, :math:`b_0`, :math:`c_0`, and :math:`d_0` using :math:`n_1`,
:math:`n_2`, :math:`n`, and :math:`\omega_{\lambda}`. We have the probabilities of each of the
risk factor combinations, :math:`p(\lambda)`, but for the contingency table, we only want to
consider one risk factor combination at a time. To do this, we compute the conditional probability:

.. math::

    p(\Lambda = \lambda \mid \Lambda \in \{0, \lambda\}) = 
      \dfrac{p(\Lambda = \lambda)}{p(\Lambda = \lambda) + p(\Lambda = 0)}

To obtain :math:`n_0`, the number of people with no risk factors, we multiply the conditional
probability by the total population :math:`n`:

.. math::
    n_0 = p(\Lambda = 0 \mid \Lambda \in \{0, \lambda\}) \cdot n

To obtain :math:`n_1`, the number of people with risk factor combination :math:`\lambda` with or
without an asthma diagnosis, we multiply the conditional probability by the total population
:math:`n`:

.. math::
    n_1 = p(\Lambda = \lambda \mid \Lambda \in \{0, \lambda\}) \cdot n


To obtain :math:`n_2`, the number of people diagnosed with asthma with or without risk factor
combination :math:`\lambda`:

.. math::
    n_2 = (1 - p(\Lambda = \lambda \mid \Lambda \in \{0, \lambda\})) \cdot \varphi_{\text{prev}, 0}(t=0) \cdot n +
      p(\Lambda = \lambda \mid \Lambda \in \{0, \lambda\}) \cdot \varphi_{\text{prev}, \lambda}(t=0) \cdot n


Given :math:`n_1`, :math:`n_0`, :math:`n_2`, :math:`n`, and the odds ratio :math:`\omega_\lambda`, we
solve for :math:`a_0`, the number people with both risk factor :math:`\lambda` and
asthma, such that the implied odds ratio of the table matches :math:`\omega_\lambda`. This
is a non-trivial solve because all four variables are simultaneously constrained by the marginal
totals and the odds ratio — we use the method from Di Pietrantonj (2006)
:cite:`dipietrantonj2006`. See :doc:`conv_2x2 <../dev/api/data_generation/leap.data_generation.utils>` for the Python
implementation of this method. The remaining variables follow directly from :math:`a_0` and the
marginal totals:

.. math::

    b_0 &= n_1 - a_0 \\
    c_0 &= n_2 - a_0 \\
    d_0 &= n - n_1 - n_2 + a_0


Existing Diagnoses: Reassessment at t=1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In our model, an asthma diagnosis is not permanent — a person may be reassessed and lose
their diagnosis from one timepoint to the next. This table tracks what happens at :math:`t=1` to
the :math:`a_0 + c_0` people who already had asthma at :math:`t=0`. Let :math:`\rho` be
the probability of retaining a diagnosis. Then each cell is simply the corresponding
baseline cell scaled by :math:`\rho` (retained) or :math:`1 - \rho` (lost):

.. raw:: html

    <table class="table">
        <thead>
        <tr>
            <th></th>
            <th>asthma +</th>
            <th>asthma -</th>
            <th></th>
        </tr>
        </thead>
        <tbody>
        <tr>
            <td>risk factor &lambda; +</td>
            <td><code class="notranslate">a1_existing</code></td>
            <td><code class="notranslate">b1_existing</code></td>
            <td><code class="notranslate">n1 = a0</code></td>
        </tr>
        <tr>
            <td>risk factor &lambda; -</td>
            <td><code class="notranslate">c1_existing</code></td>
            <td><code class="notranslate">d1_existing</code></td>
            <td><code class="notranslate">n0 = c0</code></td>
        </tr>
        <tr>
            <td></td>
            <td><code class="notranslate">n2</code></td>
            <td></td>
            <td><code class="notranslate">n</code></td>
        </tr>
        </tbody>
    </table>

.. math::
    a_{1, \text{existing}} &= a_0 \cdot \rho \\
    b_{1, \text{existing}} &= a_0 \cdot (1 - \rho) \\
    c_{1, \text{existing}} &= c_0 \cdot \rho \\
    d_{1, \text{existing}} &= c_0 \cdot (1 - \rho)

where :math:`\rho` is the probability of retaining an asthma diagnosis from one timepoint to the
next, applied equally regardless of risk factor status.

.. info:: Variables: Reassessment Contingency Table
  :collapsible:

  .. raw:: html

      <table class="table">
          <thead>
          <tr>
              <th></th>
              <th>Risk Factors</th>
              <th>t=0</th>
              <th>t=1</th>
          </tr>
          </thead>
          <tbody>
          <tr>
              <td><code class="notranslate">a1_existing</code></td>
              <td><code class="notranslate">λ</code></td>
              <td>has asthma diagnosis</td>
              <td>reassessed: has asthma diagnosis</td>
          </tr>
          <tr>
              <td><code class="notranslate">b1_existing</code></td>
              <td><code class="notranslate">λ</code></td>
              <td>has asthma diagnosis</td>
              <td>reassessed: no asthma diagnosis</td>
          </tr>
          <tr>
              <td><code class="notranslate">c1_existing</code></td>
              <td>None</td>
              <td>has asthma diagnosis</td>
              <td>reassessed: has asthma diagnosis</td>
          </tr>
          <tr>
              <td><code class="notranslate">d1_existing</code></td>
              <td>None</td>
              <td>has asthma diagnosis</td>
              <td>reassessed: no asthma diagnosis</td>
          </tr>
          </tbody>
      </table>

  * :math:`a_{1, \text{existing}}` is the proportion of the population with risk factor combination :math:`\lambda`
    who had an asthma diagnosis at :math:`t=0` and still have it at :math:`t=1`
  * :math:`b_{1, \text{existing}}` is the proportion of the population with risk factor combination :math:`\lambda`
    who had an asthma diagnosis at :math:`t=0` but no longer have it at :math:`t=1`
  * :math:`c_{1, \text{existing}}` is the proportion of the population with no risk factors (:math:`\lambda = 0`)
    who had an asthma diagnosis at :math:`t=0` and still have it at :math:`t=1`
  * :math:`d_{1, \text{existing}}` is the proportion of the population with no risk factors (:math:`\lambda = 0`)
    who had an asthma diagnosis at :math:`t=0` but no longer have it at :math:`t=1`
  * :math:`\rho` is the probability that a person would be reassessed as having an asthma diagnosis
    at :math:`t=1` given that they had an asthma diagnosis at :math:`t=0`


New Diagnoses at t=1
~~~~~~~~~~~~~~~~~~~~~~~~

This table tracks what happens at :math:`t=1` to the :math:`b_0 + d_0` people who were
asthma-free at :math:`t=0`. Each person may receive a new diagnosis based on their
incidence probability: :mref:`\varphi_{\text{inc},\lambda} <varphi-inc-lambda>` for those with
risk factor :math:`\lambda`, and :math:`\varphi_{\text{inc},0}` for those with no risk factors.

.. raw:: html

    <table class="table">
        <thead>
        <tr>
            <th></th>
            <th>asthma +</th>
            <th>asthma -</th>
            <th></th>
        </tr>
        </thead>
        <tbody>
        <tr>
            <td>risk factor &lambda; +</td>
            <td><code class="notranslate">a1_new</code></td>
            <td><code class="notranslate">b1_new</code></td>
            <td><code class="notranslate">n1 = b0</code></td>
        </tr>
        <tr>
            <td>risk factor &lambda; -</td>
            <td><code class="notranslate">c1_new</code></td>
            <td><code class="notranslate">d1_new</code></td>
            <td><code class="notranslate">n0 = d0</code></td>
        </tr>
        <tr>
            <td></td>
            <td><code class="notranslate">n2</code></td>
            <td></td>
            <td><code class="notranslate">n</code></td>
        </tr>
        </tbody>
    </table>

.. math::
    a_{1, \text{new}} &= b_0 \cdot \varphi_{\text{inc}, \lambda}(t=1) \\
    b_{1, \text{new}} &= b_0 \cdot (1 - \varphi_{\text{inc}, \lambda}(t=1)) \\
    c_{1, \text{new}} &= d_0 \cdot \varphi_{\text{inc}, 0}(t=1) \\
    d_{1, \text{new}} &= d_0 \cdot (1 - \varphi_{\text{inc}, 0}(t=1))


.. info:: Variables: New Diagnoses Contingency Table
  :collapsible:

  .. raw:: html

      <table class="table">
          <thead>
          <tr>
              <th></th>
              <th>Risk Factors</th>
              <th>t=0</th>
              <th colspan="3">t=1</th>
          </tr>
          <tr>
              <th></th>
              <th></th>
              <th></th>
              <th>incidence</th>
              <th>net</th>
          </thead>
          <tbody>
          <tr>
              <td><code class="notranslate">a1_new</code></td>
              <td><code class="notranslate">λ</code></td>
              <td>no asthma diagnosis</td>
              <td>new asthma diagnosis</td>
              <td>asthma</td>
          </tr>
          <tr>
              <td><code class="notranslate">b1_new</code></td>
              <td><code class="notranslate">λ</code></td>
              <td>no asthma diagnosis</td>
              <td>no new asthma diagnosis</td>
              <td>no asthma</td>
          </tr>
          <tr>
              <td><code class="notranslate">c1_new</code></td>
              <td>None</td>
              <td>no asthma diagnosis</td>
              <td>new asthma diagnosis</td>
              <td>asthma</td>
          </tr>
          <tr>
              <td><code class="notranslate">d1_new</code></td>
              <td>None</td>
              <td>no asthma diagnosis</td>
              <td>no new asthma diagnosis</td>
              <td>no asthma</td>
          </tr>
          </tbody>
      </table>

  * :math:`a_{1, \text{new}}` is the proportion of the population with risk factor combination :math:`\lambda`
    who didn't have an asthma diagnosis at :math:`t=0` and were diagnosed at :math:`t=1`
    :math:`\rightarrow` have asthma at :math:`t=1`
  * :math:`b_{1, \text{new}}` is the proportion of the population with risk factor combination :math:`\lambda`
    who didn't have an asthma diagnosis at :math:`t=0` and were not diagnosed with asthma at :math:`t=1`,
    :math:`\rightarrow` don't have asthma at :math:`t=1`
  * :math:`c_{1, \text{new}}` is the proportion of the population with no risk factors (:math:`\lambda = 0`)
    who didn't have an asthma diagnosis at :math:`t=0` and were diagnosed at :math:`t=1`
    :math:`\rightarrow` have asthma at :math:`t=1`
  * :math:`d_{1, \text{new}}` is the proportion of the population with no risk factors (:math:`\lambda = 0`)
    who didn't have an asthma diagnosis at :math:`t=0` and were not diagnosed with asthma at
    :math:`t=1`, :math:`\rightarrow` don't have asthma at :math:`t=1`


Combined Contingency Table: Existing and New Diagnoses (t=1)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The combined table at :math:`t=1` sums the reassessment and new diagnosis components for
each cell, giving the full joint distribution of risk factor status and asthma diagnosis
at the end of the time interval:

.. raw:: html

    <table class="table">
        <thead>
        <tr>
            <th></th>
            <th>asthma +</th>
            <th>asthma -</th>
            <th></th>
        </tr>
        </thead>
        <tbody>
        <tr>
            <td>risk factor &lambda; +</td>
            <td><code class="notranslate">a1</code></td>
            <td><code class="notranslate">b1</code></td>
            <td><code class="notranslate">n1</code></td>
        </tr>
        <tr>
            <td>risk factor &lambda; -</td>
            <td><code class="notranslate">c1</code></td>
            <td><code class="notranslate">d1</code></td>
            <td><code class="notranslate">n0</code></td>
        </tr>
        <tr>
            <td></td>
            <td><code class="notranslate">n2</code></td>
            <td></td>
            <td><code class="notranslate">n</code></td>
        </tr>
        </tbody>
    </table>


where:

.. math::
    a_1 &= a_{1, \text{existing}} + a_{1, \text{new}} \\
    b_1 &= b_{1, \text{existing}} + b_{1, \text{new}} \\
    c_1 &= c_{1, \text{existing}} + c_{1, \text{new}} \\
    d_1 &= d_{1, \text{existing}} + d_{1, \text{new}}

From these values, we can compute the odds ratio:

.. math::
    \hat{\omega} = \dfrac{a_1 \cdot d_1}{b_1 \cdot c_1}


Optimization
~~~~~~~~~~~~~

We want to find the age-dependent coefficients (:math:`\beta_{\lambda, \text{age}}`) 
that minimize the absolute difference between the predicted log odds ratio
:math:`\log(\hat{\omega})` and the observed log odds ratio :math:`\log(\omega_{\lambda})`, summed
over the non-baseline risk factor combinations (7 for ages 7 and under, 1 above age 7) and
averaged over the :math:`N` (age, sex, timepoint) strata:

.. math::

    \min \sum_{i=1}^{N}\sum_{\lambda=1}^{n}
        \dfrac{\left| \log(\hat{\omega}^{(i)}) - \log(\omega_{\lambda}^{(i)}) \right|}{N}

Once optimised, these coefficients (:math:`\beta_{\lambda, \text{age}}`) are used
to compute :math:`\log(\omega_{\text{fhx}})` and :math:`\log(\omega_{\text{abx}})` for
each (age, sex, timepoint) stratum.


Solving for the Correction Term
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The correction term :math:`\alpha` is solved once, prior to runtime, using the
``Broyden-Fletcher-Goldfarb-Shanno (BFGS)`` algorithm to find the value that minimises the
difference between the population-weighted average asthma incidence
:mref:`\varphi_{\text{inc}} <varphi-inc>` and the :ref:`Model 1 <occurrence-model-1>` target
asthma incidence :mref:`\phi_{\text{inc}} <phi-inc>`:

.. math::

  \varphi_{\text{inc}}(t) = \sum_{\lambda} p(\lambda \mid A = 0, t-1)
    \cdot \varphi_{\text{inc}, \lambda}(t)

where :math:`p(\lambda \mid A = 0, t-1)` is the probability that an agent who was
asthma-free at :math:`t-1` has risk factor combination :math:`\lambda`. Only
asthma-free agents are included because incidence counts new diagnoses only.


.. info:: Math: Incidence Correction Term
  :collapsible:

  In our model, asthma incidence is defined as the number of new diagnoses between the previous
  timepoint and the current timepoint, divided by the number of people who did not have asthma
  at the previous timepoint. To calibrate the incidence,
  we first find the calibrated prevalence for the previous timepoint:

  .. math::

    \varphi_{\text{prev}}(t-1) &= \sum_{\lambda=0}^{n} p(\lambda, t-1) \varphi_{\text{prev}, \lambda}(t-1) \\
    &= \sum_{\lambda=0}^{n} p(\lambda, t-1) \sigma(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha)

  Now, what we want to find is the probability of each risk factor combination given that
  the agent did not have asthma, :math:`p(\lambda \mid A = 0, t-1)`. We start from the joint
  probability:

  .. math::

    P(\lambda, A = 0) = P(A = 0 \mid \lambda) \cdot P(\lambda)

  Now, we must have:

  .. math::

    P(A = 0 \mid \lambda) = 1 - P(A = 1 \mid \lambda) = 1 - \varphi_{\text{prev}, \lambda}(t-1)

  So, we can rewrite the joint probability as:

  .. math::

    p(\lambda, A = 0 \mid t-1) = (1 - \varphi_{\text{prev}, \lambda}(t-1)) \cdot p(\lambda, t-1)

  Dividing by the total probability of not having asthma gives the probability of each
  risk factor combination given no asthma:

  .. math::

    p(\lambda \mid A = 0, t-1) = \dfrac{
      p(\lambda, A = 0 \mid t-1)
    }{
      \sum_{\kappa=0}^{n} p(\kappa, A = 0 \mid t-1)
    }


  Next, we find the calibrated asthma incidence for the current timepoint:

  .. math::

    \varphi_{\text{inc}}(t) &= \sum_{\lambda=0}^{n} p(\lambda \mid A = 0, t-1)
      \varphi_{\text{inc}, \lambda}(t) \\
    &= \sum_{\lambda=0}^{n} p(\lambda \mid A = 0, t-1)
      \sigma(\beta_{\phi} + \log(\omega_{\lambda}) - \alpha)


  where we recall that:

  .. list-table::
    :widths: 25 75
    :header-rows: 1

    * - Variable
      - Description
    * - :math:`\beta_{\phi} = \sigma^{-1}(\phi^{(i)}(t))`
      - determined by the output of the first model
    * - :mref:`\phi^{(i)}(t) <phi-inc>`
      - defined above; the predicted incidence from the first model
    * - :math:`\alpha`
      - the correction / calibration term for the incidence
    * - :math:`\varphi^{(i)} = \sum_{\lambda=0}^{n} p(\lambda \mid A = 0, t-1)
        \varphi_{\lambda}^{(i)}`
      - predicted asthma incidence for the model. We want this to be as close as
        possible to :mref:`\phi^{(i)} <phi-inc>`.
    * - :mref:`\varphi_{\lambda}^{(i)} <varphi-inc-lambda>`
      - the predicted asthma incidence from the model for the risk factor combination
        indexed by :math:`\lambda`
    * - :math:`p(\lambda \mid A = 0, t-1)`
      - the probability that a person without asthma at time :math:`t-1` has the risk factor
        combination indexed by :math:`\lambda`


.. _occurrence-model-2-processed-data:

Processed Data
--------------

The calibration terms produced by :ref:`Model 2 <occurrence-model-2>` are stored in
`asthma_occurrence_predictions.csv <https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_365/asthma_occurrence_predictions.csv>`_
(under the ``time_delta_<days>`` directory matching the simulation's time step). This is the
same file as the :ref:`Model 1 <occurrence-model-1>` predictions, with one column of
:math:`\alpha` values for incidence and one for prevalence. The simulation looks up the
prediction and the correction together for each agent at each timepoint of life.

.. raw:: html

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
        <td><code class="notranslate">timepoint</code></td>
        <td><code class="notranslate">datetime</code></td>
        <td>The timepoint of the prediction, e.g. <code>2024-01-01</code></td>
      </tr>
      <tr>
        <td><code class="notranslate">sex</code></td>
        <td><code class="notranslate">str</code></td>
        <td>
          <code class="notranslate">"F"</code> = Female,
          <code class="notranslate">"M"</code> = Male
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">age</code></td>
        <td><code class="notranslate">int</code></td>
        <td>Age in years</td>
      </tr>
      <tr>
        <td><code class="notranslate">incidence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          The calibration term \(\alpha\) for this stratum. Subtracted from the log-odds
          in the simulation to ensure the population-weighted average probability matches
          \(\phi_{\text{prev}}\) or \(\phi_{\text{inc}}\) from <a href="#occurrence-model-1">Model 1</a>.
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">prevalence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          The predicted asthma prevalence from <a href="#occurrence-model-1">Model 1</a>
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">alpha_incidence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          The calibration term \(\alpha\) for incidence. It ensures that the population-weighted
          average probability matches \(\bar{p}_{\text{inc}}\) from
          <a href="#occurrence-model-1">Model 1</a>.
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">alpha_prevalence</code></td>
        <td><code class="notranslate">float</code></td>
        <td>
          The calibration term \(\alpha\) for prevalence. It ensures that the population-weighted
          average probability matches \(\bar{p}_{\text{prev}}\) from
          <a href="#occurrence-model-1">Model 1</a>.
        </td>
      </tr>
    </tbody>
  </table>