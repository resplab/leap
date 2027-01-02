Reassessment Data
===============================

To run the data processing for the reassessment data:

.. code-block:: bash

   cd LEAP
   python3 leap/data_generation/reassessment_data.py --time-delta P1Y


The ``--time-delta`` argument must be in **ISO 8601** format:

.. list-table::
   :widths: 25 50
   :header-rows: 1

   * - ISO 8601
     - Meaning
   * - P1Y1M1DT1H1M1.1S
     - 1 year, 1 month, 1 day, 1 hour, 1 minute, 1 second, and 100 milliseconds
   * - P40D	
     - 40 days
   * - P1Y1D
     - 1 year and 1 day
   * - P3DT4H59M
     - 3 days, 4 hours, and 59 minutes
   * - PT2H30M
     - 2 hours and 30 minutes
   * - P1M
     - 1 month
   * - PT1M
     - 1 minute


Datasets
*********

Asthma Incidence / Prevalence Predictions
------------------------------------------

The reassessment data is calculated from the asthma incidence and prevalence predicted by
:ref:`Occurrence Model 1 <occurrence-model-1>`. The predictions are saved in
``processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv``, which is created by
``leap/data_generation/occurrence_data.py``.

.. list-table::
   :class: long-table
   :widths: 25 25 50
   :header-rows: 1

   * - Column
     - Type
     - Description
   * - ``timepoint``
     - :code:`dt.datetime`
     - the start of the time interval, format ``YYYY-MM-DD``, starting at ``1999-01-01``
   * - ``sex``
     - :code:`str`
     - ``M`` for male, ``F`` for female
   * - ``age``
     - :code:`int`
     - integer age in years, range ``[3, 109]``
   * - ``incidence``
     - :code:`float`
     - the predicted incidence of asthma for a given time interval, age, and sex
   * - ``prevalence``
     - :code:`float`
     - the predicted prevalence of asthma for a given timepoint, age, and sex
   * - ``alpha_incidence``
     - :code:`float`
     - the correction term for incidence, not used here
   * - ``alpha_prevalence``
     - :code:`float`
     - the correction term for prevalence, not used here


.. info:: Example: Asthma Incidence / Prevalence Predictions from Occurrence Model 1
  :collapsible:

  .. list-table::
    :class: long-table
    :widths: 20 20 20 20 20
    :header-rows: 1

    * - timepoint
      - sex
      - age
      - incidence
      - prevalence
    * - 1999-01-01
      - F
      - 3
      - 0.034587
      - 0.029384
    * - 1999-01-01
      - F
      - 4
      - 0.0123984
      - 0.097435
    * - 1999-01-01
      - F
      - 5
      - 0.0098374
      - 0.012387
    * - 1999-01-01
      - F
      - 6
      - 0.0029348
      - 0.0239847
    * - 1999-01-01
      - F
      - 7
      - 0.001298
      - 0.023487
    * - 1999-01-01
      - F
      - 8
      - 0.0039485
      - 0.0293847


Data Processing
****************


1. Load Asthma Incidence / Prevalence Predictions
--------------------------------------------------

First, we load the asthma incidence / prevalence predictions from
``processed_data/{time_delta_tag}/asthma_occurrence_predictions.csv``. We then make three changes:

* For ages above 62, we use the predictions for age 62.
* For timepoints after ``2025-01-01``, we use the predictions for ``2025-01-01``.
* At age 3, we set the incidence equal to the prevalence, since we assume asthma starts at age 3.

If we are using a ``time_delta`` less than that of the original data (1 year), we also need to split
the ages into smaller intervals. For example, if ``time_delta`` is 1 month, age 4 is split into 12
ages: 4 years, 4 years and 1 month, and so on, up to 4 years and 11 months. Incidence and prevalence
are probabilities, not counts, so we don't divide them: each of the smaller age intervals has the
same incidence and prevalence as the original age.

We end up with:

.. list-table::
   :class: long-table
   :widths: 15 10 75
   :header-rows: 1

   * - Name
     - Type
     - Description
   * - ``age``
     - ``Age``
     - The age of the person, in years, starting at 3.
   * - ``sex``
     - ``str``
     - One of ``"M"`` = male, ``"F"`` = female.
   * - ``timepoint``
     - ``dt.datetime``
     - The start of the time interval.
   * - ``incidence``
     - ``float``
     - The predicted incidence of asthma for the given time interval, age, and sex.
   * - ``prevalence``
     - ``float``
     - The predicted prevalence of asthma for the given timepoint, age, and sex.


.. info:: Example: Processed Asthma Incidence / Prevalence Predictions
  :collapsible:

  .. list-table::
    :class: max-width-table
    :widths: 10 10 30 25 25
    :header-rows: 1

    * - ``age``
      - ``sex``
      - ``timepoint``
      - ``incidence``
      - ``prevalence``
    * - 3.00000 years
      - F
      - 1999-01-01
      - 0.0565
      - 0.0565
    * - 3.00000 years
      - F
      - 2000-01-01
      - 0.0463
      - 0.0463
    * - ...
      - F
      - ...
      - ...
      - ...
    * - 4.00000 years
      - F
      - 1999-01-01
      - 0.0124
      - 0.1029
    * - 4.00000 years
      - F
      - 2000-01-01
      - 0.0118
      - 0.1043
    * - ...
      - F
      - ...
      - ...
      - ...
    * - 110.00000 years
      - F
      - 2025-01-01
      - 0.0283
      - 0.3647
    * - 3.00000 years
      - M
      - 1999-01-01
      - 0.0443
      - 0.0443
    * - ...
      - M
      - ...
      - ...
      - ...
    * - 110.00000 years
      - M
      - 2025-01-01
      - 0.0204
      - 0.2837


2. Compute Reassessment Probabilities
---------------------------------------

Next, we compute :math:`\rho`, the probability that a person with an asthma diagnosis at time
:math:`t` retains it at time :math:`t + \Delta t`, where :math:`\Delta t` is the ``time_delta``. As
time moves forward by :math:`\Delta t`, so does the person's age. For each sex, we match the
prevalence at age :math:`a` and time :math:`t` with the incidence and prevalence at age
:math:`a + \Delta t` and time :math:`t + \Delta t`:

.. math::

    \rho = \dfrac{
      \phi_{\text{prev}}(t + \Delta t)
      - \phi_{\text{inc}}(t + \Delta t) \cdot (1 - \phi_{\text{prev}}(t))
    }{
      \phi_{\text{prev}}(t)
    }

If the result is below 0 or above 1, we set it to 0 or 1. See the
:ref:`Reassessment Model <reassessment-model>` for the derivation.

Each probability needs the prevalence from the previous timepoint, so we start with the
predictions one ``time_delta`` before ``2000-01-01``. The first reassessment is then at
``2000-01-01``, for both annual and monthly data. The youngest age is 4.


3. Convert the Age to Integer Years
--------------------------------------

Next, we convert the age back to integer years, by taking the mean of the probabilities in each
one-year age interval. If ``time_delta`` is 1 year, this doesn't change the probabilities.


4. Save to CSV File
--------------------

We repeat these steps for each province, ``BC`` and ``CA``, and save the results to
``processed_data/{time_delta_tag}/asthma_reassessment.csv``. The last timepoint is ``2043-01-01``
for ``BC`` and ``2066-01-01`` for ``CA``.


Processed Data
*****************

The reassessment probabilities are generated by ``generate_reassessment_data()`` in
`leap/data_generation/reassessment_data.py
<https://github.com/resplab/leap/blob/main/leap/data_generation/reassessment_data.py>`_
and saved to:

- `leap/processed_data/time_delta_365/asthma_reassessment.csv
  <https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_365/asthma_reassessment.csv>`_
- `leap/processed_data/time_delta_30/asthma_reassessment.csv
  <https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_30/asthma_reassessment.csv>`_

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Column
     - Type
     - Description
   * - ``timepoint``
     - :code:`str`
     - the starting date of the time interval (e.g., ``2000-01-01 00:00:00``);
       covers timepoints from ``2000-01-01`` onward
   * - ``age``
     - :code:`int`
     - age in years, range :math:`[4, 110]`
   * - ``sex``
     - :code:`str`
     - one of ``"F"`` (female) or ``"M"`` (male)
   * - ``province``
     - :code:`str`
     - the 2-letter province code; one of ``"BC"`` (British Columbia) or ``"CA"`` (Canada)
   * - ``prob``
     - :code:`float`
     - :math:`\rho`: the probability that a person with an asthma diagnosis at :math:`t`
       retains their diagnosis at :math:`t + \Delta t`; range :math:`[0, 1]`


leap.data\_generation.reassessment\_data module
*************************************************************

.. automodule:: leap.data_generation.reassessment_data
   :members:
   :undoc-members:
   :show-inheritance: