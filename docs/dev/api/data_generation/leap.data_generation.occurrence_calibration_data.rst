Occurrence Calibration Data
===============================


To run the data generation for the incidence/prevalence calibration:

.. code-block:: bash

   cd LEAP
   python3 leap/data_generation/occurrence_calibration_data.py


This will update the file 
`leap/processed_data/time_delta_365/asthma_occurrence_predictions.csv
<https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_365/asthma_occurrence_predictions.csv>`_.
The ``alpha_incidence`` and ``alpha_prevalence`` columns are filled in with the correction terms.
The file is formatted as follows:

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
        <td>
          <code class="notranslate">datetime</code>
        </td>
        <td>
          The start of the time interval, e.g. <code>2024-01-01</code>
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">age</code></td>
        <td>
          <code class="notranslate">int</code>
        </td>
        <td>
          The age in years, a value in <code class="notranslate">[3, 109]</code>
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">sex</code></td>
        <td>
          <code class="notranslate">str</code>
        </td>
        <td>
          <code class="notranslate">"F"</code> = Female,
          <code class="notranslate">"M"</code> = Male
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">incidence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The asthma incidence predicted by Model 1
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">prevalence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The asthma prevalence predicted by Model 1
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">alpha_incidence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The correction term for the asthma incidence equation
        </td>
      </tr>
      <tr>
        <td><code class="notranslate">alpha_prevalence</code></td>
        <td>
          <code class="notranslate">float</code>
        </td>
        <td>
          The correction term for the asthma prevalence equation
        </td>
      </tr>
    </tbody>
    </table>


If you want to rerun the optimization for the :math:`\beta` parameters, add the flag
``--retrain-beta``:


.. code-block:: bash

   cd LEAP
   python3 leap/data_generation/occurrence_calibration_data.py --retrain-beta



This will update the file `leap/processed_data/time_delta_365/asthma_occurrence_predictions.csv
<https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_365/asthma_occurrence_predictions.csv>`_
as described above, and will also update ``β_fhx_age`` and ``β_abx_age`` in the ``incidence``
parameters in `leap/processed_data/time_delta_365/config.json
<https://github.com/resplab/leap/blob/main/leap/processed_data/time_delta_365/config.json>`_:

.. code-block:: json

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

.. warning::

   Rerunning the beta parameters optimization is slow - could take up to 24 hours.


leap.data\_generation.occurrence\_calibration\_data module
*************************************************************

.. automodule:: leap.data_generation.occurrence_calibration_data
   :members:
   :undoc-members:
   :show-inheritance:
