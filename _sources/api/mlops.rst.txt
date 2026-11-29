Model operations
================

.. currentmodule:: mvtsa.mlops

.. automodule:: mvtsa.mlops
   :no-members:

Configurations, pipelines, model files and registry, experiment tracking, data contracts, drift monitoring, model cards.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   AnalysisPipeline
   ModelRegistry
   ExperimentTracker
   DataContract
   DriftMonitor

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   to_config
   from_config
   save_config
   load_config
   save_model
   load_model
   data_fingerprint
   population_stability_index
   model_card
