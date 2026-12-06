"""Source package for the dissertation
"Zero-Shot Time-Series Foundation Models vs. Classical Baselines for Retail Forecasting"
(Chirag Jain, Liverpool John Moores University in collaboration with upGrad).

The package is organised by concern:

* ``src.data``           dataset acquisition, parsing, validation and panel construction
* ``src.features``       issue-time (leakage-free) feature construction
* ``src.models``         forecasting models behind a common adapter interface
* ``src.evaluation``     rolling origins, backtesting, metrics, events and recovery
* ``src.experiments``    experiment drivers mapped to dissertation sections
* ``src.statistics``     optional dependence-aware inference (Appendix F)
* ``src.benchmarking``   computational measurement utilities (Section 5.5, Appendix G.2)
* ``src.economics``      operational cost, crossing, Pareto and inventory analyses
* ``src.visualisation``  publication tables and figures
* ``src.utilities``      configuration, logging, storage, hashing and manifests

The repository has NOT been runtime-validated by its author; see IMPLEMENTATION_NOTES.md.
"""

__version__ = "1.0.0"
