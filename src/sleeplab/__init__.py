"""sleeplab - tools for the hospital polysomnography (PSG) project.

Modules
-------
config     data locations (outside git) and constants
domino     readers for the native SOMNOmedics DOMINO database (.fes signals, .anl scoring, .erg results)
export     readers for DOMINO exports (EDF signals + XLSX analysis workbook)
channels   canonical channels, montage aliases, resampling
dataset    anonymised dataset layout, loaders and AASM clinical indices
anonymize  pseudonymisation and identifier scanning
features   30-s epoch feature extraction
evaluate   subject-grouped validation, bootstrap CIs, agreement statistics
plotting   shared figure style
"""
__version__ = "1.0.0"
