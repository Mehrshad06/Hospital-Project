# Book - literature for the project

*[نسخه فارسی / Persian version](README.md)*

Papers that the analysis and models in this repository are based on, grouped by topic.
Every entry says **why it matters for this project**. Open-access PDFs are stored in the topic
folders; papers that are only free to read online (PubMed Central) or paywalled are linked.

```
book/
├── 01_clinical_background/          scoring rules, severity, epidemiology, inter-scorer agreement
├── 02_apnea_detection/              automatic respiratory-event detection and AHI estimation
├── 03_sleep_staging_eeg/            sleep staging from EEG/EOG/EMG
├── 04_arousal_and_other_disorders/  arousals, narcolepsy, leg movements
├── 05_ml_methods_statistics/        validation, leakage, calibration, metrics, model families
├── 06_tools_and_datasets/           MNE, PhysioNet, NSRR, EDF format
├── catalog.csv                      machine-readable list (DOI, arXiv, PMC id, licence, file)
└── README_intro.md                  this introduction (the tables below are generated)
```

> **Licences.** Only open-access copies are stored (Creative Commons, arXiv, publisher open access).
> The repository is private and the PDFs are for the team's own study. If the repository is ever made
> public, check the `license` column of `catalog.csv` first.

## Suggested reading path

1. **What the labels mean** - Berry 2012 (AASM respiratory scoring rules) -> Kapur 2017 (diagnosis
   guideline) -> Malhotra 2021 (why AHI alone is not enough).
2. **How noisy the labels are** - Rosenberg 2013/2014 and Magalang 2013 (human scorers disagree; this
   is the realistic upper bound for any model trained on one lab's scoring).
3. **Detecting apnea automatically** - Mostafa 2019 (review) -> Nikkonen 2019 (SpO2-only baseline)
   -> Park 2024 and Yook 2024 (deep learning on full PSG, events -> AHI -> severity).
4. **Using brain signals (EEG)** - Zhao 2021 (EEG sub-bands separate apnea epochs) and Trang 2025
   (breathing events from EEG + ECG); Vallat 2021 (YASA), Perslev 2021 (U-Sleep), Phan 2022 (review)
   for sleep staging.
5. **Doing it correctly with few patients** - Saeb 2017 (split by subject, not by epoch), Kapoor 2023
   (leakage), Varoquaux 2018 (small samples give wide error bars), Van Calster 2019 (calibration),
   Collins 2024 (TRIPOD+AI reporting).

## Key facts used in this repository

| Topic | Fact | Source |
|---|---|---|
| Apnea | Airflow drop >= 90 % for >= 10 s. Obstructive = effort continues, central = no effort, mixed = both | Berry 2012 |
| Hypopnea (AASM recommended) | Airflow drop >= 30 % for >= 10 s **and** >= 3 % SpO2 desaturation or an arousal | Berry 2012 |
| AHI | (apneas + hypopneas during sleep) / total sleep time in hours; events are counted in the epoch where they start | Berry 2012 |
| OSA severity (adults) | normal < 5, mild 5-15, moderate 15-30, severe >= 30 events/h | Kapur 2017 |
| Label reliability | Human agreement is ~83 % for sleep stages and clearly lower for hypopneas than for apneas | Rosenberg 2013/2014 |
| Validation | Splitting epochs of the same patient into train and test inflates accuracy; split by **subject** | Saeb 2017 |
| Small cohorts | With tens of subjects, cross-validation error bars are several AUC points wide; report CIs | Varoquaux 2018 |
| Model family | Gradient-boosted trees remain the strongest baseline on engineered (tabular) features | Grinsztajn 2022 |

## Note on the references in the team proposal

The proposal (`Proposal.pdf` / `aniya.tex`) cites five works that could not be found by exact title
in Europe PMC: *Kumar 2017, Banerjee 2022, Li 2022, Tomaso 2020, Greco 2020*. Some venues are not
indexed there, so this does not prove they do not exist, but please check them. If they cannot be
found, replace them with verified papers from this list (e.g. Mostafa 2019, Biswal 2018, Park 2024,
Yook 2024, Lundberg 2017). U-Sleep (Perslev 2021) was published in *npj Digital Medicine*, not
*Nature Communications*.

## Adding a paper

Add a row to `catalog.csv` (at least `id, topic, year, authors, title, venue` and a `doi` or `arxiv`
id), then run `python scripts/fetch_papers.py`. The script looks up open-access status in Europe PMC,
downloads the PDF when a legal copy exists, and regenerates both READMEs (Persian `README.md`, English `README.en.md`; Persian notes go in the `why_fa` column).
