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

## 1. Clinical background, scoring rules and label reliability

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2023 | **The AASM Manual for the Scoring of Sleep and Associated Events, Version 3** - Troester MM et al., *American Academy of Sleep Medicine* | [link](https://aasm.org/clinical-resources/scoring-manual/) | The scoring standard used by the hospital (paywalled - link only). |
| 2023 | **International Classification of Sleep Disorders, 3rd ed., text revision (ICSD-3-TR)** - American Academy of Sleep Medicine, *AASM* | [link](https://aasm.org/clinical-resources/international-classification-sleep-disorders/) | Diagnostic criteria of all sleep disorders (paywalled - link only). |
| 2021 | **Metrics of sleep apnea severity: beyond the apnea-hypopnea index** - Malhotra A et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsab030) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC8271129/) | Limits of AHI; alternative metrics (hypoxic burden, arousals, event duration) we can compute. |
| 2019 | **The hypoxic burden of sleep apnoea predicts cardiovascular disease-related mortality: the Osteoporotic Fractures in Men Study and the Sleep Heart Health Study** - Azarbarzin A et al., *Eur Heart J* [doi](https://doi.org/10.1093/eurheartj/ehy624) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC6451769/) | SpO2-area metric that predicts outcomes better than AHI. |
| 2019 | **Estimation of the global prevalence and burden of obstructive sleep apnoea: a literature-based analysis** - Benjafield AV et al., *Lancet Respir Med* [doi](https://doi.org/10.1016/S2213-2600(19)30198-5) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007763/) | About one billion adults with OSA: motivation and prevalence context. |
| 2017 | **Clinical practice guideline for diagnostic testing for adult obstructive sleep apnea: an AASM clinical practice guideline** - Kapur VK et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.6506) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC5337595/) | When PSG is required and how AHI severity (5/15/30 per hour) is used clinically. |
| 2015 | **Prevalence of sleep-disordered breathing in the general population: the HypnoLaus study** - Heinzer R et al., *Lancet Respir Med* [doi](https://doi.org/10.1016/S2213-2600(15)00043-0) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC4404207/) | Population AHI distribution; shows how much the scoring rule changes prevalence. |
| 2014 | **The American Academy of Sleep Medicine inter-scorer reliability program: respiratory events** - Rosenberg RS et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.3630) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC3960390/) | Hypopnea agreement is much lower than apnea agreement -> label noise in our targets. |
| 2013 | **Agreement in the scoring of respiratory events and sleep among international sleep centers** - Magalang UJ et al., *Sleep* [doi](https://doi.org/10.5665/sleep.2552) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612261/) | Human inter-scorer agreement = realistic ceiling for a model trained on one lab's scoring. |
| 2013 | **Increased prevalence of sleep-disordered breathing in adults** - Peppard PE et al., *Am J Epidemiol* [doi](https://doi.org/10.1093/aje/kws342) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC3639722/) | Prevalence by sex, age and BMI in a population cohort. |
| 2013 | **The American Academy of Sleep Medicine inter-scorer reliability program: sleep stage scoring** - Rosenberg RS et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.2350) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC3525994/) | About 83% stage agreement between human scorers; N1 is the least reliable stage. |
| 2012 | **Rules for scoring respiratory events in sleep: update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events** - Berry RB et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.2172) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/) | Official definitions of apnea, hypopnea (>=30% flow drop + 3% desaturation or arousal) and RERA - the rules behind our labels. |
| 2008 | **The epidemiology of adult obstructive sleep apnea** - Punjabi NM, *Proc Am Thorac Soc* [doi](https://doi.org/10.1513/pats.200709-155MG) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC2645248/) | Risk factors (BMI, age, male sex) - basis for our demographic statistics. |
| 1993 | **The occurrence of sleep-disordered breathing among middle-aged adults** - Young T et al., *N Engl J Med* [doi](https://doi.org/10.1056/NEJM199304293281704) | paywalled | Classic Wisconsin cohort prevalence study (paywalled - link only). |

## 2. Automatic apnea / hypopnea detection and AHI estimation

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2025 | **Artificial intelligence-based approaches for sleep-related breathing events identification using EEG and ECG signals** - Trang NTH et al., *Sleep Breath* [doi](https://doi.org/10.1007/s11325-025-03442-9) | [PDF](02_apnea_detection/2025_Trang_Artificial_intelligencebased_approaches_for_sleeprelated_breathing.pdf) | Breathing events from EEG + ECG only - the 'brain signals' angle of this project. |
| 2024 | **A deep learning algorithm model to automatically score and grade obstructive sleep apnea in adult polysomnography** - Park MJ et al., *Digital Health* [doi](https://doi.org/10.1177/20552076241291707) | [PDF](02_apnea_detection/2024_Park_A_deep_learning_algorithm_model_to.pdf) | 1000 PSGs; a deep model scores respiratory events and grades OSA severity - closest to our goal. |
| 2024 | **Deep learning of sleep apnea-hypopnea events for accurate classification of obstructive sleep apnea and determination of clinical severity** - Yook S et al., *Sleep Med* [doi](https://doi.org/10.1016/j.sleep.2024.01.015) | [PDF](02_apnea_detection/2024_Yook_Deep_learning_of_sleep_apneahypopnea_events.pdf) | Event-level deep learning -> AHI -> severity; evaluation design we follow. |
| 2022 | **Automated scoring of respiratory events in sleep with a single effort belt and deep neural networks** - Nassi TE et al., *IEEE Trans Biomed Eng* [doi](https://doi.org/10.1109/TBME.2021.3136753) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC9119908/) | Event detection from one effort belt (large cohort); event-level evaluation. |
| 2021 | **Digital oximetry biomarkers for assessing respiratory function: standards of measurement, physiological interpretation, and clinical use** - Levy J et al., *npj Digit Med* [doi](https://doi.org/10.1038/s41746-020-00373-5) | [PDF](02_apnea_detection/2021_Levy_Digital_oximetry_biomarkers_for_assessing_respiratory.pdf) | Standard SpO2 features (ODI, T90, desaturation area) used in our feature set. |
| 2021 | **Apnea detection in polysomnographic recordings using machine learning techniques** - Piorecky M et al., *Diagnostics* [doi](https://doi.org/10.3390/diagnostics11122302) | [PDF](02_apnea_detection/2021_Piorecky_Apnea_detection_in_polysomnographic_recordings_using.pdf) | Classical ML on PSG features for apnea detection; comparable feature engineering. |
| 2021 | **Classification of sleep apnea based on EEG sub-band signal characteristics** - Zhao X et al., *Sci Rep* [doi](https://doi.org/10.1038/s41598-021-85138-0) | [PDF](02_apnea_detection/2021_Zhao_Classification_of_sleep_apnea_based_on.pdf) | EEG band-power features separate apnea from normal-breathing epochs. |
| 2019 | **A systematic review of detecting sleep apnea using deep learning** - Mostafa SS et al., *Sensors* [doi](https://doi.org/10.3390/s19224934) | [PDF](02_apnea_detection/2019_Mostafa_A_systematic_review_of_detecting_sleep.pdf) | Overview of signals (SpO2, ECG, airflow) and architectures for apnea detection. |
| 2019 | **Artificial neural network analysis of the oxygen saturation signal enables accurate diagnostics of sleep apnea** - Nikkonen S et al., *Sci Rep* [doi](https://doi.org/10.1038/s41598-019-49330-7) | [PDF](02_apnea_detection/2019_Nikkonen_Artificial_neural_network_analysis_of_the.pdf) | SpO2-only AHI estimation - a strong, simple baseline for our AHI models. |
| 2019 | **Automated sleep apnea detection in raw respiratory signals using long short-term memory neural networks** - Van Steenkiste T et al., *IEEE J Biomed Health Inform* [doi](https://doi.org/10.1109/JBHI.2018.2886064) | paywalled | LSTM on raw respiratory signals (paywalled - link only). |
| 2018 | **Expert-level sleep scoring with deep neural networks** - Biswal S et al., *J Am Med Inform Assoc* [doi](https://doi.org/10.1093/jamia/ocy131) | [PDF](02_apnea_detection/2018_Biswal_Expertlevel_sleep_scoring_with_deep_neural.pdf) | One system for staging, apnea, arousal and limb movements on about 10 000 PSGs. |
| 2000 | **The apnea-ECG database** - Penzel T et al., *Computers in Cardiology* [doi](https://doi.org/10.1109/CIC.2000.898505) | [link](https://physionet.org/content/apnea-ecg/1.0.0/) | Classic public benchmark for minute-by-minute apnea detection from ECG (dataset page on PhysioNet). |

## 3. Sleep staging from EEG (brain signals)

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2022 | **Automatic sleep staging of EEG signals: recent development, challenges, and future directions** - Phan H et al., *Physiol Meas* [doi](https://doi.org/10.1088/1361-6579/ac6049) [arXiv](https://arxiv.org/abs/2111.08446) | [PDF](03_sleep_staging_eeg/2022_Phan_Automatic_sleep_staging_of_EEG_signals.pdf) | Up-to-date review of EEG staging and open problems. |
| 2021 | **Interrater sleep stage scoring reliability between manual scoring from two European sleep centers and automatic scoring performed by the artificial intelligence-based Stanford-STAGES algorithm** - Cesari M et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.9174) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC8314654/) | Automatic staging vs two human centres - how to judge 'good enough'. |
| 2021 | **RobustSleepNet: transfer learning for automated sleep staging at scale** - Guillot A et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2021.3098968) [arXiv](https://arxiv.org/abs/2101.02452) | [PDF](03_sleep_staging_eeg/2021_Guillot_RobustSleepNet_transfer_learning_for_automated_sleep.pdf) | Montage-agnostic staging and transfer learning to a new lab. |
| 2021 | **Automatic sleep stage classification with deep residual networks in a mixed-cohort setting** - Olesen AN et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsaa161) [arXiv](https://arxiv.org/abs/2008.09416) | [PDF](03_sleep_staging_eeg/2021_Olesen_Automatic_sleep_stage_classification_with_deep.pdf) | Performance drops across cohorts - why we validate across our two data sources. |
| 2021 | **U-Sleep: resilient high-frequency sleep staging** - Perslev M et al., *npj Digit Med* [doi](https://doi.org/10.1038/s41746-021-00440-5) | [PDF](03_sleep_staging_eeg/2021_Perslev_USleep_resilient_highfrequency_sleep_staging.pdf) | Trained on 15 000+ PSGs from many cohorts; generalises across labs and montages. |
| 2021 | **An open-source, high-performance tool for automated sleep staging** - Vallat R et al., *eLife* [doi](https://doi.org/10.7554/eLife.70092) | [PDF](03_sleep_staging_eeg/2021_Vallat_An_opensource_highperformance_tool_for_automated.pdf) | YASA: pre-trained LightGBM staging we use as an EEG baseline (no training needed). |
| 2020 | **Deep learning enables sleep staging from photoplethysmogram for patients with suspected sleep apnea** - Korkalainen H et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsaa098) | [PDF](03_sleep_staging_eeg/2020_Korkalainen_Deep_learning_enables_sleep_staging_from.pdf) | Staging without EEG in an OSA population (similar to our patients). |
| 2019 | **U-Time: a fully convolutional network for time series segmentation applied to sleep staging** - Perslev M et al., *NeurIPS* [arXiv](https://arxiv.org/abs/1910.11162) | [PDF](03_sleep_staging_eeg/2019_Perslev_UTime_a_fully_convolutional_network_for.pdf) | Fully convolutional segmentation - also usable for apnea event segmentation. |
| 2019 | **SeqSleepNet: end-to-end hierarchical recurrent neural network for sequence-to-sequence automatic sleep staging** - Phan H et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2019.2896659) [arXiv](https://arxiv.org/abs/1809.10932) | [PDF](03_sleep_staging_eeg/2019_Phan_SeqSleepNet_endtoend_hierarchical_recurrent_neural_network.pdf) | Sequence-to-sequence staging using the context of neighbouring epochs. |
| 2017 | **DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG** - Supratak A et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2017.2721116) [arXiv](https://arxiv.org/abs/1703.04046) | [PDF](03_sleep_staging_eeg/2017_Supratak_DeepSleepNet_a_model_for_automatic_sleep.pdf) | CNN + BiLSTM on raw single-channel EEG; reference architecture. |

## 4. Arousals and other sleep disorders

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2020 | **Automatic detection of cortical arousals in sleep and their contribution to daytime sleepiness** - Brink-Kjaer A et al., *Clin Neurophysiol* [doi](https://doi.org/10.1016/j.clinph.2020.02.027) [arXiv](https://arxiv.org/abs/1906.01700) | [PDF](04_arousal_and_other_disorders/2020_BrinkKjaer_Automatic_detection_of_cortical_arousals_in.pdf) | Deep EEG arousal detector; arousals are part of the hypopnea definition. |
| 2018 | **You snooze, you win: the PhysioNet/Computing in Cardiology Challenge 2018** - Ghassemi MM et al., *Comput Cardiol* [doi](https://doi.org/10.22489/CinC.2018.049) | [PDF](04_arousal_and_other_disorders/2018_Ghassemi_You_snooze_you_win_the_PhysioNetComputing.pdf) | Arousal detection challenge on 1 983 PSGs (EEG/EMG/respiratory arousals). |
| 2018 | **Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy** - Stephansen JB et al., *Nat Commun* [doi](https://doi.org/10.1038/s41467-018-07229-3) | [PDF](04_arousal_and_other_disorders/2018_Stephansen_Neural_network_analysis_of_sleep_stages.pdf) | EEG-derived hypnodensity diagnoses narcolepsy - diagnosis beyond apnea (present in our cohort). |
| 2016 | **World Association of Sleep Medicine (WASM) 2016 standards for recording and scoring leg movements in polysomnograms** - Ferri R et al., *Sleep Med* [doi](https://doi.org/10.1016/j.sleep.2016.10.010) | paywalled | Scoring rules for PLM (PLMD occurs in our cohort) - link only. |

## 5. Machine-learning methodology and statistics

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2024 | **TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods** - Collins GS et al., *BMJ* [doi](https://doi.org/10.1136/bmj-2023-078378) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/) | Reporting checklist for our model write-up. |
| 2023 | **Leakage and the reproducibility crisis in machine-learning-based science** - Kapoor S et al., *Patterns* [doi](https://doi.org/10.1016/j.patter.2023.100804) [arXiv](https://arxiv.org/abs/2207.07048) | [PDF](05_ml_methods_statistics/2023_Kapoor_Leakage_and_the_reproducibility_crisis_in.pdf) | Taxonomy of data leakage (e.g. scorer-derived features) that we guard against. |
| 2022 | **Why do tree-based models still outperform deep learning on typical tabular data?** - Grinsztajn L et al., *NeurIPS Datasets and Benchmarks* [arXiv](https://arxiv.org/abs/2207.08815) | [PDF](05_ml_methods_statistics/2022_Grinsztajn_Why_do_treebased_models_still_outperform.pdf) | Explains why gradient boosting wins on engineered epoch features. |
| 2020 | **The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation** - Chicco D et al., *BMC Genomics* [doi](https://doi.org/10.1186/s12864-019-6413-7) | [PDF](05_ml_methods_statistics/2020_Chicco_The_advantages_of_the_Matthews_correlation.pdf) | MCC as a single imbalance-robust metric. |
| 2020 | **Calculating the sample size required for developing a clinical prediction model** - Riley RD et al., *BMJ* [doi](https://doi.org/10.1136/bmj.m441) | paywalled | How many patients a patient-level model needs (link only). |
| 2019 | **Optuna: a next-generation hyperparameter optimization framework** - Akiba T et al., *KDD* [doi](https://doi.org/10.1145/3292500.3330701) [arXiv](https://arxiv.org/abs/1907.10902) | [PDF](05_ml_methods_statistics/2019_Akiba_Optuna_a_nextgeneration_hyperparameter_optimization_framework.pdf) | Hyper-parameter search (nested inside subject-wise CV). |
| 2019 | **Calibration: the Achilles heel of predictive analytics** - Van Calster B et al., *BMC Med* [doi](https://doi.org/10.1186/s12916-019-1466-7) | [PDF](05_ml_methods_statistics/2019_Van_Calibration_the_Achilles_heel_of_predictive.pdf) | Why we calibrate probabilities and report calibration curves. |
| 2018 | **Cross-validation failure: small sample sizes lead to large error bars** - Varoquaux G, *NeuroImage* [doi](https://doi.org/10.1016/j.neuroimage.2017.06.061) [arXiv](https://arxiv.org/abs/1706.07581) | [PDF](05_ml_methods_statistics/2018_Varoquaux_Crossvalidation_failure_small_sample_sizes_lead.pdf) | With tens of subjects CV error bars are wide -> we report bootstrap CIs over subjects. |
| 2017 | **LightGBM: a highly efficient gradient boosting decision tree** - Ke G et al., *NeurIPS* | [PDF](05_ml_methods_statistics/2017_Ke_LightGBM_a_highly_efficient_gradient_boosting.pdf) | Main tabular model used in this project. |
| 2017 | **A unified approach to interpreting model predictions** - Lundberg SM et al., *NeurIPS* [arXiv](https://arxiv.org/abs/1705.07874) | [PDF](05_ml_methods_statistics/2017_Lundberg_A_unified_approach_to_interpreting_model.pdf) | SHAP explanations of feature importance. |
| 2017 | **The need to approximate the use-case in clinical machine learning** - Saeb S et al., *GigaScience* [doi](https://doi.org/10.1093/gigascience/gix019) | [PDF](05_ml_methods_statistics/2017_Saeb_The_need_to_approximate_the_usecase.pdf) | Record-wise CV massively overestimates accuracy -> we always split by subject. |
| 2016 | **XGBoost: a scalable tree boosting system** - Chen T et al., *KDD* [doi](https://doi.org/10.1145/2939672.2939785) [arXiv](https://arxiv.org/abs/1603.02754) | [PDF](05_ml_methods_statistics/2016_Chen_XGBoost_a_scalable_tree_boosting_system.pdf) | Alternative gradient-boosting implementation. |
| 2016 | **Deep residual learning for image recognition** - He K et al., *CVPR* [doi](https://doi.org/10.1109/CVPR.2016.90) [arXiv](https://arxiv.org/abs/1512.03385) | [PDF](05_ml_methods_statistics/2016_He_Deep_residual_learning_for_image_recognition.pdf) | Residual blocks used in our 1D-CNN. |
| 2016 | **A guideline of selecting and reporting intraclass correlation coefficients for reliability research** - Koo TK et al., *J Chiropr Med* [doi](https://doi.org/10.1016/j.jcm.2016.02.012) | [free online](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/) | ICC choice for AHI agreement between model and scorer. |
| 2015 | **U-Net: convolutional networks for biomedical image segmentation** - Ronneberger O et al., *MICCAI* [doi](https://doi.org/10.1007/978-3-319-24574-4_28) [arXiv](https://arxiv.org/abs/1505.04597) | [PDF](05_ml_methods_statistics/2015_Ronneberger_UNet_convolutional_networks_for_biomedical_image.pdf) | Encoder-decoder design behind U-Time/U-Sleep and event segmentation. |
| 2015 | **The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets** - Saito T et al., *PLoS One* [doi](https://doi.org/10.1371/journal.pone.0118432) | [PDF](05_ml_methods_statistics/2015_Saito_The_precisionrecall_plot_is_more_informative.pdf) | Events are the minority class -> we report PR-AUC next to ROC-AUC. |
| 2002 | **SMOTE: synthetic minority over-sampling technique** - Chawla NV et al., *J Artif Intell Res* [doi](https://doi.org/10.1613/jair.953) [arXiv](https://arxiv.org/abs/1106.1813) | [PDF](05_ml_methods_statistics/2002_Chawla_SMOTE_synthetic_minority_oversampling_technique.pdf) | Suggested in the team proposal; we prefer class weights (SMOTE on correlated epochs leaks). |
| 1986 | **Statistical methods for assessing agreement between two methods of clinical measurement** - Bland JM et al., *Lancet* [doi](https://doi.org/10.1016/S0140-6736(86)90837-8) | paywalled | Bland-Altman limits of agreement for predicted vs scored AHI (link only). |

## 6. Tools and public datasets

| Year | Paper | Get it | Why it matters for this project |
|---|---|---|---|
| 2018 | **The National Sleep Research Resource: towards a sleep data commons** - Zhang GQ et al., *J Am Med Inform Assoc* [doi](https://doi.org/10.1093/jamia/ocy064) | [PDF](06_tools_and_datasets/2018_Zhang_The_National_Sleep_Research_Resource_towards.pdf) | NSRR (SHHS, MESA, ...): tens of thousands of scored PSGs for pre-training and validation. |
| 2013 | **MEG and EEG data analysis with MNE-Python** - Gramfort A et al., *Front Neurosci* [doi](https://doi.org/10.3389/fnins.2013.00267) | [PDF](06_tools_and_datasets/2013_Gramfort_MEG_and_EEG_data_analysis_with.pdf) | MNE-Python, used to read and inspect EDF. |
| 2003 | **European data format 'plus' (EDF+), an EDF alike standard format for the exchange of physiological data** - Kemp B et al., *Clin Neurophysiol* [doi](https://doi.org/10.1016/S1388-2457(03)00123-8) | [link](https://www.edfplus.info/) | EDF/EDF+ specification of the exported files (link only). |
| 2000 | **PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals** - Goldberger AL et al., *Circulation* [doi](https://doi.org/10.1161/01.CIR.101.23.e215) | paywalled | PhysioNet: public PSG datasets for external validation. |

*62 references, 37 PDFs in this folder. Generated from `catalog.csv` by `scripts/fetch_papers.py`.*
