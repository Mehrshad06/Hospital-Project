# کتابخانه - مقاله‌های پروژه

*[English version](README.en.md)*

مقاله‌هایی که تحلیل‌ها و مدل‌های این مخزن بر آن‌ها تکیه دارند، بر اساس موضوع. برای هر مقاله نوشته شده
**چرا برای این پروژه مهم است**. PDFهای دسترسی آزاد در پوشه‌ی هر موضوع هستند؛ مقاله‌هایی که فقط
آنلاین رایگان‌اند (PubMed Central) یا پولی‌اند، با لینک آمده‌اند.

```
book/
├── 01_clinical_background/          قواعد امتیازدهی، شدت بیماری، همه‌گیرشناسی، توافق امتیازدهنده‌ها
├── 02_apnea_detection/              تشخیص خودکار رویدادهای تنفسی و تخمین AHI
├── 03_sleep_staging_eeg/            مرحله‌بندی خواب از EEG/EOG/EMG
├── 04_arousal_and_other_disorders/  arousal، نارکولپسی، حرکات پا
├── 05_ml_methods_statistics/        اعتبارسنجی، نشت داده، کالیبراسیون، معیارها، خانواده‌های مدل
├── 06_tools_and_datasets/           MNE، PhysioNet، NSRR، فرمت EDF
├── catalog.csv                      فهرست ماشین‌خوان (DOI، arXiv، شناسه‌ی PMC، مجوز، فایل)
└── README_intro*.md                 همین مقدمه (جدول‌های پایین خودکار ساخته می‌شوند)
```

> **مجوزها.** فقط نسخه‌های دسترسی آزاد ذخیره شده‌اند (Creative Commons، arXiv، دسترسی آزاد ناشر).
> مخزن خصوصی است و PDFها برای مطالعه‌ی خودِ تیم‌اند. اگر روزی مخزن عمومی شد، اول ستون `license`
> در `catalog.csv` را بررسی کنید.

## مسیر پیشنهادی مطالعه

1. **برچسب‌ها یعنی چه** - Berry 2012 (قواعد امتیازدهی تنفسی AASM) → Kapur 2017 (راهنمای تشخیص)
   → Malhotra 2021 (چرا AHI به‌تنهایی کافی نیست).
2. **برچسب‌ها چقدر نویزی‌اند** - Rosenberg 2013/2014 و Magalang 2013 (امتیازدهنده‌های انسانی با هم
   اختلاف دارند؛ این سقفِ واقعیِ هر مدلی است که روی امتیازدهیِ یک آزمایشگاه آموزش ببیند).
3. **تشخیص خودکار آپنه** - Mostafa 2019 (مرور) → Nikkonen 2019 (پایه‌ی ساده فقط با SpO2)
   → Park 2024 و Yook 2024 (یادگیری عمیق روی PSG کامل: رویدادها → AHI → شدت).
4. **استفاده از سیگنال مغزی (EEG)** - Zhao 2021 (زیرباندهای EEG اپک‌های آپنه را جدا می‌کنند) و
   Trang 2025 (رویدادهای تنفسی از EEG + ECG)؛ برای مرحله‌بندی خواب Vallat 2021 (YASA)،
   Perslev 2021 (U-Sleep) و Phan 2022 (مرور).
5. **درست انجام‌دادن کار با تعداد کم بیمار** - Saeb 2017 (تقسیم بر اساس فرد، نه اپک)، Kapoor 2023
   (نشت داده)، Varoquaux 2018 (نمونه‌ی کم یعنی بازه‌ی خطای پهن)، Van Calster 2019 (کالیبراسیون)،
   Collins 2024 (گزارش‌دهی TRIPOD+AI).

## حقایق کلیدی که در این مخزن استفاده شده

| موضوع | حقیقت | منبع |
|---|---|---|
| آپنه | افت جریان هوا ≥ ۹۰٪ به مدت ≥ ۱۰ ثانیه. انسدادی = تلاش تنفسی ادامه دارد، مرکزی = تلاشی نیست، مختلط = هر دو | Berry 2012 |
| هیپوپنه (قاعده‌ی پیشنهادی AASM) | افت جریان هوا ≥ ۳۰٪ به مدت ≥ ۱۰ ثانیه **و** افت SpO2 ≥ ۳٪ یا یک arousal | Berry 2012 |
| AHI | (آپنه‌ها + هیپوپنه‌ها در خواب) / زمان کل خواب به ساعت؛ هر رویداد در اپکی شمرده می‌شود که در آن شروع شده | Berry 2012 |
| شدت OSA (بزرگسالان) | نرمال < ۵، خفیف ۵ تا ۱۵، متوسط ۱۵ تا ۳۰، شدید ≥ ۳۰ رویداد در ساعت | Kapur 2017 |
| قابلیت‌اعتماد برچسب | توافق انسان‌ها برای مراحل خواب حدود ۸۳٪ است و برای هیپوپنه به‌وضوح کمتر از آپنه | Rosenberg 2013/2014 |
| اعتبارسنجی | تقسیم اپک‌های یک بیمار بین آموزش و آزمون، دقت را بیش از واقع نشان می‌دهد؛ بر اساس **فرد** تقسیم کنید | Saeb 2017 |
| گروه‌های کوچک | با چند ده نفر، بازه‌ی خطای cross-validation چند واحد AUROC پهنا دارد؛ بازه‌ی اطمینان گزارش کنید | Varoquaux 2018 |
| خانواده‌ی مدل | درخت‌های gradient boosting هنوز قوی‌ترین پایه روی ویژگی‌های جدولی هستند | Grinsztajn 2022 |

## نکته درباره‌ی مراجعِ پروپوزال تیم

پروپوزال (`Proposal.pdf` / `aniya.tex`) به پنج کار ارجاع می‌دهد که با عنوان دقیق در Europe PMC پیدا
نشدند: *Kumar 2017، Banerjee 2022، Li 2022، Tomaso 2020، Greco 2020*. بعضی از مجله‌ها/کنفرانس‌ها در آنجا
نمایه نمی‌شوند، پس این ثابت نمی‌کند وجود ندارند، ولی لطفاً بررسی‌شان کنید. اگر پیدا نشدند، با مقاله‌های
تأییدشده‌ی همین فهرست جایگزینشان کنید (مثلاً Mostafa 2019، Biswal 2018، Park 2024، Yook 2024،
Lundberg 2017). مقاله‌ی U-Sleep (Perslev 2021) در *npj Digital Medicine* چاپ شده، نه *Nature Communications*.

## اضافه‌کردن یک مقاله

یک ردیف به `catalog.csv` اضافه کنید (دست‌کم `id, topic, year, authors, title, venue` و یک `doi` یا
شناسه‌ی `arxiv`؛ ستون `why_fa` برای توضیح فارسی)، بعد `python scripts/fetch_papers.py` را اجرا کنید.
اسکریپت وضعیت دسترسی آزاد را در Europe PMC می‌گیرد، اگر نسخه‌ی قانونی باشد PDF را دانلود می‌کند و هر دو
README را دوباره می‌سازد.

## ۱. پیش‌زمینه‌ی بالینی، قواعد امتیازدهی و قابلیت‌اعتماد برچسب‌ها

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2023 | **The AASM Manual for the Scoring of Sleep and Associated Events, Version 3** - Troester MM et al., *American Academy of Sleep Medicine* | [لینک](https://aasm.org/clinical-resources/scoring-manual/) | استاندارد امتیازدهی‌ای که بیمارستان استفاده می‌کند (پولی - فقط لینک). |
| 2023 | **International Classification of Sleep Disorders, 3rd ed., text revision (ICSD-3-TR)** - American Academy of Sleep Medicine, *AASM* | [لینک](https://aasm.org/clinical-resources/international-classification-sleep-disorders/) | معیارهای تشخیصی همه‌ی اختلالات خواب (پولی - فقط لینک). |
| 2021 | **Metrics of sleep apnea severity: beyond the apnea-hypopnea index** - Malhotra A et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsab030) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC8271129/) | محدودیت‌های AHI؛ شاخص‌های جایگزین (بار هیپوکسیک، arousal، مدت رویداد) که می‌توانیم حساب کنیم. |
| 2019 | **The hypoxic burden of sleep apnoea predicts cardiovascular disease-related mortality: the Osteoporotic Fractures in Men Study and the Sleep Heart Health Study** - Azarbarzin A et al., *Eur Heart J* [doi](https://doi.org/10.1093/eurheartj/ehy624) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC6451769/) | شاخص مساحت افت SpO2 که مرگ‌ومیر را بهتر از AHI پیش‌بینی می‌کند. |
| 2019 | **Estimation of the global prevalence and burden of obstructive sleep apnoea: a literature-based analysis** - Benjafield AV et al., *Lancet Respir Med* [doi](https://doi.org/10.1016/S2213-2600(19)30198-5) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007763/) | حدود یک میلیارد بزرگسال مبتلا به OSA: انگیزه و زمینه‌ی شیوع. |
| 2017 | **Clinical practice guideline for diagnostic testing for adult obstructive sleep apnea: an AASM clinical practice guideline** - Kapur VK et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.6506) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC5337595/) | چه زمانی PSG لازم است و آستانه‌های شدت AHI (۵/۱۵/۳۰ در ساعت) در بالین چطور استفاده می‌شوند. |
| 2015 | **Prevalence of sleep-disordered breathing in the general population: the HypnoLaus study** - Heinzer R et al., *Lancet Respir Med* [doi](https://doi.org/10.1016/S2213-2600(15)00043-0) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC4404207/) | توزیع AHI در جمعیت عمومی؛ نشان می‌دهد قاعده‌ی امتیازدهی چقدر شیوع را تغییر می‌دهد. |
| 2014 | **The American Academy of Sleep Medicine inter-scorer reliability program: respiratory events** - Rosenberg RS et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.3630) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC3960390/) | توافق روی هیپوپنه خیلی کمتر از آپنه است → نویز در برچسب‌های ما. |
| 2013 | **Agreement in the scoring of respiratory events and sleep among international sleep centers** - Magalang UJ et al., *Sleep* [doi](https://doi.org/10.5665/sleep.2552) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612261/) | توافق امتیازدهنده‌های انسانی = سقف واقعی برای مدلی که روی امتیازدهیِ یک آزمایشگاه آموزش ببیند. |
| 2013 | **Increased prevalence of sleep-disordered breathing in adults** - Peppard PE et al., *Am J Epidemiol* [doi](https://doi.org/10.1093/aje/kws342) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC3639722/) | شیوع بر حسب جنس، سن و BMI در یک جمعیت عمومی. |
| 2013 | **The American Academy of Sleep Medicine inter-scorer reliability program: sleep stage scoring** - Rosenberg RS et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.2350) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC3525994/) | حدود ۸۳٪ توافق بین امتیازدهنده‌ها در مراحل خواب؛ N1 کم‌اعتمادترین مرحله است. |
| 2012 | **Rules for scoring respiratory events in sleep: update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events** - Berry RB et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.2172) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/) | تعریف رسمی آپنه، هیپوپنه (افت جریان ≥ ۳۰٪ + افت ۳٪ اکسیژن یا arousal) و RERA - قواعدی که برچسب‌های ما بر آن‌ها استوار است. |
| 2008 | **The epidemiology of adult obstructive sleep apnea** - Punjabi NM, *Proc Am Thorac Soc* [doi](https://doi.org/10.1513/pats.200709-155MG) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC2645248/) | عوامل خطر (BMI، سن، مرد بودن) - پایه‌ی آمار جمعیتی ما. |
| 1993 | **The occurrence of sleep-disordered breathing among middle-aged adults** - Young T et al., *N Engl J Med* [doi](https://doi.org/10.1056/NEJM199304293281704) | پولی | مطالعه‌ی کلاسیک شیوع در گروه ویسکانسین (پولی - فقط لینک). |

## ۲. تشخیص خودکار آپنه/هیپوپنه و تخمین AHI

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2025 | **Artificial intelligence-based approaches for sleep-related breathing events identification using EEG and ECG signals** - Trang NTH et al., *Sleep Breath* [doi](https://doi.org/10.1007/s11325-025-03442-9) | [PDF](02_apnea_detection/2025_Trang_Artificial_intelligencebased_approaches_for_sleeprelated_breathing.pdf) | رویدادهای تنفسی فقط از EEG + ECG - زاویه‌ی «سیگنال مغزی» این پروژه. |
| 2024 | **A deep learning algorithm model to automatically score and grade obstructive sleep apnea in adult polysomnography** - Park MJ et al., *Digital Health* [doi](https://doi.org/10.1177/20552076241291707) | [PDF](02_apnea_detection/2024_Park_A_deep_learning_algorithm_model_to.pdf) | ۱۰۰۰ PSG؛ مدل عمیق رویدادهای تنفسی را امتیاز می‌دهد و شدت OSA را درجه‌بندی می‌کند - نزدیک‌ترین کار به هدف ما. |
| 2024 | **Deep learning of sleep apnea-hypopnea events for accurate classification of obstructive sleep apnea and determination of clinical severity** - Yook S et al., *Sleep Med* [doi](https://doi.org/10.1016/j.sleep.2024.01.015) | [PDF](02_apnea_detection/2024_Yook_Deep_learning_of_sleep_apneahypopnea_events.pdf) | یادگیری عمیق در سطح رویداد → AHI → شدت؛ طراحی ارزیابی‌ای که دنبال کردیم. |
| 2022 | **Automated scoring of respiratory events in sleep with a single effort belt and deep neural networks** - Nassi TE et al., *IEEE Trans Biomed Eng* [doi](https://doi.org/10.1109/TBME.2021.3136753) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC9119908/) | تشخیص رویداد با یک کمربند تلاش تنفسی (گروه بزرگ)؛ ارزیابی در سطح رویداد. |
| 2021 | **Digital oximetry biomarkers for assessing respiratory function: standards of measurement, physiological interpretation, and clinical use** - Levy J et al., *npj Digit Med* [doi](https://doi.org/10.1038/s41746-020-00373-5) | [PDF](02_apnea_detection/2021_Levy_Digital_oximetry_biomarkers_for_assessing_respiratory.pdf) | ویژگی‌های استاندارد SpO2 (ODI، T90، مساحت افت) که در مجموعه‌ی ویژگی ما هست. |
| 2021 | **Apnea detection in polysomnographic recordings using machine learning techniques** - Piorecky M et al., *Diagnostics* [doi](https://doi.org/10.3390/diagnostics11122302) | [PDF](02_apnea_detection/2021_Piorecky_Apnea_detection_in_polysomnographic_recordings_using.pdf) | یادگیری ماشین کلاسیک روی ویژگی‌های PSG برای تشخیص آپنه؛ مهندسی ویژگی قابل مقایسه با ما. |
| 2021 | **Classification of sleep apnea based on EEG sub-band signal characteristics** - Zhao X et al., *Sci Rep* [doi](https://doi.org/10.1038/s41598-021-85138-0) | [PDF](02_apnea_detection/2021_Zhao_Classification_of_sleep_apnea_based_on.pdf) | ویژگی‌های توان باندهای EEG اپک‌های آپنه را از تنفس عادی جدا می‌کنند. |
| 2019 | **A systematic review of detecting sleep apnea using deep learning** - Mostafa SS et al., *Sensors* [doi](https://doi.org/10.3390/s19224934) | [PDF](02_apnea_detection/2019_Mostafa_A_systematic_review_of_detecting_sleep.pdf) | مرور سیگنال‌ها (SpO2، ECG، جریان هوا) و معماری‌های یادگیری عمیق برای تشخیص آپنه. |
| 2019 | **Artificial neural network analysis of the oxygen saturation signal enables accurate diagnostics of sleep apnea** - Nikkonen S et al., *Sci Rep* [doi](https://doi.org/10.1038/s41598-019-49330-7) | [PDF](02_apnea_detection/2019_Nikkonen_Artificial_neural_network_analysis_of_the.pdf) | تخمین AHI فقط با SpO2 - یک پایه‌ی ساده و قوی برای مدل‌های AHI ما. |
| 2019 | **Automated sleep apnea detection in raw respiratory signals using long short-term memory neural networks** - Van Steenkiste T et al., *IEEE J Biomed Health Inform* [doi](https://doi.org/10.1109/JBHI.2018.2886064) | پولی | LSTM روی سیگنال‌های تنفسی خام (پولی - فقط لینک). |
| 2018 | **Expert-level sleep scoring with deep neural networks** - Biswal S et al., *J Am Med Inform Assoc* [doi](https://doi.org/10.1093/jamia/ocy131) | [PDF](02_apnea_detection/2018_Biswal_Expertlevel_sleep_scoring_with_deep_neural.pdf) | یک سیستم برای مرحله‌بندی، آپنه، arousal و حرکات پا روی حدود ۱۰ هزار PSG. |
| 2000 | **The apnea-ECG database** - Penzel T et al., *Computers in Cardiology* [doi](https://doi.org/10.1109/CIC.2000.898505) | [لینک](https://physionet.org/content/apnea-ecg/1.0.0/) | معیار عمومی کلاسیک برای تشخیص دقیقه‌به‌دقیقه‌ی آپنه از ECG (صفحه‌ی داده در PhysioNet). |

## ۳. مرحله‌بندی خواب از EEG (سیگنال‌های مغزی)

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2022 | **Automatic sleep staging of EEG signals: recent development, challenges, and future directions** - Phan H et al., *Physiol Meas* [doi](https://doi.org/10.1088/1361-6579/ac6049) [arXiv](https://arxiv.org/abs/2111.08446) | [PDF](03_sleep_staging_eeg/2022_Phan_Automatic_sleep_staging_of_EEG_signals.pdf) | مرور به‌روز مرحله‌بندی EEG و مسائل باز. |
| 2021 | **Interrater sleep stage scoring reliability between manual scoring from two European sleep centers and automatic scoring performed by the artificial intelligence-based Stanford-STAGES algorithm** - Cesari M et al., *J Clin Sleep Med* [doi](https://doi.org/10.5664/jcsm.9174) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC8314654/) | مرحله‌بندی خودکار در برابر دو مرکز انسانی - اینکه «به‌قدر کافی خوب» را چطور قضاوت کنیم. |
| 2021 | **RobustSleepNet: transfer learning for automated sleep staging at scale** - Guillot A et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2021.3098968) [arXiv](https://arxiv.org/abs/2101.02452) | [PDF](03_sleep_staging_eeg/2021_Guillot_RobustSleepNet_transfer_learning_for_automated_sleep.pdf) | مرحله‌بندی مستقل از مونتاژ و یادگیری انتقالی به یک آزمایشگاه جدید. |
| 2021 | **Automatic sleep stage classification with deep residual networks in a mixed-cohort setting** - Olesen AN et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsaa161) [arXiv](https://arxiv.org/abs/2008.09416) | [PDF](03_sleep_staging_eeg/2021_Olesen_Automatic_sleep_stage_classification_with_deep.pdf) | افت عملکرد بین گروه‌ها - دلیلِ اینکه بین دو منبع داده‌ی خودمان اعتبارسنجی می‌کنیم. |
| 2021 | **U-Sleep: resilient high-frequency sleep staging** - Perslev M et al., *npj Digit Med* [doi](https://doi.org/10.1038/s41746-021-00440-5) | [PDF](03_sleep_staging_eeg/2021_Perslev_USleep_resilient_highfrequency_sleep_staging.pdf) | آموزش روی بیش از ۱۵ هزار PSG از گروه‌های مختلف؛ تعمیم بین آزمایشگاه‌ها و مونتاژها. |
| 2021 | **An open-source, high-performance tool for automated sleep staging** - Vallat R et al., *eLife* [doi](https://doi.org/10.7554/eLife.70092) | [PDF](03_sleep_staging_eeg/2021_Vallat_An_opensource_highperformance_tool_for_automated.pdf) | YASA: مرحله‌بند LightGBM پیش‌آموزش‌دیده که به‌عنوان پایه‌ی EEG استفاده کردیم (بدون نیاز به آموزش). |
| 2020 | **Deep learning enables sleep staging from photoplethysmogram for patients with suspected sleep apnea** - Korkalainen H et al., *Sleep* [doi](https://doi.org/10.1093/sleep/zsaa098) | [PDF](03_sleep_staging_eeg/2020_Korkalainen_Deep_learning_enables_sleep_staging_from.pdf) | مرحله‌بندی بدون EEG در جمعیت مشکوک به آپنه (شبیه بیماران ما). |
| 2019 | **U-Time: a fully convolutional network for time series segmentation applied to sleep staging** - Perslev M et al., *NeurIPS* [arXiv](https://arxiv.org/abs/1910.11162) | [PDF](03_sleep_staging_eeg/2019_Perslev_UTime_a_fully_convolutional_network_for.pdf) | شبکه‌ی کاملاً کانولوشنی برای قطعه‌بندی - برای قطعه‌بندی رویداد آپنه هم قابل استفاده است. |
| 2019 | **SeqSleepNet: end-to-end hierarchical recurrent neural network for sequence-to-sequence automatic sleep staging** - Phan H et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2019.2896659) [arXiv](https://arxiv.org/abs/1809.10932) | [PDF](03_sleep_staging_eeg/2019_Phan_SeqSleepNet_endtoend_hierarchical_recurrent_neural_network.pdf) | مرحله‌بندی دنباله‌به‌دنباله با استفاده از اپک‌های همسایه. |
| 2017 | **DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG** - Supratak A et al., *IEEE Trans Neural Syst Rehabil Eng* [doi](https://doi.org/10.1109/TNSRE.2017.2721116) [arXiv](https://arxiv.org/abs/1703.04046) | [PDF](03_sleep_staging_eeg/2017_Supratak_DeepSleepNet_a_model_for_automatic_sleep.pdf) | CNN + BiLSTM روی EEG خام تک‌کاناله؛ معماری مرجع. |

## ۴. arousal و دیگر اختلالات خواب

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2020 | **Automatic detection of cortical arousals in sleep and their contribution to daytime sleepiness** - Brink-Kjaer A et al., *Clin Neurophysiol* [doi](https://doi.org/10.1016/j.clinph.2020.02.027) [arXiv](https://arxiv.org/abs/1906.01700) | [PDF](04_arousal_and_other_disorders/2020_BrinkKjaer_Automatic_detection_of_cortical_arousals_in.pdf) | آشکارساز عمیق arousal از EEG؛ arousal بخشی از تعریف هیپوپنه است. |
| 2018 | **You snooze, you win: the PhysioNet/Computing in Cardiology Challenge 2018** - Ghassemi MM et al., *Comput Cardiol* [doi](https://doi.org/10.22489/CinC.2018.049) | [PDF](04_arousal_and_other_disorders/2018_Ghassemi_You_snooze_you_win_the_PhysioNetComputing.pdf) | چالش تشخیص arousal روی حدود ۲۰۰۰ PSG (arousalهای EEG/EMG/تنفسی). |
| 2018 | **Neural network analysis of sleep stages enables efficient diagnosis of narcolepsy** - Stephansen JB et al., *Nat Commun* [doi](https://doi.org/10.1038/s41467-018-07229-3) | [PDF](04_arousal_and_other_disorders/2018_Stephansen_Neural_network_analysis_of_sleep_stages.pdf) | hypnodensity حاصل از EEG نارکولپسی را تشخیص می‌دهد - تشخیصی فراتر از آپنه (در گروه ما هم هست). |
| 2016 | **World Association of Sleep Medicine (WASM) 2016 standards for recording and scoring leg movements in polysomnograms** - Ferri R et al., *Sleep Med* [doi](https://doi.org/10.1016/j.sleep.2016.10.010) | پولی | قواعد امتیازدهی PLM (PLMD در گروه ما وجود دارد) - فقط لینک. |

## ۵. روش‌شناسی یادگیری ماشین و آمار

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2024 | **TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods** - Collins GS et al., *BMJ* [doi](https://doi.org/10.1136/bmj-2023-078378) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/) | چک‌لیست گزارش‌دهی برای نوشتن نتایج مدل ما. |
| 2023 | **Leakage and the reproducibility crisis in machine-learning-based science** - Kapoor S et al., *Patterns* [doi](https://doi.org/10.1016/j.patter.2023.100804) [arXiv](https://arxiv.org/abs/2207.07048) | [PDF](05_ml_methods_statistics/2023_Kapoor_Leakage_and_the_reproducibility_crisis_in.pdf) | طبقه‌بندی انواع نشت داده (مثلاً ویژگی‌های مشتق از امتیازدهی) که از آن پرهیز کردیم. |
| 2022 | **Why do tree-based models still outperform deep learning on typical tabular data?** - Grinsztajn L et al., *NeurIPS Datasets and Benchmarks* [arXiv](https://arxiv.org/abs/2207.08815) | [PDF](05_ml_methods_statistics/2022_Grinsztajn_Why_do_treebased_models_still_outperform.pdf) | توضیح می‌دهد چرا gradient boosting روی ویژگی‌های مهندسی‌شده‌ی اپک برنده است. |
| 2020 | **The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation** - Chicco D et al., *BMC Genomics* [doi](https://doi.org/10.1186/s12864-019-6413-7) | [PDF](05_ml_methods_statistics/2020_Chicco_The_advantages_of_the_Matthews_correlation.pdf) | MCC به‌عنوان یک معیار مقاوم به نامتوازنی. |
| 2020 | **Calculating the sample size required for developing a clinical prediction model** - Riley RD et al., *BMJ* [doi](https://doi.org/10.1136/bmj.m441) | پولی | یک مدل سطح بیمار به چند بیمار نیاز دارد (فقط لینک). |
| 2019 | **Optuna: a next-generation hyperparameter optimization framework** - Akiba T et al., *KDD* [doi](https://doi.org/10.1145/3292500.3330701) [arXiv](https://arxiv.org/abs/1907.10902) | [PDF](05_ml_methods_statistics/2019_Akiba_Optuna_a_nextgeneration_hyperparameter_optimization_framework.pdf) | جست‌وجوی ابرپارامتر (تودرتو داخل CV بر اساس فرد). |
| 2019 | **Calibration: the Achilles heel of predictive analytics** - Van Calster B et al., *BMC Med* [doi](https://doi.org/10.1186/s12916-019-1466-7) | [PDF](05_ml_methods_statistics/2019_Van_Calibration_the_Achilles_heel_of_predictive.pdf) | چرا احتمال‌ها را کالیبره می‌کنیم و منحنی کالیبراسیون گزارش می‌دهیم. |
| 2018 | **Cross-validation failure: small sample sizes lead to large error bars** - Varoquaux G, *NeuroImage* [doi](https://doi.org/10.1016/j.neuroimage.2017.06.061) [arXiv](https://arxiv.org/abs/1706.07581) | [PDF](05_ml_methods_statistics/2018_Varoquaux_Crossvalidation_failure_small_sample_sizes_lead.pdf) | با چند ده نفر بازه‌ی خطای CV پهن است → بازه‌ی اطمینان bootstrap روی افراد گزارش می‌کنیم. |
| 2017 | **LightGBM: a highly efficient gradient boosting decision tree** - Ke G et al., *NeurIPS* | [PDF](05_ml_methods_statistics/2017_Ke_LightGBM_a_highly_efficient_gradient_boosting.pdf) | مدل جدولی اصلی این پروژه. |
| 2017 | **A unified approach to interpreting model predictions** - Lundberg SM et al., *NeurIPS* [arXiv](https://arxiv.org/abs/1705.07874) | [PDF](05_ml_methods_statistics/2017_Lundberg_A_unified_approach_to_interpreting_model.pdf) | توضیح اهمیت ویژگی‌ها با SHAP. |
| 2017 | **The need to approximate the use-case in clinical machine learning** - Saeb S et al., *GigaScience* [doi](https://doi.org/10.1093/gigascience/gix019) | [PDF](05_ml_methods_statistics/2017_Saeb_The_need_to_approximate_the_usecase.pdf) | CV بر اساس رکورد دقت را خیلی بیشتر نشان می‌دهد → ما همیشه بر اساس فرد تقسیم می‌کنیم. |
| 2016 | **XGBoost: a scalable tree boosting system** - Chen T et al., *KDD* [doi](https://doi.org/10.1145/2939672.2939785) [arXiv](https://arxiv.org/abs/1603.02754) | [PDF](05_ml_methods_statistics/2016_Chen_XGBoost_a_scalable_tree_boosting_system.pdf) | پیاده‌سازی جایگزین gradient boosting. |
| 2016 | **Deep residual learning for image recognition** - He K et al., *CVPR* [doi](https://doi.org/10.1109/CVPR.2016.90) [arXiv](https://arxiv.org/abs/1512.03385) | [PDF](05_ml_methods_statistics/2016_He_Deep_residual_learning_for_image_recognition.pdf) | بلوک‌های residual که در 1D-CNN ما استفاده شده. |
| 2016 | **A guideline of selecting and reporting intraclass correlation coefficients for reliability research** - Koo TK et al., *J Chiropr Med* [doi](https://doi.org/10.1016/j.jcm.2016.02.012) | [رایگان آنلاین](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/) | انتخاب نوع ICC برای توافق AHI بین مدل و امتیازدهنده. |
| 2015 | **U-Net: convolutional networks for biomedical image segmentation** - Ronneberger O et al., *MICCAI* [doi](https://doi.org/10.1007/978-3-319-24574-4_28) [arXiv](https://arxiv.org/abs/1505.04597) | [PDF](05_ml_methods_statistics/2015_Ronneberger_UNet_convolutional_networks_for_biomedical_image.pdf) | طراحی encoder-decoder پشت U-Time/U-Sleep و قطعه‌بندی رویداد. |
| 2015 | **The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets** - Saito T et al., *PLoS One* [doi](https://doi.org/10.1371/journal.pone.0118432) | [PDF](05_ml_methods_statistics/2015_Saito_The_precisionrecall_plot_is_more_informative.pdf) | رویدادها کلاس اقلیت‌اند → PR-AUC را کنار ROC-AUC گزارش می‌کنیم. |
| 2002 | **SMOTE: synthetic minority over-sampling technique** - Chawla NV et al., *J Artif Intell Res* [doi](https://doi.org/10.1613/jair.953) [arXiv](https://arxiv.org/abs/1106.1813) | [PDF](05_ml_methods_statistics/2002_Chawla_SMOTE_synthetic_minority_oversampling_technique.pdf) | در پروپوزال تیم پیشنهاد شده؛ ما وزن‌دهی کلاس را ترجیح دادیم (SMOTE روی اپک‌های وابسته نشت ایجاد می‌کند). |
| 1986 | **Statistical methods for assessing agreement between two methods of clinical measurement** - Bland JM et al., *Lancet* [doi](https://doi.org/10.1016/S0140-6736(86)90837-8) | پولی | حدود توافق Bland-Altman برای AHI پیش‌بینی‌شده در برابر امتیازدهی‌شده (فقط لینک). |

## ۶. ابزارها و داده‌های عمومی

| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |
|---|---|---|---|
| 2018 | **The National Sleep Research Resource: towards a sleep data commons** - Zhang GQ et al., *J Am Med Inform Assoc* [doi](https://doi.org/10.1093/jamia/ocy064) | [PDF](06_tools_and_datasets/2018_Zhang_The_National_Sleep_Research_Resource_towards.pdf) | NSRR (SHHS، MESA، ...): ده‌ها هزار PSG امتیازدهی‌شده برای پیش‌آموزش و اعتبارسنجی. |
| 2013 | **MEG and EEG data analysis with MNE-Python** - Gramfort A et al., *Front Neurosci* [doi](https://doi.org/10.3389/fnins.2013.00267) | [PDF](06_tools_and_datasets/2013_Gramfort_MEG_and_EEG_data_analysis_with.pdf) | MNE-Python، برای خواندن و بررسی EDF استفاده شده. |
| 2003 | **European data format 'plus' (EDF+), an EDF alike standard format for the exchange of physiological data** - Kemp B et al., *Clin Neurophysiol* [doi](https://doi.org/10.1016/S1388-2457(03)00123-8) | [لینک](https://www.edfplus.info/) | مشخصات فرمت EDF/EDF+ فایل‌های خروجی (فقط لینک). |
| 2000 | **PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals** - Goldberger AL et al., *Circulation* [doi](https://doi.org/10.1161/01.CIR.101.23.e215) | پولی | PhysioNet: داده‌های عمومی PSG برای اعتبارسنجی خارجی. |

*62 مرجع، 37 فایل PDF در این پوشه. ساخته‌شده از `catalog.csv` با `scripts/fetch_papers.py`.*
