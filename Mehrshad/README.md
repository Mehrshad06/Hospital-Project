# 🫁 تشخیص آپنه‌ی خواب از سیگنال‌های پلی‌سومنوگرافی (PSG)
### Sleep-Apnea Detection from Polysomnography (EDF) — ML & Deep Learning

مدلی که با گرفتنِ داده‌ی خوابِ یک بیمار، **اپک‌به‌اپک** تشخیص می‌دهد آپنه/هیپوپنه رخ داده یا نه،
و شدتِ کلیِ شب را تخمین می‌زند. کلِ کار به‌صورت **نوت‌بوک‌های ژوپیترِ اجراشده (با خروجی و نمودار)**
است تا همه‌چیز شفاف و قابلِ بازتولید باشد.

> ⚕️ این یک ابزارِ کمکیِ **پژوهشی** است، نه جایگزینِ تشخیصِ پزشک.

---

## 🇬🇧 English summary
End-to-end pipeline to detect sleep apnea per 30-second epoch from raw PSG signals.
**EDF = model features** (airflow, respiratory effort, SpO₂, pulse, snore, body position);
**Excel = labels only** (physician-scored apnea/hypopnea events). All `Excel_*` analysis columns
are excluded as they leak the answer. Splits and cross-validation are **subject-wise** (by patient,
never by epoch) to prevent memorization. Models: Logistic Regression, Random Forest,
HistGradientBoosting, **LightGBM**, a shallow MLP, a **Conv1D sequence model** (Keras), and a
**raw-waveform 1D-CNN ResNet trained on GPU** (PyTorch), combined in an **ensemble**.
Best held-out result (5 unseen patients): **ROC-AUC ≈ 0.90**.

---

## 🎯 پرسشِ کلیدی: EDF یا Excel؟

| فایل | نقش | چرا |
|------|-----|-----|
| **EDF** (سیگنال خام) | **ورودیِ مدل (فیچر)** | جریان هوا، تلاشِ تنفسیِ سینه/شکم، SpO₂، نبض، خروپف، وضعیتِ بدن — آپنه فیزیکاً از این‌ها تعریف می‌شود |
| **Excel** (تحلیلِ پزشک) | **فقط لیبل (کلیدِ پاسخ)** | شیتِ `Flow Events` رویدادهای اسکور‌شده (Obstructive Apnea / Hypopnea) را دارد |

**⚠️ نکته‌ی ضدِ تقلب:** ستون‌های `Excel_*` مثل `Obstruction`, `SpO2_Events`, `Cheyne_Stokes`
خودشان خروجیِ همان اسکورینگ‌اند؛ اگر ورودی شوند مدل «جواب را حفظ می‌کند» نه اینکه تشخیص دهد.
پس **کاملاً حذف شده‌اند** و مدل فقط از سیگنالِ خامِ EDF یاد می‌گیرد.

---

## 🛡️ دو محافظ در برابرِ حفظ‌کردن (Overfitting)

1. **تقسیمِ بیمار-محورِ ۸۰/۲۰** — ۵ بیمار (۲۰٪) کاملاً کنار می‌روند؛ اپک‌های یک نفر هرگز هم‌زمان
   در ترین و تست نیستند.
2. **اعتبارسنجیِ متقاطعِ بیمار-محور (GroupKFold)** + regularization + وزن‌دهیِ کلاس + EarlyStopping
   (برای شبکه‌ی عصبی) + پایشِ فاصله‌ی train/test و منحنیِ یادگیری.

نتیجه: فاصله‌ی train/test کوچک ماند ⇒ مدل **حفظ نکرده**.

---

## 📁 ساختارِ پوشه

```
00/
├── 01_data_and_features.ipynb      بارگذاری ۲۵ بیمار، EDA، مهندسی فیچر، تقسیم
├── 02_classical_models.ipynb       ۵ مدل ML، CV بیمار-محور، مقایسه، اورفیت‌چک، اهمیت فیچر
├── 03_deep_learning.ipynb          شبکه‌ی Conv1D ترتیبی (روی فیچرها) + منحنی‌های آموزش
├── 04_final_comparison.ipynb       مقایسه‌ی مدل‌ها + انسمبل + تحلیل آستانه
├── 05_predict_new_patient.ipynb    پیش‌بینی برای بیمارِ جدید از روی EDF خام
├── 06_raw_waveform_extraction.ipynb  استخراجِ سیگنالِ خام ۹کاناله @32Hz (کش)
├── 07_raw_cnn_gpu.ipynb            🔥 شبکه‌ی 1D-CNN روی GPU (PyTorch) + انسمبلِ نهایی
├── 08_model_tuning.ipynb           🎯 تیونِ Optuna + استکینگ + کالیبراسیون + پلات‌های دقیق
├── README.md
├── requirements.txt
├── artifacts/   دیتاستِ پردازش‌شده، سیگنالِ خام (کش)، لیستِ فیچرها، تقسیم، احتمال‌ها، متریک‌ها
├── models/      مدل‌های ذخیره‌شده (کلاسیک، Keras-CNN، Raw-CNN، scaler، تصمیمِ نهایی)
└── figures/     تمام نمودارها (PNG)
```

> **محیط:** همه‌ی نوت‌بوک‌ها با پایتونِ `Python312` (که هم پکیج‌های ML و هم **PyTorch با CUDA**
> را دارد) و کرنلِ ژوپیترِ `py312gpu` اجرا شده‌اند. مدلِ عمیقِ خام (نوت‌بوک ۰۷) روی **GPU
> (RTX 4070 Laptop)** آموزش دیده است (TensorFlow روی ویندوز CPU-only است؛ برای GPU از PyTorch
> استفاده شد).

---

## ▶️ نحوه‌ی اجرا

نوت‌بوک‌ها را **به ترتیبِ ۰۱ → ۰۸** اجرا کن (هرکدام خروجیِ قبلی را می‌خواند):

```bash
pip install -r requirements.txt

jupyter notebook        # و اجرای دستیِ ۰۱ تا ۰۷ با کرنلِ py312gpu
# یا اجرای خودکار (کرنلِ GPU):
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=py312gpu 01_data_and_features.ipynb
# ... و همین‌طور بقیه تا 07
```

> نوت‌بوک ۰۶ سیگنالِ خام را یک‌بار استخراج و در `artifacts/raw_waveforms_32hz.npz` **کش** می‌کند
> (اجرای بعدی سریع است). نوت‌بوک ۰۷ برای سرعت روی **GPU** اجرا می‌شود ولی روی CPU هم کار می‌کند.

**پیش‌بینی برای بیمارِ جدید** (فقط با یک EDF): در نوت‌بوکِ ۰۵:
```python
res = predict_edf(r"C:/path/to/new_patient.edf")
res[["Epoch_ID","Start_Time_sec","apnea_proba","apnea_pred"]].to_csv("my_prediction.csv", index=False)
```

---

## 📊 داده و فیچرها

- **۲۵ بیمار** · **۱۸٬۱۷۸ اپکِ ۳۰ثانیه‌ای** · ۳۲.۸٪ آپنه‌دار.
- **۹۷ فیچر** = **۴۰ پایه** (Mean/Std/Min/Max هر کانالِ کلیدی) + **۱۲ مهندسیِ تنفسی**
  (افتِ اکسیژن، دامنه‌ی جریان، نسبتِ تنفسِ متناقض، انرژیِ خروپف، ...) + **۴۵ زمانی**
  (لگ/لید، میانگین و انحرافِ غلتان، اختلاف از خط‌پایه‌ی محلی — درونِ هر بیمار).

![label distribution](figures/01_label_distribution.png)

---

## 🏆 نتایج (روی بیمارانِ کاملاً دیده‌نشده)

| مدل | ROC-AUC | PR-AUC | Accuracy | F1 |
|-----|:------:|:-----:|:------:|:--:|
| **Ensemble: GBMs + Keras-CNN + Raw-CNN** ⭐ | **0.898** | **0.891** | 0.810 | 0.800 |
| Ensemble: GBMs + Keras-CNN | 0.896 | 0.887 | 0.814 | 0.810 |
| GBMs (LightGBM+HistGB+RandomForest) | 0.892 | 0.877 | 0.813 | 0.812 |
| Ensemble: GBMs + Raw-CNN | 0.883 | 0.870 | 0.794 | 0.785 |
| Keras Conv1D (روی فیچرها) | 0.821 | 0.808 | 0.758 | 0.744 |
| Raw 1D-CNN (روی سیگنالِ خام، GPU) | 0.781 | 0.760 | 0.700 | 0.665 |

**مدلِ نهایی: انسمبلِ سه‌گانه** (سه مدلِ boosting + شبکه‌ی Conv1D + شبکه‌ی خامِ روی GPU)،
آستانه‌ی بهینه‌ی F1 ≈ ۰.۴۳ → **ROC-AUC = ۰.۸۹۸، F1 = ۰.۸۰**.

### 🔬 یافته‌ی صادقانه درباره‌ی مدلِ عمیقِ خام
شبکه‌ی 1D-CNN که مستقیماً روی **شکلِ موجِ خام** آموزش دید، به‌تنهایی ROC-AUC ≈ ۰.۷۸ داد —
**ضعیف‌تر** از gradient boosting روی فیچرهای مهندسی‌شده. علتش کم‌بودنِ تعدادِ بیمار (۲۰ بیمارِ
ترین) است؛ مدل‌های عمیقِ خام به داده‌ی بسیار بیشتری نیاز دارند. با این حال، در **انسمبل** تنوعِ
مفیدی اضافه کرد و بهترین نتیجه (۰.۸۹۸) را ساخت. این نشان می‌دهد روی این حجمِ داده، **مهندسیِ
فیچر + boosting** انتخابِ درست است.

مهم‌ترین فیچرها (خروجیِ مدل): نوسانِ جریانِ هوا، خروپف، نوسانِ SpO₂، وضعیتِ بدن، نبض —
یعنی مدل **فیزیولوژیِ واقعیِ آپنه** را یاد گرفته است.

<p align="center">
<img src="figures/07_final_ensemble_comparison.png" width="70%"><br>
<img src="figures/07_raw_cnn_training.png" width="49%">
<img src="figures/02_overfit_check.png" width="49%">
</p>

### 🎯 بهبودِ دقیق و تفسیرپذیری (نوت‌بوک ۰۸)
برای دقیق‌تر و قابل‌اعتمادترکردنِ مدل، در نوت‌بوک ۰۸ این کارها انجام شد — همه فقط با دادهٔ
**ترین/CV** و بدونِ دیدنِ تست:
- **تیونِ هایپرپارامترِ LightGBM با Optuna** (۵۰ trial، CV بیمار-محور) → CV ROC-AUC ۰.۸۶.
- **استکینگ** سه مدل (LightGBM+HistGB+RandomForest) با یک متا-مدل.
- **کالیبراسیونِ احتمال (Isotonic)** → احتمال‌ها واقعی‌تر (نمودارِ reliability).
- انتخابِ **آستانه از روی OOF** (نه تست).
- **تفسیرِ مدل با SHAP** و **permutation importance**.

نتیجه: مدلِ کلاسیکِ تیون‌شده روی تست ROC-AUC ≈ **۰.۸۸۷** می‌دهد (نزدیک به انسمبلِ شاملِ CNN).
ارزشِ اصلیِ این مرحله **احتمال‌های کالیبره، آستانه‌ی اصولی و تفسیرپذیری** است. مدلِ آماده در
`models/tuned_final.joblib` ذخیره شده است.

<p align="center">
<img src="figures/08_shap_summary.png" width="49%">
<img src="figures/08_calibration.png" width="49%"><br>
<img src="figures/08_threshold_sweep.png" width="49%">
<img src="figures/08_per_patient_detailed.png" width="49%">
</p>

---

## 🔬 پیش‌بینیِ یک شبِ کامل (نمونه روی بیمارِ تست)

![night prediction](figures/05_night_prediction.png)

خروجیِ خلاصه: تعداد و نسبتِ اپک‌های آپنه‌دار، ساعتِ ضبط، تخمینِ **رخداد در ساعت** و برچسبِ
شدت (کم/خفیف/متوسط/شدید).

---

## ⚠️ محدودیت‌ها
- تعدادِ بیماران کم است (۲۵)؛ همین باعث شد مدلِ عمیقِ خام نتواند از boosting جلو بزند. برای
  تعمیمِ بالینی و شکوفاییِ مدل‌های عمیق به داده‌ی بسیار بیشتری نیاز است.
- لیبل در سطحِ اپکِ ۳۰ثانیه است (نه رویدادِ دقیق)؛ تخمینِ «رخداد در ساعت» تقریبی است و
  معادلِ AHIِ بالینیِ استاندارد نیست.

## 🚀 گام‌های بعدی
- افزودنِ بیمارانِ بیشتر و اعتبارسنجیِ خارجی (بزرگ‌ترین اهرمِ بهبود).
- مدلِ خامِ چنداپکی/Transformer با پنجره‌ی زمانیِ بلندتر (وقتی داده بیشتر شد).
- کالیبراسیونِ احتمال‌ها و آستانه‌ی مخصوصِ هر آزمایشگاه.

---

## 🧰 محیط
پایتون ۳.۱۲ · numpy · pandas · scikit-learn · **lightgbm** · **tensorflow/keras** · mne · matplotlib · seaborn.
جزئیات در `requirements.txt`.
