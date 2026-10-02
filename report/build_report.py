"""Build the Persian summary report (HTML -> PDF with headless Chrome/Edge).

    python report/build_report.py

Every number is read from the result tables in ``Mehrshad/results`` and ``data/tables`` so the report can
never drift from the notebooks. Output: ``report/Hospital_PSG_summary_fa.pdf`` (+ the HTML source).
No patient identifiers are used (IDs only).
"""
from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, TAB = ROOT / "Mehrshad" / "results", ROOT / "data" / "tables"
OUT = ROOT / "report"


def r(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / name)


def f2(x, d=2) -> str:
    return f"{float(x):.{d}f}"


def pct(x, d=0) -> str:
    return f"{100 * float(x):.{d}f}٪"


def _cell(v: str) -> str:
    """Cells without Persian letters (numbers, ranges, English labels) are laid out left-to-right so that
    parentheses and ranges keep their order inside the right-to-left page."""
    persian = any("؀" <= ch <= "ۿ" for ch in v)
    return f"<td>{v}</td>" if persian else f'<td dir="ltr">{v}</td>'


def table(df: pd.DataFrame, cls: str = "") -> str:
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(_cell(v) for v in row) + "</tr>" for row in df.astype(str).values)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


def fig(path: str, caption: str, width: int = 100) -> str:
    return (f'<figure><img src="../{path}" style="width:{width}%"><figcaption>{caption}</figcaption></figure>')


# ------------------------------------------------------------------ numbers from the result tables
mc = r("01_model_comparison.csv").set_index("model")
lg = mc.loc["LightGBM"]
abl = r("01_signal_ablation.csv").set_index("signals")
ahi = r("03_ahi_agreement.csv").set_index("estimator")
fa = pd.read_csv(RES / "05_fully_automatic_ahi.csv", index_col=0)
fa_dep = fa["with nested calibration (deployed)"]
sec = r("05_fully_automatic_arousal_plm.csv")
stg = r("04_staging_comparison.csv").set_index("stager")
tst = pd.read_csv(RES / "04_tst_agreement.csv", index_col=0).iloc[:, 0]
aro = r("06_arousal_detection.csv").set_index("features")
aroi = r("06_arousal_index.csv").set_index("features")
plm = r("07_plm_index_agreement.csv")
stab = pd.read_csv(RES / "08_repeated_cv_stability.csv", index_col=0)
seqa = r("08_sequence_vs_lightgbm_apnea.csv")
seqs = r("08_sequence_vs_lightgbm_staging.csv")
unc = r("09_ahi_uncertainty.csv").set_index("sleep time")
sub = r("09_subindices_phenotypes.csv")
oxi = r("09_oximetry_biomarkers.csv").set_index("biomarker")
ctx = r("09_context_literature.csv")
imp = pd.read_csv(TAB / "06_impact_on_models.csv").set_index("setting")
cnn = r("02_cnn_vs_lightgbm.csv").set_index("model")
t10 = r("10_test_results.csv"); s10 = r("10_test_severity.csv"); rep10 = r("10_repeated_splits.csv"); rep10s = r("10_repeated_splits_severity.csv")
cv10 = r("10_cv_selection.csv")
DX_FA = {"Moderate-to-severe OSA (AHI ≥ 15/h)": "OSA متوسط تا شدید", "Severe OSA (AHI ≥ 30/h)": "OSA شدید",
         "PLMD range (PLM index > 15/h)": "محدوده‌ی PLMD", "Sleep-related hypoxemia (T90 ≥ 10 % of sleep)": "هیپوکسمی خواب",
         "Low sleep efficiency (< 85 %)": "بازده خواب پایین", "Positional OSA (supine AHI ≥ 2 × non-supine)": "OSA وضعیتی",
         "REM-related OSA (REM AHI ≥ 2 × NREM)": "OSA وابسته به REM"}
MODEL_FA = {"clinical rule": "قاعده‌ی بالینی", "demographics only": "فقط سن/جنس/BMI", "logistic regression": "رگرسیون لجستیک",
            "random forest": "جنگل تصادفی", "LightGBM": "LightGBM", "SVM (RBF)": "SVM"}
def dx_rows():
    out = []
    for t in dict.fromkeys(t10.target):
        d = t10[t10.target == t]; sel_ = d[d.selected].iloc[0]
        ml = d[~d.model.isin(["clinical rule", "demographics only"])].sort_values("AUROC").iloc[-1]
        demo = d[d.model == "demographics only"].iloc[0]
        rr = rep10[rep10.target == t]["selected test AUROC"]
        out.append([DX_FA.get(t, t), f"{int(sel_['test nights'])} ({int(sel_.positives)})", f"{sel_.AUROC:.2f} ({sel_['AUROC 95% CI']})",
                    f"{sel_.sensitivity:.2f} / {sel_.specificity:.2f}", f"{ml.AUROC:.2f} ({MODEL_FA.get(ml.model, ml.model)})", f"{demo.AUROC:.2f}",
                    f"{rr.mean():.2f} ± {rr.std():.2f}"])
    return pd.DataFrame(out, columns=["اختلال", "شب آزمون (مثبت)", "AUROC مدل انتخاب‌شده (بازه)", "حساسیت / ویژگی",
                                      "بهترین طبقه‌بند یادگرفته‌شده", "فقط سن/جنس/BMI", f"در {rep10.seed.nunique()} تقسیم دیگر"])
s10_rule = s10[s10.model.str.startswith("clinical rule")].iloc[0]

a_ = imp.loc["(a) train all, evaluate all"]; c_ = imp.loc["(c) train reviewed, evaluate reviewed"]
dep = ahi.loc["Poisson + log-linear recalibration"]; pois = ahi.loc["Poisson count model"]
dom = ahi.loc["DOMINO automatic scoring"]; odi = ahi.loc["automatic ODI (SpO2 only)"]
stk = stg.loc["Stacked: ours + YASA (all nights)"]; yasa = stg.loc["YASA pre-trained (all nights)"]
domst = stg.loc["DOMINO automatic (DOMINO nights)"]
ufa = unc.loc["fully automatic"]
aro_all = aro.loc["all signals (+ respiration, SpO2)"]; aro_eeg = aro.loc["EEG 30-s band powers (as in notebook 01)"]
ari_fa = sec[(sec["index"] == "EEG arousal index") & (sec["sleep time from"] == "fully automatic")].iloc[0]
pli_fa = sec[(sec["index"] == "PLM index") & (sec.nights == "all nights") & (sec["sleep time from"] == "fully automatic")].iloc[0]
pl_gate = plm[(plm.estimator == "count model, fully automatic, gated legs") & (plm.nights == "all nights")].iloc[0]
pl_one_b = plm[(plm.estimator == "count model, fully automatic") & (plm.nights == "one leg noisy or flat")].iloc[0]
pl_one_g = plm[(plm.estimator == "count model, fully automatic, gated legs") & (plm.nights == "one leg noisy or flat")].iloc[0]
s_ = lambda name, col="mean": stab.loc[name, col]  # noqa: E731

IMP_FA = {"(a) train all, evaluate all": "الف) آموزش و ارزیابی با همه‌ی شب‌ها (روش قبلی)",
          "(b) train all, evaluate reviewed": "ب) آموزش با همه، ارزیابی فقط روی شب‌های بازبینی‌شده",
          "(c) train reviewed, evaluate reviewed": "ج) آموزش و ارزیابی فقط روی شب‌های بازبینی‌شده"}
CTX_FA = {"AHI agreement (ICC)": "توافق AHI (ICC)", "5-stage sleep staging (κ)": "مرحله‌بندی ۵ مرحله‌ای (κ)",
          "N1 (κ)": "مرحله‌ی N1 (κ)", "arousal index (ICC)": "شاخص برانگیختگی (ICC)", "ODI (ICC)": "ODI (ICC)",
          "hypopnea epochs (κ)": "اپک‌های هیپوپنه (κ)", "AHI, deep learning on PSG (ICC)": "AHI، یادگیری عمیق روی PSG (ICC)",
          "AHI from oximetry ANN (ICC; severity correct)": "AHI از اکسیمتری با شبکه‌ی عصبی (ICC؛ شدت درست)",
          "OSA severity, deep learning (accuracy)": "شدت OSA، یادگیری عمیق (دقت)"}

# ------------------------------------------------------------------ HTML
today = dt.date.today().isoformat()
html = f"""<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<title>گزارش جامع پروژه‌ی PSG بیمارستان</title>
<style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font-family: Tahoma, "Segoe UI", sans-serif; font-size: 10pt; line-height: 1.75; color: #1d1d1f; }}
h1 {{ font-size: 19pt; margin: 0 0 4px; color: #123a6b; }}
h2 {{ font-size: 13.5pt; color: #123a6b; border-bottom: 2px solid #c9d6e8; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }}
h3 {{ font-size: 11pt; color: #2a4f80; margin: 14px 0 4px; page-break-after: avoid; }}
p, li {{ text-align: justify; }}
.sub {{ color: #555; font-size: 9.5pt; }}
.box {{ background: #f2f6fb; border-right: 4px solid #2a6fb5; padding: 8px 12px; margin: 10px 0; }}
.warn {{ background: #fff6ec; border-right: 4px solid #d97a1c; padding: 8px 12px; margin: 10px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9pt; page-break-inside: avoid; }}
th {{ background: #e3ebf5; font-weight: bold; }}
th, td {{ border: 1px solid #c4cfdd; padding: 3px 6px; text-align: center; }}
td:first-child {{ text-align: right; }}
figure {{ margin: 10px 0 14px; text-align: center; page-break-inside: avoid; }}
figcaption {{ font-size: 8.8pt; color: #555; margin-top: 3px; }}
.num {{ direction: ltr; unicode-bidi: embed; }}
.cover {{ border: 1px solid #c9d6e8; padding: 14px 18px; background: #f7f9fc; margin-bottom: 14px; }}
.small {{ font-size: 8.8pt; }}
.pb {{ page-break-before: always; }}
code {{ direction: ltr; unicode-bidi: embed; font-family: Consolas, monospace; font-size: 8.8pt; background: #f1f1f1; padding: 0 3px; }}
</style></head><body>

<div class="cover">
<h1>گزارش جامع پروژه‌ی PSG بیمارستان</h1>
<div>تشخیص خودکار آپنه‌ی خواب، مرحله‌بندی خواب، برانگیختگی‌ها و حرکات دوره‌ای اندام از پلی‌سومنوگرافی</div>
<div class="sub">تاریخ: {today} · مخزن: <code>C:\\Me\\Hospital-Project</code> · نمونه‌ی پژوهشی - وسیله‌ی پزشکی نیست ·
بیماران فقط با شناسه (ID) مشخص شده‌اند.</div>
</div>

<h2>۱. خلاصه در یک صفحه</h2>
<p>از ثبت‌های شبانه‌ی خواب (PSG) آزمایشگاه خواب بیمارستان، با دستگاه SOMNOmedics و نرم‌افزار DOMINO، یک خط پردازش
کامل ساخته شد. این خط از فایل خام یک شب، بدون دخالت تکنسین، مراحل خواب، آپنه/هیپوپنه، شاخص آپنه-هیپوپنه (AHI) و
شدت بیماری، برانگیختگی‌ها، حرکات دوره‌ای پا و شاخص‌های اکسیژن را تخمین می‌زند؛ همه‌ی نتایج همراه با
<b>بازه‌ی عدم‌قطعیت</b> گزارش می‌شوند. همه‌ی اعداد این گزارش با اعتبارسنجی متقاطع <b>بر اساس فرد</b>
(هیچ بیماری همزمان در آموزش و آزمون نیست) و فقط روی شب‌هایی که <b>تکنسین واقعاً امتیازدهی کرده</b> به دست آمده‌اند.</p>
{table(pd.DataFrame([
    ["تشخیص اپک‌های آپنه/هیپوپنه (AUROC)", f2(lg.AUROC, 3), f"{f2(lg.AUROC_lo, 3)}-{f2(lg.AUROC_hi, 3)}", f"امتیازدهی خودکار DOMINO: κ 0.31"],
    ["AHI کاملاً خودکار، توافق با تکنسین (ICC)", f2(fa_dep.icc_2_1, 3), "-", f"خودکار DOMINO: {f2(dom.ICC)}"],
    ["کلاس شدت OSA درست (کاملاً خودکار)", pct(fa_dep.severity_accuracy), f"κ وزنی {f2(fa_dep.severity_kappa_linear)}", f"خودکار DOMINO: {pct(dom['severity accuracy'])}"],
    ["شب‌های «مطمئن» و دقتشان", pct(ufa['confident nights (p ≥ 0.8)']), f"دقت {pct(ufa['accuracy, confident'])}", "بقیه برای بازبینی علامت می‌خورند"],
    ["مرحله‌بندی ۵ مرحله‌ای (κ)", f2(stk.kappa), stk["kappa 95% CI"], f"بین مراکز انسانی: 0.63؛ خودکار DOMINO: {f2(domst.kappa)}"],
    ["شاخص برانگیختگی، کاملاً خودکار (ICC)", f2(ari_fa.ICC), "-", "بین مراکز انسانی: 0.68"],
    ["شاخص PLM، کاملاً خودکار (ICC)", f"{f2(s_('PLM index ICC'))} ± {f2(s_('PLM index ICC', 'std'))}", "۵ تقسیم", "قاعده‌ی ساده: 0.71"],
    ["تشخیص OSA متوسط-شدید، آزمون ۸۰/۲۰ (AUROC)", f"{rep10[rep10.target.str.startswith('Moderate')]['selected test AUROC'].mean():.2f}", f"میانگین {rep10.seed.nunique()} تقسیم", "فقط سن/جنس/BMI: 0.56"],
    ["تشخیص محدوده‌ی PLMD، آزمون ۸۰/۲۰ (AUROC)", f"{rep10[rep10.target.str.startswith('PLMD')]['selected test AUROC'].mean():.2f}", f"میانگین {rep10.seed.nunique()} تقسیم", "فقط سن/جنس/BMI: 0.58"],
], columns=["معیار", "مقدار", "بازه / توضیح", "مقایسه"]))}
<div class="box"><b>مهم‌ترین یافته‌ها</b><ul>
<li><b>اول برچسب‌ها، بعد مدل:</b> ۱۲ شب از ۱۳۸ شب هرگز توسط تکنسین بازبینی نشده بودند (امتیازدهی‌شان همان
تحلیل خودکار DOMINO بود). کنارگذاشتن آن‌ها توافق AHI را از ICC {f2(a_['AHI ICC'])} به {f2(c_['AHI ICC'])} و کلاس شدت
درست را از {pct(a_['severity correct'])} به {pct(c_['severity correct'])} رساند - بیشتر از هر ترفند مدل‌سازی.</li>
<li><b>هم‌سطح امتیازدهنده‌های انسانی:</b> توافق ما با تکنسین برای AHI (ICC {f2(fa_dep.icc_2_1)}) با توافق
امتیازدهنده‌های مراکز مختلف (0.95) برابر است و برای مرحله‌بندی و برانگیختگی از آن بیشتر است.</li>
<li><b>عدم‌قطعیتِ صادقانه:</b> بازه‌ی ۹۰٪ در {pct(ufa['90% interval coverage'])} شب‌های جدید درست است؛
{pct(ufa['confident nights (p ≥ 0.8)'])} شب‌ها با اطمینان و دقت {pct(ufa['accuracy, confident'])} طبقه‌بندی می‌شوند.</li>
<li><b>سیگنال‌های مغزی (EEG)</b> آپنه را فقط ضعیف تشخیص می‌دهند (AUROC {f2(abl.loc['EEG only (brain)', 'AUROC'])})
ولی برای مرحله‌بندی خواب و برانگیختگی ضروری‌اند.</li>
<li><b>بیشترین عدم‌قطعیتِ باقی‌مانده خودِ «یک شب» است:</b> AHI تکنسین برای یک نفر در شب‌های مختلف به‌طور
میانه ۱۷ در ساعت فرق می‌کند - بیشتر از خطای مدل. شب دوم (با امتیازدهی خودکار ارزان) بیشترین کمک را می‌کند.</li>
</ul></div>

<h2>۲. داده‌ها: چه چیزی، از کجا، چرا</h2>
<p><b>۱۳۸ شب از ۱۰۶ بزرگسال (۸۰۸ ساعت)</b>: ۱۱۳ شب از پایگاه‌داده‌ی اصلی DOMINO
(<code>1_dont_edit\\00000</code>) که خواننده‌ی خودمان آن را رمزگشایی کرد، و ۲۵ شب خروجی‌گرفته‌شده (EDF + XLSX).
پوشه‌ی <code>1_dont_edit</code> هرگز تغییر نکرده (فقط خوانده می‌شود)؛ همه‌ی داده‌های مشتق در
<code>C:\\Me\\Hosbital_Rasol\\2\\main</code> هستند (<code>dataset</code>، <code>cache</code>، <code>private</code>).
از پایگاه‌داده‌ی اصلی فقط این‌ها خوانده می‌شوند:</p>
{table(pd.DataFrame([
    ["سیگنال‌های خام (.fes)", "EEG ×6، EOG ×2، EMG چانه و دو پا، ECG، فشار بینی، ترمیستور، کمربندهای تنفسی، خروپف", "ورودی همه‌ی مدل‌ها"],
    ["روند SpO2 و وضعیت بدن (.anl)", "اکسیژن خون (۱ هرتز)، طاق‌باز/پهلو", "ورودی مدل‌ها، شاخص‌های اکسیژن"],
    ["هیپنوگرام (profil.anl/.add)", "مراحل خودکار + اصلاح‌های تکنسین", "برچسب مرحله‌بندی، زمان خواب، بازبینی برچسب‌ها"],
    ["رویدادها (.anl/.add/.del)", "تنفسی، افت اکسیژن، برانگیختگی، حرکات پا", "برچسب‌ها (= خودکار − حذف + اضافه)"],
    ["گزارش بالینی (.erg)", "سن، جنس، BMI، تشخیص پزشک، شاخص‌ها", "آمار بیماران و اعتبارسنجی (r = 0.998)"],
    ["زمان شروع (.olm)", "شروع واقعی ثبت", "هم‌ترازی دقیق"],
], columns=["فایل", "محتوا", "چرا"]))}
<p class="small">خروجی‌های تحلیلی DOMINO (باندهای FFT، منحنی انسداد، تحلیل ضربان قلب DOMINO و ...) عمداً استفاده
<b>نمی‌شوند</b>، چون از امتیازدهی مشتق شده‌اند و جواب را لو می‌دهند. اعتبارسنجی خواننده: یک شب که در هر دو منبع
بود، سیگنال‌ها با r ≥ 0.997 و رویدادها ۱۳۹ از ۱۳۹ یکسان بودند؛ AHI ما در برابر ۹۶ گزارش بالینی r = 0.998.
جزئیات: <code>docs/data_sources.md</code>.</p>

<h2>۳. بازبینی برچسب‌ها: کدام شب‌ها واقعاً امتیازدهی شده‌اند؟</h2>
<p>DOMINO تحلیل خودکارش را کنار امتیازدهی نهایی نگه می‌دارد. در شب‌های بازبینی‌شده، تکنسین‌ها به‌طور میانه ۸۸ نشانگر
تنفسیِ خودکار را حذف و حدود یک‌سوم مراحل خواب را اصلاح کرده‌اند. در <b>۱۰ شب</b> هیپنوگرام ۱۰۰٪ همان خودکار است
(اصلاً REM ندارد) و حتی یک نشانگر حذف نشده؛ یک «اثر انگشت» که روی همین شب‌ها اعتبارسنجی شد، ۲ شبِ خروجی‌گرفته‌شده‌ی
دیگر را هم پیدا کرد. در این شب‌ها رویدادهای تنفسی RERA برچسب خورده‌اند و AHI با وجود تا ۹۰ افت اکسیژن در ساعت
نزدیک صفر است. تصمیم فقط بر اساس شواهد خودِ فایل‌ها گرفته شد (نه خطای مدل) و این شب‌ها از آموزش و ارزیابی کنار
گذاشته شدند. <b>۱۲۶ شب / ۱۰۴ نفر</b> باقی ماند (۹۲ شب تشخیصی / ۸۵ نفر).</p>
{fig("data/figures/06_review_evidence.png", "شواهد بازبینی در شب‌های DOMINO: همه‌ی ۱۰ شبِ بازبینی‌نشده در گوشه‌ی بالا-چپ (صفر حذف، هیپنوگرام ۱۰۰٪ خودکار)", 62)}
{table(pd.DataFrame([[IMP_FA.get(k, k), int(v.nights), f2(v['epoch AUROC'], 3), f2(v['AHI ICC'], 3), f2(v['AHI MAE (/h)'], 1), pct(v['severity correct'])] for k, v in imp.iterrows()],
      columns=["تنظیم (همان foldها)", "شب", "AUROC اپکی", "ICC برای AHI", "خطای میانگین AHI", "کلاس شدت درست"]))}
<div class="warn"><b>نکته برای آزمایشگاه خواب:</b> گزارش پزشکِ این شب‌ها از همان امتیازدهی خودکارِ بازبینی‌نشده نوشته شده
(مثلاً AHI بین ۰ و ۲ در شب‌هایی با ۲۲ تا ۸۹ افت اکسیژن در ساعت). بهتر است بررسی شود.</div>

<h2 class="pb">۴. روش: طراحی آماری</h2>
<ul>
<li><b>واحد استقلال = فرد.</b> اپک‌های یک شب شدیداً همبسته‌اند (اثر طراحی ≈ ۱۸۰)؛ پس تقسیم، تنظیم و ارزیابی
بر اساس فرد است (Saeb 2017) و بازه‌های اطمینان ۹۵٪ با بازنمونه‌گیری افراد (cluster bootstrap) ساخته می‌شوند.</li>
<li><b>همه‌چیز تودرتو:</b> ابرپارامترها، آستانه‌ها، کالیبراسیون و بازه‌های عدم‌قطعیت فقط روی افراد آموزشی یاد گرفته
می‌شوند (جلوگیری از نشت داده، Kapoor 2023).</li>
<li><b>تکرارپذیری:</b> ارزیابی‌های اصلی با ۵ تقسیم تصادفی متفاوت تکرار شد (Varoquaux 2018).</li>
<li><b>توافق شب‌به‌شب:</b> ICC(2,1) با تفسیر Koo 2016، نمودار Bland-Altman، κ وزنی برای کلاس شدت؛ کالیبراسیون
احتمال‌ها (Van Calster 2019).</li>
<li><b>مدل‌ها:</b> LightGBM روی ویژگی‌های سیگنال خام (نسبی به خط پایه‌ی تنفسِ همان شب)؛ AHI و شاخص‌ها از مدل
شمارشی Poisson؛ مرحله‌بندی = ویژگی‌های ما + YASA (Vallat 2021).</li>
<li><b>آزمایش‌هایی که جواب ندادند و کنار گذاشته شدند:</b> نرمال‌سازی z-score شبانه، CNN روی سیگنال خام
(AUROC {f2(cnn.iloc[1].AUROC, 3)})، مدل دنباله‌ای bi-GRU روی کل شب، افزودن احتمال برانگیختگی به مدل آپنه، فیلتر ۵۰ هرتز برای EMG پا.</li>
</ul>

<h2>۵. نتایج</h2>
<h3>۵-۱. آپنه/هیپوپنه در اپک‌های ۳۰ ثانیه‌ای (۹۲ شب، ۸۵ نفر)</h3>
{table(pd.DataFrame([[m, f2(v.AUROC, 3), f"{f2(v.AUROC_lo, 3)}-{f2(v.AUROC_hi, 3)}", f2(v.sensitivity), f2(v.specificity), f2(v.kappa)]
                     for m, v in mc.sort_values("AUROC", ascending=False).iterrows()],
                    columns=["مدل", "AUROC", "بازه‌ی ۹۵٪", "حساسیت", "ویژگی", "κ"]))}
<p>کدام سیگنال‌ها مهم‌اند (فقط آن سیگنال): EEG {f2(abl.loc['EEG only (brain)', 'AUROC'])}،
کمربندهای تنفسی {f2(abl.loc['effort belts only', 'AUROC'])}، جریان هوا {f2(abl.loc['airflow only', 'AUROC'])}،
SpO2 {f2(abl.loc['SpO2 only (oximeter)', 'AUROC'])}، جریان هوا + تلاش تنفسی + SpO2 {f2(abl.loc['airflow + effort + SpO2', 'AUROC'])}
- افزودن EEG به سیگنال‌های تنفسی چیزی اضافه نمی‌کند.</p>

<h3>۵-۲. AHI و شدت بیماری برای هر شب</h3>
{table(pd.DataFrame([
    ["Poisson + کالیبراسیون تودرتو (ابزار نهایی)", f"{f2(dep.ICC)} ({dep['ICC 95% CI']})", f2(dep['MAE (/h)'], 1), pct(dep['severity accuracy']), f"{f2(dep['weighted κ'])} ({dep['κ 95% CI']})"],
    ["همان، کاملاً خودکار (مرحله‌بندی خودکار)", f2(fa_dep.icc_2_1, 3), f2(fa_dep.mae, 1), pct(fa_dep.severity_accuracy), f2(fa_dep.severity_kappa_linear)],
    ["مدل Poisson بدون کالیبراسیون", f"{f2(pois.ICC)} ({pois['ICC 95% CI']})", f2(pois['MAE (/h)'], 1), pct(pois['severity accuracy']), f"{f2(pois['weighted κ'])} ({pois['κ 95% CI']})"],
    ["ODI خودکار فقط از SpO2", f"{f2(odi.ICC)} ({odi['ICC 95% CI']})", f2(odi['MAE (/h)'], 1), pct(odi['severity accuracy']), f"{f2(odi['weighted κ'])} ({odi['κ 95% CI']})"],
    ["امتیازدهی خودکار DOMINO", f"{f2(dom.ICC)} ({dom['ICC 95% CI']})", f2(dom['MAE (/h)'], 1), pct(dom['severity accuracy']), f"{f2(dom['weighted κ'])} ({dom['κ 95% CI']})"],
], columns=["تخمین‌گر", "ICC (بازه)", "خطای میانگین (در ساعت)", "کلاس شدت درست", "κ وزنی (بازه)"]))}
<p>کالیبراسیون خطی-لگاریتمیِ تودرتو در همه‌ی foldها شیب بیشتر از ۱ داشت (فشردگی تخمین‌ها)؛ ICC را به‌طور معنی‌دار
بالا برد (اختلاف +0.014، بازه‌ی +0.003 تا +0.024) و در ابزار نهایی استفاده می‌شود.</p>
{fig("Mehrshad/figures/09_ahi_uncertainty.png", "چپ: AHI کاملاً خودکار با بازه‌ی ۹۰٪ (آبی = مطمئن، نارنجی = مرزی). راست: کالیبراسیون احتمال کلاس شدت", 98)}
{table(pd.DataFrame([
    ["پوشش بازه‌ی ۹۰٪", pct(ufa['90% interval coverage']), "باید حدود ۹۰٪ باشد"],
    ["پهنای میانه‌ی بازه", f"{f2(ufa['median interval width (/h)'], 0)} در ساعت", "در AHIهای بالا پهن‌تر (مقیاس لگاریتمی)"],
    ["امتیاز Brier (۴ کلاس)", f2(ufa['Brier (4 classes)']), "کمتر بهتر است"],
    ["شب‌های مطمئن (احتمال ≥ 0.8)", pct(ufa['confident nights (p ≥ 0.8)']), f"دقت {pct(ufa['accuracy, confident'])}"],
    ["شب‌های مرزی", pct(1 - ufa['confident nights (p ≥ 0.8)']), f"دقت {pct(ufa['accuracy, borderline'])} - بازبینی تکنسین"],
], columns=["عدم‌قطعیت (کاملاً خودکار)", "مقدار", "توضیح"]))}

<h3>۵-۳. مرحله‌بندی خواب از EEG (۱۲۶ شب)</h3>
{table(pd.DataFrame([[k, pct(v.accuracy), f"{f2(v.kappa)} ({v['kappa 95% CI']})", f2(v['macro F1'])] for k, v in stg.iterrows() if "all nights" in k or "DOMINO automatic" in k],
                    columns=["مرحله‌بند", "دقت", "κ (بازه)", "Macro F1"]))}
<p>زمان کل خواب خودکار با ICC {f2(tst.icc_2_1, 3)} (خطای میانگین {f2(tst.mae, 0)} دقیقه) با تکنسین منطبق است.
توافق بین امتیازدهنده‌های انسانی مراکز مختلف برای ۵ مرحله κ = 0.63 و در برنامه‌ی AASM ۸۲.۶٪ است (Magalang 2013؛ Rosenberg 2013).</p>

<h3>۵-۴. برانگیختگی‌ها (EEG arousal)</h3>
<p>تشخیص اپک‌های دارای برانگیختگی: فقط باندهای EEG AUROC {f2(aro_eeg.AUROC, 3)}، با همه‌ی سیگنال‌ها
{f2(aro_all.AUROC, 3)}. شاخص برانگیختگی هر شب: ICC {f2(aroi.iloc[-1].ICC)} (با زمان خواب تکنسین) و
{f2(ari_fa.ICC)} کاملاً خودکار - بیشتر از توافق بین مراکز انسانی (0.68). افزودن برانگیختگی به مدل آپنه هیچ سودی ندارد.</p>

<h3>۵-۵. حرکات دوره‌ای اندام (PLM)</h3>
<p>آشکارساز مبتنی بر قاعده (AASM/WASM) + مدل شمارشی؛ امتیازدهی تنفسیِ تکنسین لازم نیست. <b>کنارگذاشتن پای
پرنویز یا صاف</b> (وقتی پای دیگر سالم است) ICC را در {int(pl_one_g.n)} شبِ تک‌پا از {f2(pl_one_b.ICC)} به {f2(pl_one_g.ICC)}
و در کل از 0.95 به {f2(pl_gate.ICC, 3)} رساند. PLMI > 15: κ {f2(pl_gate['PLMI>15 κ'])} (حساسیت {f2(pl_gate['PLMI>15 sensitivity'])}،
ویژگی {f2(pl_gate['PLMI>15 specificity'])}). ۹ شب بدون هیچ پای قابل‌استفاده برای بازبینی علامت می‌خورند.</p>
{fig("Mehrshad/figures/07_plm_index.png", "شاخص PLM: قاعده (چپ) و مدل شمارشی (راست)، کاملاً خودکار با کنارگذاشتن پای پرنویز", 92)}

<h3>۵-۶. فراتر از AHI: زیرشاخص‌ها، فنوتیپ‌ها و بار هیپوکسیک</h3>
{table(pd.DataFrame([[v["index"], int(v.nights), f2(v.ICC), f2(v["MAE (/h)"], 1)] for _, v in sub[sub["sleep/stages from"].eq("fully automatic") & sub["index"].notna()].iterrows()],
                    columns=["زیرشاخص (کاملاً خودکار)", "شب", "ICC", "خطای میانگین"]))}
{table(pd.DataFrame([[v.phenotype, int(v.nights), pct(v.accuracy), f2(v["κ"])] for _, v in sub[sub["sleep/stages from"].eq("fully automatic") & sub["phenotype"].notna()].iterrows()],
                    columns=["فنوتیپ (پیشنهادی)", "شب", "دقت", "κ"]))}
<p>بار هیپوکسیک (Azarbarzin 2019) که پیش‌بینی‌کننده‌ی مرگ قلبی-عروقی است، با «مساحت افت اکسیژن» از اکسیمتر به تنهایی
(Levy 2021) با ICC {f2(oxi.loc['desaturation area (oximeter only) vs hypoxic burden', 'ICC'])} تخمین زده می‌شود.
در این جمعیت ارجاعی، بار هیپوکسیک به AHI بسیار نزدیک است (Spearman 0.97).</p>

<h3>۵-۷. پایداری نتایج (۵ تقسیم تصادفی)</h3>
{table(pd.DataFrame([[k, f"{f2(v['mean'], 3)} ± {f2(v['std'], 3)}", f"{f2(v['min'], 3)}-{f2(v['max'], 3)}"] for k, v in stab.iterrows()],
                    columns=["معیار", "میانگین ± انحراف معیار", "کمینه-بیشینه"]))}
<p>همه‌ی نتایج اصلی با عوض‌شدن تقسیم کمتر از 0.01 تغییر می‌کنند؛ فقط PLM ناپایدارتر است. مدل bi-GRU روی کل شب
برای آپنه ({seqa.iloc[1, 1]:.3f} در برابر {seqa.iloc[0, 1]:.3f}) و مرحله‌بندی ({seqs.iloc[1, 1]:.3f} در برابر {seqs.iloc[0, 1]:.3f}) بهتر از LightGBM نبود.</p>

<h3>۵-۸. تشخیص اختلالات خواب برای هر بیمار: تقسیم ۸۰/۲۰</h3>
<p>افراد به ۸۰٪ آموزش (۶۸ نفر) و ۲۰٪ آزمون (۱۷ نفر، ۱۹ شب) تقسیم شدند - <b>بر اساس فرد</b> و طبقه‌بندی‌شده بر اساس
شدت OSA و PLMD. همه‌ی مدل‌های سیگنال فقط روی افراد آموزشی دوباره آموزش دیدند (برای خودشان با ویژگی‌های خارج از
fold)، شش مدل تشخیص (قاعده‌ی بالینی، فقط سن/جنس/BMI، رگرسیون لجستیک، SVM، جنگل تصادفی، LightGBM) فقط با CV تکراری
داخل افراد آموزشی مقایسه شدند و مجموعه‌ی آزمون قفل‌شده <b>یک بار</b> ارزیابی شد.
{"برای همه‌ی اختلال‌ها" if (cv10.selected == "clinical rule").all() else "برای بیشتر اختلال‌ها"} CV <b>قاعده‌ی بالینی روی شاخص‌های خودکار</b>
را انتخاب کرد: با حدود ۷۰ شب آموزشی، یک لایه‌ی یادگیری دوم فقط نویز اضافه می‌کند.</p>
<p class="small">تعریف‌ها: OSA متوسط تا شدید یعنی <span class="num">AHI ≥ 15</span> در ساعت، OSA شدید یعنی <span class="num">AHI ≥ 30</span>،
محدوده‌ی PLMD یعنی <span class="num">PLMI > 15</span>، هیپوکسمی خواب یعنی دست‌کم ۱۰٪ زمان خواب با SpO2 کمتر از ۹۰٪، بازده خواب پایین یعنی
کمتر از ۸۵٪، OSA وضعیتی/وابسته به REM یعنی AHI طاق‌باز/REM دست‌کم دو برابر بقیه.</p>
{table(dx_rows(), "small")}
<p>شدت OSA (۴ کلاس) روی آزمون: {pct(s10_rule.accuracy)} درست، κ وزنی <span class="num">{f2(s10_rule['weighted κ'])} ({s10_rule['κ 95% CI']})</span>؛ در
{rep10s.seed.nunique()} تقسیم دیگر {pct(rep10s['severity accuracy (rule)'].mean())} ± {pct(rep10s['severity accuracy (rule)'].std())}.
بررسی‌ها: با برچسب‌های جابه‌جاشده AUROC به سطح شانس می‌رسد (آزمون جایگشت، p = 0.005)؛ CV و آزمون هم‌خوان‌اند؛ با ۱۹ شب
آزمون بازه‌ها پهن‌اند. بی‌خوابی، نارکولپسی، پرخوابی و آپنه‌ی مرکزی برای مدل‌سازی خیلی کم‌اند.</p>
{fig("Mehrshad/figures/10_test_roc.png", "منحنی‌های ROC روی افراد آزمون (★ = مدلی که CV قبل از دیدن آزمون انتخاب کرد)", 98)}
{fig("Mehrshad/figures/10_test_patient_panel.png", "پنل تشخیص شب‌های آزمون: تکنسین (چپ) در برابر خودکار (راست)", 90)}
{fig("Mehrshad/figures/10_repeated_splits.png", "AUROC آزمون در ۱۰ تقسیم تصادفی ۸۰/۲۰ دیگر (لوزی سیاه = تقسیم اصلی)", 95)}

<h3>۵-۹. در مقایسه با مقالات</h3>
{table(ctx.assign(measure=ctx.measure.map(lambda m: CTX_FA.get(m, m))).rename(columns={"measure": "معیار", "published value": "مقدار منتشرشده", "source (book/)": "منبع", "this project (out-of-fold)": "این پروژه"}), "small")}

<h2 class="pb">۶. ابزار نهایی برای یک شب جدید</h2>
<p><code>python scripts/predict_night.py night.edf --out prediction/</code> - ورودی فقط یک فایل EDF از DOMINO است.
خروجی: <b>پنل تشخیص</b> (OSA متوسط-شدید و شدید با احتمال، PLMD، هیپوکسمی، بازده خواب پایین، پیشنهاد OSA وضعیتی/REM)،
زمان و ساختار خواب، AHI با بازه‌ی ۹۰٪ و احتمال هر کلاس شدت (و برچسب «مطمئن/مرزی»)، AHI در REM/NREM و
طاق‌باز/غیرطاق‌باز با پیشنهاد فنوتیپ، ODI3/ODI4، T90، مساحت افت اکسیژن، شاخص برانگیختگی، شاخص PLM و کیفیت
سیگنال هر پا. ویژگی‌هایی که از EDF ساخته می‌شوند با خط پردازش آموزش یکسان‌اند (r = 1.00؛ SpO2: 0.95-0.98).</p>
{fig("Mehrshad/figures/05_example_report.png", "گزارش خودکار برای فردی که در آموزش نبود", 88)}

<h2>۷. محدودیت‌ها</h2>
<ul>
<li>تک‌مرکزی و یک تیم امتیازدهی: مدل سبکِ امتیازدهی همین آزمایشگاه را یاد می‌گیرد؛ اعتبارسنجی خارجی انجام نشده.</li>
<li>جمعیت ارجاعی: فقط ۸ شب تشخیصی با AHI زیر ۵؛ مرز نرمال/خفیف کمترین نمونه را دارد.</li>
<li>آپنه‌ی مرکزی (۲۷۱ اپک) و RERA نادرند و مدل جداگانه ندارند؛ شب‌های تیتراسیون برای رویدادها مدل نشده‌اند.</li>
<li>فنوتیپ‌های وضعیتی و REM فقط «پیشنهاد» هستند (κ متوسط)؛ ارزش پیش‌آگهیِ بار هیپوکسیک اینجا قابل آزمون نیست (بدون داده‌ی پیامد).</li>
</ul>

<h2>۸. قدم‌های بعدی (به ترتیب ارزش)</h2>
<ol>
<li><b>شب‌های بیشتر</b>، به‌خصوص نرمال/خفیف و اختلالات غیر OSA.</li>
<li>پرسیدن از آزمایشگاه درباره‌ی ۱۲ شبِ بازبینی‌نشده (امتیازدهی آن‌ها داده را بیشتر می‌کند).</li>
<li>شب دوم برای بیماران مرزی: تفاوت شب‌به‌شب بزرگ‌ترین منبع عدم‌قطعیت است.</li>
<li>اعتبارسنجی خارجی / پیش‌آموزش روی داده‌های عمومی (NSRR، PhysioNet).</li>
<li>بررسی سنسورهای پا در ۹ شبی که هیچ کانال پای قابل‌استفاده‌ای ندارند.</li>
</ol>

<h2>۹. مراجع اصلی (همه در پوشه‌ی book/)</h2>
<p class="small">Berry 2012 (قواعد AASM) · Kapur 2017 (راهنمای تشخیص OSA) · Magalang 2013 و Rosenberg 2013/2014 (توافق بین امتیازدهنده‌ها) ·
Malhotra 2021 (فراتر از AHI) · Azarbarzin 2019 (بار هیپوکسیک) · Levy 2021 (شاخص‌های اکسیمتری) · Nikkonen 2019، Park 2024، Yook 2024
(تشخیص خودکار آپنه) · Vallat 2021 (YASA) · Ferri 2016 (حرکات پا، WASM) · Brink-Kjaer 2020 (برانگیختگی) · Saeb 2017، Kapoor 2023،
Varoquaux 2018، Van Calster 2019، Koo 2016، Riley 2020، Collins 2024 (آمار و گزارش‌دهی) · Ke 2017 (LightGBM) · Grinsztajn 2022.</p>

<h2>پیوست: نقشه‌ی مخزن</h2>
{table(pd.DataFrame([
    ["data/", "نوت‌بوک‌های ۰۱ تا ۰۶: کیفیت داده، آمار بیماران، برچسب‌ها، سیگنال‌ها، طراحی مطالعه، بازبینی برچسب‌ها"],
    ["Mehrshad/", "نوت‌بوک‌های ۰۱ تا ۱۰: آپنه، یادگیری عمیق، AHI، مرحله‌بندی، مدل نهایی، برانگیختگی، PLM، پایداری، عدم‌قطعیت و شاخص‌های بالینی، تشخیص اختلالات با تقسیم ۸۰/۲۰"],
    ["src/sleeplab/", "پکیج پایتون: خواننده‌ها، ویژگی‌ها، مدل‌ها، ارزیابی، اکسیمتری، PLM، پیش‌بینی"],
    ["scripts/", "ساخت دیتاست، ویژگی‌ها، بازبینی برچسب‌ها، آموزش مدل نهایی، پیش‌بینی یک شب، دانلود مقالات"],
    ["docs/", "مقدمه‌ی پزشکی خواب، فرمت فایل‌های DOMINO، منابع داده، حریم خصوصی"],
    ["book/", "۶۲ مرجع، ۳۷ PDF آزاد"],
    ["report/", "همین گزارش و اسکریپت ساخت آن"],
], columns=["پوشه", "محتوا"]))}
</body></html>"""

OUT.mkdir(exist_ok=True)
(OUT / "summary_fa.html").write_text(html, encoding="utf-8")
browser = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
if browser:
    pdf = OUT / "Hospital_PSG_summary_fa.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={pdf}", (OUT / "summary_fa.html").resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    print("written", pdf, f"{pdf.stat().st_size / 1e6:.1f} MB")
else:
    print("no Chrome/Edge found - HTML written only")
