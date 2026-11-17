"""Build a static report from aggregate experiment outputs only."""
from pathlib import Path
import sys, json, hashlib, platform
import importlib.metadata as metadata
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
r = root / 'results'
m = pd.read_csv(r / 'metrics.csv')
s = pd.read_csv(r / 'severity_errors.csv')
c = pd.read_csv(r / 'paired_ci.csv')
a = pd.read_csv(r / 'split_audit.csv')
assert len(a) == 15 and a.subject_overlap.eq(0).all()
assert a.inner_folds_verified.eq(4).all()
assert len(m) == 6 and m.n.eq(92).all()
mean = m.groupby('model')[['mae', 'severity_accuracy', 'icc_2_1', 'bias']].mean()
mean.to_csv(r / 'mean_metrics.csv')
order = ['below5', 'mild', 'moderate', 'severe']
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ['MAE', 'bias']):
    s.groupby(['severity', 'model'])[metric].mean().unstack().reindex(order).plot.bar(ax=ax, rot=0)
    ax.set(ylabel=f'Mean {metric} across splits (/h)', xlabel='Reference AHI group')
    ax.axhline(0, color='black', linewidth=.6)
    ax.grid(axis='y', alpha=.2)
fig.tight_layout()
fig.savefig(r / 'severity_comparison.png', dpi=180)
plt.close(fig)
intro = '''# بررسی گزارش و آزمایش کالیبراسیون مقاوم

این مطالعه روی ۹۲ شب تشخیصی انجام شد. ۸ شب AHI زیر ۵، ۱۵ شب خفیف، ۲۱ شب متوسط و ۴۸ شب شدید بودند. گروه زیر ۵ به معنای کنترل سالم تأییدشده نیست.

در هر سه تقسیم، خطای کلی کمی کمتر شد؛ ولی هر سه فاصلهٔ اطمینان اختلاف MAE شامل صفر هستند. بنابراین روش جدید فعلاً نامزد پژوهشی است و جایگزین مدل اصلی نشده است. خطای گروه خفیف در هر سه تقسیم بیشتر شد؛ در گروه شدید MAE کمتر ولی کم‌برآوردی بیشتر شد. بهبود میانگین به‌تنهایی برای انتخاب مدل کافی نیست.

زمان خواب از امتیازدهی تکنسین گرفته شده است؛ این نتایج مربوط به سامانهٔ کاملاً خودکار نیست. سه تقسیم، تکرار روی همان مجموعهٔ توسعه‌اند و سه مطالعهٔ مستقل محسوب نمی‌شوند. هیچ ادعای برابری با متخصص یا اعتبارسنجی خارجی از این نتایج حاصل نمی‌شود.

جدایی افراد در ۱۵ fold بیرونی و ۶۰ fold داخلی بررسی شد. کالیبراسیون فقط از پیش‌بینی خارج از fold داخلی آموزش ساخته شد. اشتراک بیمار باعث خطا و توقف می‌شود. این تضمین به صحت شناسه‌های فرد در داده‌های موجود وابسته است.

## مسیر پیشنهادی بعدی

۱. تعریف آزمون آینده‌نگر با بیماران جدید و قفل‌کردن آن پیش از انتخاب روش؛ تمام شب‌های هر فرد در یک بخش بمانند.

۲. توسعه و ارزیابی وزن‌دهی کیفیت سیگنال و عدم‌قطعیت، فقط در بخش آموزش؛ هدف، شناسایی موارد نیازمند بازبینی متخصص است.

۳. ارزیابی جداگانهٔ خطای شمارش رویداد و تخمین زمان خواب، سپس ارزیابی کل مسیر خودکار؛ گزارش حساسیت در مرزهای شدت و خطای بیماران شدید.

۴. بررسی مدل زمانی چندوظیفه‌ای مرحلهٔ خواب و رویداد تنفسی به عنوان فرضیهٔ آینده، پس از تثبیت برچسب‌ها و برنامهٔ ارزیابی. این بخش هنوز اجرا نشده و نتیجه‌ای برای آن ادعا نمی‌شود.

## جداول

جدول‌های کامل و نمودارها در RESULTS.html و پوشهٔ results موجودند. README.md روش، محدودیت‌ها و منابع را توضیح می‌دهد.
'''
(root / 'REPORT.md').write_text(intro, encoding='utf-8')
sections = [('میانگین سه تقسیم (توصیفی)', mean.reset_index()), ('تمام معیارها', m), ('اختلاف MAE و فاصله اطمینان ۹۵٪ (مقاوم منهای پایه)', c), ('ترکیب جمعیت', pd.read_csv(r / 'cohort.csv')), ('خطا به تفکیک شدت', s), ('کنترل جدایی افراد', a)]
html = '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>AHI calibration study</title><style>body{font:16px Tahoma,Arial;max-width:1400px;margin:30px auto;padding:20px;line-height:1.9}table{border-collapse:collapse;direction:ltr;font:13px Arial;display:block;overflow:auto}td,th{border:1px solid #ccd;padding:8px}th{background:#edf3fa}img{max-width:100%}p{white-space:pre-line}</style>'
html += '<p>' + intro.replace('#', '') + '</p>'
for title, frame in sections:
    html += '<h2>' + title + '</h2>' + frame.to_html(index=False, float_format=lambda x: f'{x:.4f}')
html += '<h2>نمودارها</h2><img src="results/comparison.png"><img src="results/severity_comparison.png"></html>'
(root / 'RESULTS.html').write_text(html, encoding='utf-8')
manifest = {'note': 'Environment captured after completed experiment; hashes identify delivered code.', 'python': platform.python_version(), 'packages': {p: metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','lightgbm','matplotlib','pyarrow']}, 'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')}}
(r / 'environment.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(mean.to_string())
