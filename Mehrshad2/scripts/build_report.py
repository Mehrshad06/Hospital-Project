"""Build aggregate Markdown/HTML reports and a reader notebook; no source writes."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import pandas as pd
import nbformat


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out
    m=pd.read_csv(out/'results/staging_metrics.csv')
    d=pd.read_csv(out/'results/paired_deltas.csv')
    audit=json.loads((out/'results/data_audit.json').read_text())
    def table(df):
        cols=list(df.columns)
        rows=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
        for row in df.itertuples(index=False,name=None):
            rows.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |')
        return '\n'.join(rows)
    selected=['seed','model','accuracy','kappa','macro_F1','F1_W','F1_N1','F1_N2','F1_N3','F1_R','TST_MAE_min']
    overview=[]
    for fname,task in [('01_model_comparison.csv','Apnea epoch classification'),('03_ahi_agreement.csv','AHI with scored sleep'),
                        ('04_staging_comparison.csv','Sleep staging'),('05_fully_automatic_arousal_plm.csv','Arousal / PLM indices')]:
        df=pd.read_csv(args.repo/'Mehrshad/results'/fname)
        df.to_csv(out/'results'/('historical_'+fname),index=False)
        overview.append((task,fname,df))
    diagnoses=pd.read_csv(args.repo/'Mehrshad/results/10_test_results.csv')
    diagnoses=diagnoses[diagnoses.selected.eq(True)]
    diagnoses.to_csv(out/'results/historical_diagnosis_selected.csv',index=False)
    delta_mean=d.delta_kappa.mean()
    decision=('کاپا در میانگین تقسیم‌ها افزایش داشت.' if delta_mean>0 else 'کاپا در میانگین تقسیم‌ها افزایش نداشت.')
    report=f'''# Mehrshad2 — گزارش پژوهشی، ۲۰۲۶-۱۱-۱۷

## دامنه و حفاظت از فایل‌ها

تمام خروجی‌های این مرحله فقط در Mehrshad2 ساخته شده‌اند. فایل‌های قبلی، وزن‌های مدل
و داده‌های اصلی تغییر داده نشده‌اند. اثرانگشت فایل‌های موجود مخزن قبل و بعد از
آزمایش مقایسه شده است؛ نتیجه در provenance.json آمده است. دادهٔ فردی و نام بیمار
در خروجی‌های این پوشه ذخیره نشده‌اند.

دیتاست شامل {audit['nights']} شب از {audit['people']} نفر است؛
{audit['reviewed_nights']} شب از {audit['reviewed_people']} نفر تأییدشده‌اند.
تمام آرایه‌های canonical از نظر finite بودن نمونه‌ها اسکن شده‌اند. این بررسی
جای مرور سیگنال توسط تکنسین را نمی‌گیرد. فایل‌های خام از نظر نوع و حجم فهرست
شده‌اند؛ کل فایل‌های اختصاصی دوباره رمزگشایی و تمام PDFهای کتابخانه خوانده نشده‌اند.

## تحلیل خط پردازش

ورودی EDF یا DOMINO به کانال‌ها و نرخ‌های مشترک تبدیل می‌شود؛ برچسب‌های
تکنسین به اپک ۳۰ ثانیه‌ای و شمارش رویداد متصل می‌شوند. مدل مرحله‌بندی از
EEG/EOG/EMG و احتمال YASA استفاده می‌کند. مدل Poisson رویدادها را می‌شمارد و
AHI از تقسیم شمارش خواب بر زمان خواب به دست می‌آید. مدل‌های برانگیختگی و PLM
شاخه‌های جدا دارند. مرحلهٔ تشخیص عمدتاً آستانه‌گذاری شاخص‌های خودکار است؛
طبقه‌بندی یک شاخص با تشخیص جامع پزشکی همهٔ اختلالات یکی نیست.

## آزمایش تازه: الگوی انتقال مراحل خواب

مقایسهٔ زوجی روی سه تقسیم تصادفی افراد، هرکدام پنج fold. ورودی و مدل LightGBM
دو روش یکسان‌اند. ماتریس انتقال فقط از برچسب‌های افراد آموزش برازش می‌شود.
رمزگشای Viterbi امتیاز log احتمال مراحل را با ۰٫۲ برابر log انتقال جمع می‌کند؛
این ضریب پیش از مشاهدهٔ نتیجه ثابت شد و تنظیم ابرپارامتر روی آزمون انجام نشد.
رمزگشا بین شب‌ها و شکاف‌های اپک از نو شروع می‌شود. احتمال خروجی کالیبره‌شده
یا بازتولید دقیق HMM مقاله ادعا نمی‌شود.

{table(m[selected])}

### اختلاف کاپا و بازهٔ اطمینان ۹۵٪

۵۰۰ بازنمونه‌گیری زوجی از افراد برای هر تقسیم؛ تکرار تقسیم‌ها نمونه‌های مستقل
نیست و بازه‌های آن‌ها نباید به‌عنوان سه مطالعهٔ مستقل ادغام شوند.

{table(d)}

{decision} این مطالعه داخلی و اکتشافی است؛ انتخاب یا استقرار مدل نهایی از آن
به‌تنهایی نتیجه نمی‌شود. اثر روش تازه بر AHI، PLM و برانگیختگی هنوز اندازه‌گیری
نشده و اعداد تاریخی زیر نتیجهٔ روش جدید نیستند.

![مقایسه زوجی](figures/paired_comparison.png)

![ماتریس خطا](figures/confusion_matrices.png)

## خروجی‌های قبلی پروژه — تاریخی و جدا از آزمایش تازه

این جدول‌ها از فایل‌های نتایج پروژه خوانده شده‌اند و در این مرحله دوباره اجرا
نشده‌اند. اندازهٔ نمونه، هدف و پروتکل هر جدول متفاوت است.

'''
    for task,fname,df in overview:
        report+=f'### {task}\n\nمنبع: Mehrshad/results/{fname}\n\n{table(df)}\n\n'
    report+='### تشخیص‌های منتخب در آزمون تاریخی\n\n'+table(diagnoses)+'\n\n'
    report+='''## اولویت‌های ادامه

۱. بررسی F1 هر مرحله و خطای زمان خواب همراه کاپا؛ بهبود یک معیار کافی نیست.
۲. ارزیابی اثر مرحله‌بندی جدید بر شاخص‌ها با تقسیم هماهنگ مدل‌های رویداد و خواب.
۳. دادهٔ نرمال/خفیف و امتیازدهی دوم برای اندازه‌گیری اختلاف تکنسین‌ها.
۴. ارزیابی خارجی و بررسی انتقال یادگیری U-Sleep با تطبیق کانال و مجوز.
۵. نارکولپسی، RBD و سایر اختلالات کم‌نمونه به گروه داده و برچسب اختصاصی نیاز دارند.

منابع، کاربرد و محدودیت دسترسی در [literature.md](literature.md) آمده‌اند.
برای بازتولید، دستورهای README را اجرا کنید. نصب کتابخانهٔ اضافی بدون نیاز
آزمایشی انجام نشده است؛ NumPy، Pandas، LightGBM، scikit-learn و Matplotlib
برای این مطالعه کافی‌اند. این نتیجه برای تصمیم درمانی مستقل ارزیابی نشده است.
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    html='<!doctype html><meta charset="utf-8"><title>Mehrshad2 Results</title><style>body{font:16px system-ui;margin:32px}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ccd}th{background:#eaf0fa}img{max-width:100%}</style><h1>Mehrshad2 — paired subject CV</h1><p>Internal exploratory evaluation. Historical results are separate. No deployment claim.</p>'
    html+=m[selected].to_html(index=False,float_format=lambda v:f'{v:.4f}')+d.to_html(index=False,float_format=lambda v:f'{v:.4f}')
    html+='<img src="figures/paired_comparison.png"><img src="figures/confusion_matrices.png">'
    (out/'RESULTS.html').write_text(html,encoding='utf-8')
    nb=nbformat.v4.new_notebook()
    nb.cells=[nbformat.v4.new_markdown_cell('# Mehrshad2: aggregate study viewer\nRun from the Mehrshad2 directory. This viewer reads results; it does not retrain models.'),
              nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nroot=Path.cwd()\nif not (root/'results').exists():\n    raise RuntimeError('Open this notebook with Mehrshad2 as the working directory')\ndisplay(pd.read_csv(root/'results/staging_metrics.csv'))\ndisplay(pd.read_csv(root/'results/paired_deltas.csv'))\ndisplay(Image(filename=str(root/'figures/paired_comparison.png')))\ndisplay(Image(filename=str(root/'figures/confusion_matrices.png')))")]
    nbformat.write(nb,out/'01_results_viewer.ipynb')
    print('Built report, HTML table and notebook viewer')


if __name__=='__main__':main()
