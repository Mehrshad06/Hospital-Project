from pathlib import Path
import json,platform,importlib.metadata as md
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;r=root/'results'
m=pd.read_csv(r/'metrics.csv');s=pd.read_csv(r/'severity_errors.csv');audit=pd.read_csv(r/'split_audit.csv')
assert len(audit)==15 and audit.overlap.eq(0).all()
mean=m.groupby('method')[['mae','bias','severity_accuracy','icc_2_1']].mean()
mean.to_csv(r/'mean_metrics.csv')
delta=mean.loc['selected','mae']-mean.loc['baseline','mae']
sub=s.groupby(['severity','method']).MAE.mean().unstack()
conclusion=f"میانگین خطای پایه {mean.loc['baseline','mae']:.3f} و روش انتخابی {mean.loc['selected','mae']:.3f} رویداد در ساعت بود. اختلاف روش انتخابی منهای پایه {delta:.3f} بود. "
for group in ['mild','severe']:
    conclusion+=f"گروه {group} از {sub.loc[group,'baseline']:.3f} به {sub.loc[group,'selected']:.3f} رسید. "
ci=pd.read_csv(r/'paired_ci.csv')
conclusion+=f"در {int(((ci.low<=0)&(ci.high>=0)).sum())} تقسیم از سه تقسیم، فاصله اطمینان اختلاف شامل صفر بود. این مقایسه در مجموعه توسعه است و ادعای اعتبارسنجی خارجی ندارد."
(root/'CONCLUSION.md').write_text(conclusion,encoding='utf-8')
strata=s.groupby(['severity','method'])[['MAE','bias']].mean()
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,v in zip(axes,['MAE','bias']):
    strata[v].unstack().reindex(['below5','mild','moderate','severe']).plot.bar(ax=ax,rot=0)
    ax.set_ylabel(v+' events/hour');ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(r/'severity.png',dpi=170);plt.close(fig)
text='''# ارزیابی خودکار AHI

زمان خواب و انتخاب اپک‌های خواب در پیش‌بینی از مدل مرحله‌بندی به دست می‌آیند. کالیبراسیون هم با پیش‌بینی خودکار خارج از fold افراد آموزش ساخته می‌شود. هیچ مرحله یا زمان خواب تکنسین در تابع پیش‌بینی آزمون وارد نمی‌شود. برچسب‌های تکنسین برای آموزش نظارت‌شده و مرجع ارزیابی استفاده می‌شوند.

تمام اپک‌های موجود در جدول ویژگی شب‌های تشخیصی واجد شرایط وارد آزمون شدند. انتخاب شب‌ها مربوط به جمعیت تشخیصی بدون CPAP است. این آزمایش با ویژگی‌های سیگنال ذخیره‌شده اجرا شده است. ورود EDF جدید و بازتولید ویژگی از ابتدا در این اجرا آزمایش نشده است. صحت عمومی مدل YASA و عدم همپوشانی جمعیت آموزش اصلی آن با بیمارستان مستقلاً بررسی نشده است.

سه تقسیم تصادفی افراد با seedهای 17 و 29 و 43 و پنج fold بیرونی اجرا شد. در هر fold چهار تقسیم داخلی برای تولید پیش‌بینی خودکار انجام شد. تمام شب‌های هر فرد از هر دو مدل مرحله‌بندی و شمارش رویداد خارج نگه داشته شدند. صحت این کنترل به شناسه‌های موجود وابسته است.

مدل پایه از خواب سخت و کالیبراسیون لگاریتمی استفاده می‌کند. روش انتخابی شش ترکیب خواب سخت یا احتمالی و کالیبراسیون خطی خام، لگاریتمی و لگاریتمی با وزن مساوی گروه شدت را بررسی می‌کند. انتخاب فقط داخل آموزش، بر اساس میانگین خطای چهار گروه شدت انجام می‌شود. ارزیابی ارزان کالیبراسیون در داخل آموزش از پیش‌بینی‌های OOF مشترک استفاده می‌کند و ارزیابی مستقل نهایی آن با fold بیرونی انجام می‌شود. نتیجه انتخاب داخلی تخمین بی‌طرف مستقلی محسوب نمی‌شود.

تقسیم‌ها روی همان جمعیت توسعه تکرار شده‌اند. بیماران غالباً مبتلا به آپنه هستند و زیر ۵ به معنی سالم تأییدشده نیست. معیار اصلی خطای AHI و خطا به تفکیک شدت است. فاصله اطمینان اختلاف MAE با ۱۰۰۰ بازنمونه‌گیری زوجی بیمار محاسبه می‌شود. کاهش خطای تمام زیرگروه‌ها تضمین نشده است.

مدل عملیاتی قبلی تغییر نکرده است. تمام فایل‌های این مطالعه جدید هستند. هیچ پیش‌بینی سطح بیمار صادر نشده است.
'''
(root/'README.md').write_text(text,encoding='utf-8')
html='<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>Automatic AHI</title><style>body{font:16px Tahoma;max-width:1300px;margin:30px auto;line-height:1.9}table{direction:ltr;border-collapse:collapse;font:13px Arial}td,th{padding:8px;border:1px solid #ccd}img{max-width:100%}p{white-space:pre-line}</style><p>'+conclusion+'</p><p>'+text.replace('#','')+'</p>'
for name,table in [('میانگین توصیفی تقسیم‌ها',mean.reset_index()),('تمام معیارها',m),('خطای شدت',s),('فاصله اطمینان',pd.read_csv(r/'paired_ci.csv')),('انتخاب داخلی',pd.read_csv(r/'selection.csv')),('کنترل اشتراک بیمار',audit)]:html+='<h2>'+name+'</h2>'+table.to_html(index=False,float_format=lambda x:f'{x:.4f}')
html+='<img src="results/severity.png"></html>'
(root/'RESULTS.html').write_text(html,encoding='utf-8')
(r/'environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':{p:md.version(p) for p in ['numpy','pandas','lightgbm','scikit-learn','matplotlib']}},indent=2))
print(mean.to_string());print(strata.to_string())
