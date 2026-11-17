# Mehrshad2

پژوهش مستقل از فایل‌های قبلی؛ فقط این پوشه محل خروجی است. دادهٔ بیمار، cache
ویژگی، مدل نهایی و فایل‌های اصلی در این پوشه کپی نمی‌شوند. نتیجهٔ اصلی و جدول‌های
کامل در `REPORT.md`، نسخهٔ مرورگر در `RESULTS.html` و نمودارها در `figures` هستند.
فایل `01_results_viewer.ipynb` نمایشگر نتایج است و آموزش مدل را تکرار نمی‌کند.

## بازتولید در PowerShell

از داخل این پوشه:

```powershell
& 'C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe' -B -m unittest discover -s tests -v
& 'C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe' -B scripts/run_study.py --repo .. --out . --seeds 17 29 43
& 'C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe' -B scripts/build_report.py --repo .. --out .
```

اجرا فقط داده‌های آماده را می‌خواند و از توابع سازندهٔ cache و دیتاست استفاده
نمی‌کند. بایت‌کد پایتون با `-B` غیرفعال است. فولدر خروجی را همین Mehrshad2 قرار
دهید. نسخهٔ کتابخانه‌ها و اثرانگشت ورودی‌ها در `results/provenance.json` ثبت است.
نام‌ها و ردیف‌های فردی خروجی داده نمی‌شوند.

نتایج داخلی برای توسعه‌اند؛ تکرار تقسیم افراد، ارزیابی خارجی محسوب نمی‌شود.
مدل قبلی پروژه جایگزین نشده است. دامنهٔ ممیزی فنی و مطالعهٔ منابع در گزارش مشخص
شده است؛ خواندن تمام مقاله‌ها یا بازبینی بالینی تمام ثبت‌ها ادعا نمی‌شود.
