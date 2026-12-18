from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
r = root / "results"
df = pd.read_csv(r / "metrics.csv")
ci = pd.read_csv(r / "paired_ci.csv")
order = ["all", "below5", "mild", "moderate", "severe"]
summary = df.groupby(["group", "width"])[
    ["MAE", "bias", "count_abs", "time_abs", "TST_MAE", "severity_accuracy"]
].mean()
summary.to_csv(r / "summary.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
summary.MAE.unstack().reindex(order).plot.bar(
    ax=axes[0], rot=0, color=["#ef8d32", "#185381"]
)
axes[0].set_ylabel("AHI MAE (events/hour)")
axes[0].legend(["10 s", "30 s"])
for idx, seed in enumerate(sorted(ci.seed.unique())):
    q = ci[ci.seed.eq(seed)].set_index("group").loc[order]
    axes[1].errorbar(
        q.delta,
        [i + 0.16 * (idx - 1) for i in range(5)],
        xerr=[q.delta - q.low, q.high - q.delta],
        fmt="o",
        label=str(seed),
    )
axes[1].axvline(0, color="gray", ls="--")
axes[1].set_yticks(range(5), order)
axes[1].set_xlabel("MAE difference (10 s minus 30 s), 95% CI")
axes[1].legend(title="Split")
fig.tight_layout()
fig.savefig(r / "windows.png", dpi=150)
intro = """این آزمایش مستقل، تعداد شروع رویدادهای تنفسی را در پنجره‌های ۱۰ و ۳۰ ثانیه‌ای برآورد می‌کند. خروجی، شمارش است و زمان دقیق پایان رویداد را تعیین نمی‌کند. در هر دو روش ویژگی‌های تنفس، ضربان و اکسیژن و احتمال بیداری YASA استفاده شد. زمان خواب جمع احتمال خواب YASA است. مدل‌های این آزمایش با مدل پنج‌مرحله‌ای اصلی و کالیبراسیون آن متفاوت‌اند.
در جمعیت توسعه، بازهٔ کوتاه‌تر خطای خفیف را در هر سه تقسیم افزایش داد. کاهش کوچک خطای شدید با عدم قطعیت همراه بود. بازهٔ ۳۰ ثانیه‌ای برای این ترکیب مناسب‌تر بود.
اثر شمارش و زمان با میانگین دو ترتیب جایگزینی شمارش و زمان مرجع در نسبت AHI محاسبه شد. جمع دو اثر علامت‌دار برابر خطای خام است. مقادیر مطلق دو اثر ممکن است یکدیگر را خنثی کنند و نباید با هم جمع شوند. این تفکیک، علت قطعی خطا یا خطای مدل اصلی را تعیین نمی‌کند. زمان خواب مرجع فقط برای ارزیابی استفاده شد. فاصله اطمینان با ۲۰۰۰ بازنمونه‌گیری زوجی بیمار روی پیش‌بینی‌های ثابت هر تقسیم محاسبه شد."""
html = (
    '<meta charset="utf-8"><main lang="fa" dir="rtl" style="font:16px/2 Tahoma;max-width:1150px;margin:auto"><h1>مقایسهٔ بازه‌های شمارش</h1><p>'
    + intro
    + '</p><img width="100%" src="results/windows.png">'
)
for title, frame in [
    ("میانگین سه تقسیم", summary.reset_index()),
    ("اختلاف خطا و فاصلهٔ اطمینان", ci),
    ("نتایج کامل", df),
]:
    html += (
        "<h2>"
        + title
        + '</h2><div dir="ltr" style="overflow:auto">'
        + frame.to_html(index=False, float_format=lambda x: f"{x:.3f}")
        + "</div>"
    )
(root / "RESULTS.html").write_text(html + "</main>", encoding="utf-8")
