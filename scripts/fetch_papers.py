"""Download the open-access papers listed in ``book/catalog.csv`` into ``book/<topic>/``.

Only legal open-access copies are fetched (Europe PMC open-access subset, arXiv, publisher OA PDFs).
Paywalled references stay in the catalogue as DOI links.  Re-running is safe: existing PDFs are kept.

    python scripts/fetch_papers.py            # download missing PDFs, refresh catalog.csv
    python scripts/fetch_papers.py --lookup   # only query Europe PMC for OA status / licence
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1] / "book"
CATALOG = BOOK / "catalog.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
FIELDS = ["id", "topic", "year", "authors", "title", "venue", "doi", "arxiv", "pmcid", "url", "url_pdf", "license",
          "oa", "file", "why", "why_fa"]


def http_get(url: str, timeout: int = 60) -> bytes:
    """GET with urllib; fall back to curl (handles publisher redirects/cookies better)."""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        if data[:5] == b"%PDF-" or not url.lower().split("?")[0].endswith(("pdf", "printable")):
            return data
    except Exception:
        if not shutil.which("curl"):
            raise
    out = subprocess.run(["curl", "-sL", "--max-time", str(timeout), "-A", UA["User-Agent"], url],
                         capture_output=True, check=True)
    return out.stdout


def europepmc_lookup(doi: str = "", title: str = "") -> dict:
    q = f'DOI:"{doi}"' if doi else f'TITLE:"{title}"'
    url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&query="
           + urllib.parse.quote(q))
    try:
        res = json.loads(http_get(url)).get("resultList", {}).get("result", [])
    except Exception:
        return {}
    if not res:
        return {}
    r = res[0]
    return {"pmcid": r.get("pmcid", ""), "oa": r.get("isOpenAccess", ""), "license": r.get("license", ""),
            "doi": r.get("doi", doi), "year": r.get("pubYear", ""), "venue": r.get("journalInfo", {}).get(
                "journal", {}).get("title", "") or r.get("bookOrReportDetails", {}).get("publisher", "")}


def candidate_urls(row: dict) -> list[str]:
    urls = []
    if row.get("url_pdf"):
        urls.append(row["url_pdf"])
    if row.get("arxiv"):
        urls.append(f"https://arxiv.org/pdf/{row['arxiv']}")
    if row.get("pmcid"):
        for v in (1, 2, 3):  # official PMC Article Dataset on AWS (open-access subset)
            urls.append(f"https://pmc-oa-opendata.s3.amazonaws.com/{row['pmcid']}.{v}/{row['pmcid']}.{v}.pdf")
        urls.append(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={row['pmcid']}&blobtype=pdf")
        urls.append(f"https://www.ncbi.nlm.nih.gov/pmc/articles/{row['pmcid']}/pdf/")
    return urls


def safe_name(row: dict) -> str:
    first = re.sub(r"[^A-Za-z]", "", row["authors"].split(",")[0].split()[0]) if row["authors"] else "anon"
    words = re.sub(r"[^A-Za-z0-9 ]", "", row["title"]).split()[:6]
    return f"{row['year']}_{first}_{'_'.join(words)}.pdf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookup", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader(CATALOG.open(encoding="utf-8")))
    for row in rows:
        for f in FIELDS:
            row.setdefault(f, "")
        if row["doi"] and not row["pmcid"]:
            info = europepmc_lookup(doi=row["doi"])
            time.sleep(0.2)
            for k in ("pmcid", "license"):
                if info.get(k) and not row[k]:
                    row[k] = info[k]
            if info.get("oa") == "Y":
                row["oa"] = "Y"
        if args.lookup:
            continue
        target_dir = BOOK / row["topic"]
        target_dir.mkdir(parents=True, exist_ok=True)
        name = row["file"] or safe_name(row)
        target = target_dir / Path(name).name
        if target.exists() and target.stat().st_size > 30_000:
            row["file"] = f"{row['topic']}/{target.name}"
            continue
        if row["oa"] not in ("Y", "arXiv", "publisher-OA", "free-PMC"):
            row["file"] = ""
            continue
        for url in candidate_urls(row):
            try:
                data = http_get(url)
            except Exception as ex:  # try the next mirror
                print(f"   ! {row['id']}: {type(ex).__name__} for {url[:70]}")
                continue
            if data[:5] == b"%PDF-" and len(data) > 30_000:
                target.write_bytes(data)
                row["file"] = f"{row['topic']}/{target.name}"
                print(f"   + {row['id']}: {len(data) / 1e6:.1f} MB")
                break
            time.sleep(0.5)
        else:
            print(f"   - {row['id']}: no PDF obtained")
    with CATALOG.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    got = sum(bool(r["file"]) for r in rows)
    print(f"{got}/{len(rows)} papers available as PDF in book/")
    write_readme(rows)


TOPIC_TITLES = {
    "01_clinical_background": ("1. Clinical background, scoring rules and label reliability",
                               "۱. پیش‌زمینه‌ی بالینی، قواعد امتیازدهی و قابلیت‌اعتماد برچسب‌ها"),
    "02_apnea_detection": ("2. Automatic apnea / hypopnea detection and AHI estimation",
                           "۲. تشخیص خودکار آپنه/هیپوپنه و تخمین AHI"),
    "03_sleep_staging_eeg": ("3. Sleep staging from EEG (brain signals)", "۳. مرحله‌بندی خواب از EEG (سیگنال‌های مغزی)"),
    "04_arousal_and_other_disorders": ("4. Arousals and other sleep disorders", "۴. arousal و دیگر اختلالات خواب"),
    "05_ml_methods_statistics": ("5. Machine-learning methodology and statistics", "۵. روش‌شناسی یادگیری ماشین و آمار"),
    "06_tools_and_datasets": ("6. Tools and public datasets", "۶. ابزارها و داده‌های عمومی"),
}
LABELS = {
    "en": {"head": "| Year | Paper | Get it | Why it matters for this project |", "pdf": "PDF", "free": "free online",
           "link": "link", "pay": "paywalled", "why": "why",
           "foot": "*{n} references, {p} PDFs in this folder. Generated from `catalog.csv` by `scripts/fetch_papers.py`.*"},
    "fa": {"head": "| سال | مقاله | دسترسی | چرا برای این پروژه مهم است |", "pdf": "PDF", "free": "رایگان آنلاین",
           "link": "لینک", "pay": "پولی", "why": "why_fa",
           "foot": "*{n} مرجع، {p} فایل PDF در این پوشه. ساخته‌شده از `catalog.csv` با `scripts/fetch_papers.py`.*"},
}


def _link(r: dict, lang: str = "en") -> str:
    lab = LABELS[lang]
    if r["file"]:
        return f"[{lab['pdf']}]({urllib.parse.quote(r['file'])})"
    if r["pmcid"]:
        return f"[{lab['free']}](https://pmc.ncbi.nlm.nih.gov/articles/{r['pmcid']}/)"
    if r["url"]:
        return f"[{lab['link']}]({r['url']})"
    return lab["pay"]


def write_readme(rows: list[dict]) -> None:
    """book/README.md (Persian) and book/README.en.md (English) from the intros + catalogue."""
    for lang, intro, target in [("fa", "README_intro.fa.md", "README.md"), ("en", "README_intro.md", "README.en.md")]:
        lab = LABELS[lang]
        head = (BOOK / intro).read_text(encoding="utf-8") if (BOOK / intro).exists() else ""
        out = [head.rstrip(), ""]
        for topic, titles in TOPIC_TITLES.items():
            sel = sorted([r for r in rows if r["topic"] == topic], key=lambda r: (-int(r["year"]), r["id"]))
            if not sel:
                continue
            out += [f"## {titles[0 if lang == 'en' else 1]}", "", lab["head"], "|---|---|---|---|"]
            for r in sel:
                first = r["authors"].split(",")[0]
                etal = " et al." if "," in r["authors"] else ""
                ref = f"**{r['title']}** - {first}{etal}, *{r['venue']}*"
                if r["doi"]:
                    ref += f" [doi](https://doi.org/{r['doi']})"
                if r["arxiv"]:
                    ref += f" [arXiv](https://arxiv.org/abs/{r['arxiv']})"
                why = r.get(lab["why"]) or r["why"]
                out.append(f"| {r['year']} | {ref} | {_link(r, lang)} | {why} |")
            out.append("")
        out += [lab["foot"].format(n=len(rows), p=sum(bool(r["file"]) for r in rows)), ""]
        (BOOK / target).write_text(chr(10).join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
