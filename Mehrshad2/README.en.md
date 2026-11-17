# Mehrshad2

New, isolated research artifacts. Existing source/data/model files are read only.
See REPORT.md for the Persian analysis, RESULTS.html for tables, literature.md for
source links and access limitations, results/ for aggregate CSV/JSON, and figures/
for standalone PNGs. The notebook is a results viewer, not an executed training
notebook. No patient-level exports or fitted models are included.

## Reproduce

From this directory with the existing Python 3.12 environment:

```powershell
python -B -m unittest discover -s tests -v
python -B scripts/run_study.py --repo .. --out . --seeds 17 29 43
python -B scripts/build_report.py --repo .. --out .
```

The fixed-strength tempered Viterbi decoder uses training-only transition counts
and held-out subject predictions. It resets at recording boundaries and epoch gaps.
This is a discriminative sequence score, not a generative HMM or calibrated
posterior. Three repeated random 5-fold splits use the same 104 people; they are
not independent studies or external validation. Strength .2 was fixed before the
run; selecting another value would require new nested model selection.

Mean baseline vs temporal: accuracy .80724 vs .80953, kappa .73465 vs .73702,
macro-F1 .77825 vs .77824, N1 F1 .53017 vs .52273, sleep-duration MAE 10.513 vs
10.310 minutes. Two of three paired kappa confidence intervals include zero.
Keep experimental: reduced N1 F1 and unchanged macro-F1 prevent a general
improvement claim. Downstream AHI/arousal/PLM effects have not been measured.

All 138 canonical recordings were audited for sample finiteness and basic channel
schema; raw files were inventoried by extension and size, not fully decoded again.
PDF literature was not exhaustively read. Input hashes, environment versions and
the absence of changes to existing repository files appear in provenance.json.
Raw file content hashes were not taken, so provenance does not claim a bytewise
before/after verification of the entire raw archive. All code paths only read it.
