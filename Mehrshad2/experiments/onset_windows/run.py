"""Matched onset-count comparison. No identifiers or individual predictions exported."""

import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def bins(onsets, seconds, size):
    t = np.asarray(onsets, float)
    if not np.isfinite(t).all():
        raise ValueError("Missing onset")
    return np.bincount(
        (t[(t >= 0) & (t < size * seconds)] // seconds).astype(int), minlength=size
    )


def components(pred_count, pred_hours, true_count, true_hours):
    # Symmetric decomposition of signed AHI error (averages both orders).
    if min(pred_hours, true_hours) <= 0:
        raise ValueError("Zero sleep time")
    count = (pred_count - true_count) * (1 / pred_hours + 1 / true_hours) / 2
    time = (pred_count + true_count) * (1 / pred_hours - 1 / true_hours) / 2
    if not np.isclose(count + time, pred_count / pred_hours - true_count / true_hours):
        raise ValueError("Error accounting mismatch")
    return count, time


def features(resp, slow, fs, width, n):
    x = {}
    for i, channel in enumerate(resp):
        a = channel[: n * width * fs].reshape(n, width * fs)
        x[f"amplitude{i}"] = np.ptp(a, axis=1)
        x[f"variation{i}"] = a.std(axis=1)
    for i, channel in enumerate(slow[:2]):
        a = channel[: n * width].reshape(n, width)
        x[f"mean{i}"] = a.mean(axis=1)
        x[f"range{i}"] = np.ptp(a, axis=1)
    base = pd.DataFrame(x).replace([np.inf, -np.inf], np.nan)
    return pd.concat(
        [base.shift(t // width).add_suffix(f"_{t}") for t in (-60, -30, 0, 30, 60)],
        axis=1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    os.environ["SLEEPLAB_DATASET_ROOT"] = str(args.data / "dataset")
    sys.path.insert(0, str(args.repo / "src"))
    from sleeplab import dataset, evaluate

    rec = dataset.recordings(reviewed_only=True)
    rec = rec.loc[rec.study_type.eq("diagnostic")].set_index("rec_id")
    if rec.subject_id.isna().any() or not rec.index.is_unique:
        raise ValueError("Invalid metadata")
    yp = pd.read_parquet(args.data / "cache/yasa_probs.parquet")
    stages = ["W", "N1", "N2", "N3", "R"]
    data = {10: [], 30: []}
    refs = {}
    for rid, row in rec.iterrows():
        meta = dataset.load_meta(rid)
        if meta["subject_id"] != row.subject_id or meta.get("cpap_onset_s") is not None:
            raise ValueError("Unexpected patient or treatment")
        grid = dataset.epoch_grid(dataset.load_hypnogram(rid), meta["duration_s"])
        y = yp[yp.rec_id.eq(rid)].sort_values("epoch")
        if not np.array_equal(y.epoch.to_numpy(), grid.epoch.to_numpy()):
            raise ValueError("YASA grid mismatch")
        p = y[["yasa_" + s for s in stages]].to_numpy()
        if (
            not np.isfinite(p).all()
            or not np.allclose(p.sum(1), 1, atol=0.002)
            or (p < 0).any()
        ):
            raise ValueError("Invalid probabilities")
        sleep = grid.stage.isin(stages[1:]).to_numpy()
        valid = grid.stage.isin(stages).to_numpy()
        events = dataset.load_events(rid)
        starts = events.loc[events.type.isin(dataset.AH_TYPES), "onset_s"]
        resp, fs, _ = dataset.load_signals(rid, "resp")
        slow, _, _ = dataset.load_signals(rid, "slow")
        for width in data:
            k = 30 // width
            n = len(grid) * k
            x = features(resp, slow, int(fs), width, n)
            target = bins(starts, width, n) * sleep.repeat(k)
            refs[rid] = (target.sum(), sleep.sum() / 120)
            if not sleep.any() or not np.isclose(
                target.sum() * 120 / sleep.sum(), row.calc_AHI, atol=0.01
            ):
                raise ValueError("Reference reconstruction mismatch")
            x["wake_prob"] = p[:, 0].repeat(k)
            data[width].append(
                x.assign(
                    rid=rid,
                    person=row.subject_id,
                    target=target,
                    valid=valid.repeat(k),
                    hours=(1 - p[:, 0]).repeat(k) * width / 3600,
                )
            )
    results, checks = [], []
    people = rec.subject_id.unique()
    for width, frames in data.items():
        d = pd.concat(frames, ignore_index=True)
        cols = d.columns.difference(
            ["rid", "person", "target", "valid", "hours"]
        ).tolist()
        for seed in (17, 29, 43):
            for fold, (tr, te) in enumerate(
                evaluate.random_subject_folds(people, 5, seed)
            ):
                train = d[d.person.isin(people[tr]) & d.valid]
                test = d[d.person.isin(people[te])]
                overlap = set(train.person) & set(test.person)
                if overlap or not len(test):
                    raise ValueError("Invalid partition")
                checks.append(
                    dict(width=width, seed=seed, fold=fold, overlap=len(overlap))
                )
                model = LGBMRegressor(
                    objective="poisson",
                    n_estimators=160,
                    num_leaves=24,
                    learning_rate=0.06,
                    n_jobs=3,
                    random_state=seed,
                    verbosity=-1,
                )
                model.fit(train[cols], train.target)
                pred = model.predict(test[cols])
                if not np.isfinite(pred).all() or (pred < 0).any():
                    raise ValueError("Invalid count")
                nights = (
                    test.assign(count_hat=pred)
                    .groupby("rid")[["count_hat", "hours"]]
                    .sum()
                )
                for rid, q in nights.iterrows():
                    c, h = refs[rid]
                    ce, he = components(q.count_hat, q.hours, c, h)
                    results.append(
                        dict(
                            width=width,
                            seed=seed,
                            rid=rid,
                            person=rec.loc[rid, "subject_id"],
                            ref=c / h,
                            estimate=q.count_hat / q.hours,
                            count_effect=ce,
                            time_effect=he,
                            tst_error_min=60 * (q.hours - h),
                        )
                    )
            print(width, seed, "complete", flush=True)
    df = pd.DataFrame(results)
    if df.duplicated(["width", "seed", "rid"]).any() or len(df) != len(rec) * 6:
        raise ValueError("Incomplete coverage")
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows, intervals = [], []
    for seed, block in df.groupby("seed"):
        for name, lo, hi in [
            ("all", 0, np.inf),
            ("below5", 0, 5),
            ("mild", 5, 15),
            ("moderate", 15, 30),
            ("severe", 30, np.inf),
        ]:
            sub = block[(block.ref >= lo) & (block.ref < hi)].copy()
            sub["err"] = sub.estimate - sub.ref
            for w, g in sub.groupby("width"):
                rows.append(
                    dict(
                        seed=seed,
                        group=name,
                        width=w,
                        nights=len(g),
                        people=g.person.nunique(),
                        MAE=g.err.abs().mean(),
                        bias=g.err.mean(),
                        count_abs=g.count_effect.abs().mean(),
                        time_abs=g.time_effect.abs().mean(),
                        TST_MAE=g.tst_error_min.abs().mean(),
                        severity_accuracy=(
                            np.digitize(g.ref, [5, 15, 30])
                            == np.digitize(g.estimate, [5, 15, 30])
                        ).mean(),
                    )
                )
            pair = (
                sub.pivot(index=["person", "rid"], columns="width", values="err")
                .abs()
                .reset_index()
            )
            delta = pair[10] - pair[30]
            groups = delta.groupby(pair.person).agg(["sum", "size"]).to_numpy()
            ix = np.random.default_rng(seed).integers(
                len(groups), size=(2000, len(groups))
            )
            boot = groups[ix].sum(axis=1)
            low, high = np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])
            intervals.append(
                dict(seed=seed, group=name, delta=delta.mean(), low=low, high=high)
            )
    for name, values in [
        ("metrics", rows),
        ("paired_ci", intervals),
        ("split_audit", checks),
    ]:
        pd.DataFrame(values).to_csv(out / (name + ".csv"), index=False)
    print(
        pd.DataFrame(rows)
        .groupby(["group", "width"])[["MAE", "count_abs", "time_abs"]]
        .mean()
    )


if __name__ == "__main__":
    main()
