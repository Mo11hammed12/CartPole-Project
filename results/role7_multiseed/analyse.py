#!/usr/bin/env python3
"""Reproduce Tables 2, 3 and 4 of the role 7 report from summary_runs.csv.

Ten runs: vanilla DQN and Double DQN, seeds 42-46.
Standard library only; no torch, no numpy.

Usage:
    python3 analyse.py [path/to/summary_runs.csv]

With no argument the script reads summary_runs.csv from its own directory.
"""

import csv
import math
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

# ---------------------------------------------------------------- statistics


def mean(values):
    return sum(values) / len(values)


def sample_sd(values):
    """Sample standard deviation (n-1 denominator), as used throughout the report."""
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    MAXIT, EPS, FPMIN = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    """Two-sided p-value of Student's t with df degrees of freedom."""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


# ---------------------------------------------------------------- formatting


def fmt(value, places):
    """Round half up to a fixed number of places (Python's round() is half-to-even)."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_UP))


def fmt_signed(value, places):
    s = fmt(abs(value), places)
    return ("-" if value < 0 else "+") + s


def fmt_steps(value):
    return fmt(value / 1000.0, 1) + "k"


# ---------------------------------------------------------------- the analysis

# (key in the CSV, label in the report, formatter, is Table 3 metric)
METRICS = [
    ("peak_val_mean", "Peak validation mean", lambda v: fmt(v, 1), True),
    ("final_val_mean", "Final validation mean (episode 500)", lambda v: fmt(v, 1), True),
    ("final100_train_mean", "Final 100-episode training mean", lambda v: fmt(v, 1), True),
    ("mean_val_all_checkpoints", "Mean validation over all 11 checkpoints", lambda v: fmt(v, 1), True),
    ("total_env_steps", "Total environment steps", fmt_steps, False),
    ("wall_seconds", "Wall-clock per run (s)", lambda v: fmt(v, 1), False),
]

LABEL_WIDTH = 40


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("summary_runs.csv is empty")
    for r in rows:
        for key, _, _, _ in METRICS:
            r[key] = float(r[key])
        r["seed"] = int(r["seed"])
        r["peak_episode"] = int(r["peak_episode"])
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "summary_runs.csv")
    rows = load(path)

    algos = ["vanilla", "double"]
    names = {"vanilla": "Vanilla DQN", "double": "Double DQN"}
    by = {a: {r["seed"]: r for r in rows if r["algorithm"] == a} for a in algos}

    seeds = sorted(by["vanilla"])
    if sorted(by["double"]) != seeds:
        raise SystemExit("the two algorithms were not run on the same seeds")

    print("Role 7: vanilla DQN vs Double DQN")
    print("Source: %s" % path)
    print("Runs: %d (%s, seeds %s)" % (len(rows), " and ".join(names[a] for a in algos),
                                       ", ".join(str(s) for s in seeds)))
    print("Differences are taken as vanilla minus Double DQN, paired by seed.")
    print()

    # ---------------------------------------------------------------- Table 2
    print("Table 2. Mean +- sample standard deviation across the five seeds")
    print()
    header = "%-*s %22s %22s" % (LABEL_WIDTH, "Metric", names["vanilla"], names["double"])
    print(header)
    print("-" * len(header))
    table2 = {}
    for key, label, form, _ in METRICS:
        cells = []
        for a in algos:
            vals = [by[a][s][key] for s in seeds]
            m, sd = mean(vals), sample_sd(vals)
            table2[(a, key)] = (m, sd)
            cells.append("%s +- %s" % (form(m), form(sd)))
        print("%-*s %22s %22s" % (LABEL_WIDTH, label, cells[0], cells[1]))
    print()

    # ---------------------------------------------------------------- Table 3
    print("Table 3. Paired comparison by seed, vanilla minus Double DQN")
    print("  pooled sd = sqrt((sd_vanilla^2 + sd_double^2) / 2), the spread between seeds")
    print("  within one algorithm; t = mean difference / (sd of the five paired")
    print("  differences / sqrt(5)), 4 degrees of freedom.")
    print()
    header = ("%-*s %13s %11s %11s %9s %8s"
              % (LABEL_WIDTH, "Metric", "Mean diff", "Pooled sd",
                 "Paired sd", "t(4)", "p"))
    print(header)
    print("-" * len(header))
    table3 = {}
    for key, label, form, in_table3 in METRICS:
        if not in_table3:
            continue
        diffs = [by["vanilla"][s][key] - by["double"][s][key] for s in seeds]
        md = mean(diffs)
        sd_v = sample_sd([by["vanilla"][s][key] for s in seeds])
        sd_d = sample_sd([by["double"][s][key] for s in seeds])
        pooled = math.sqrt((sd_v ** 2 + sd_d ** 2) / 2.0)
        paired = sample_sd(diffs)
        t = md / (paired / math.sqrt(len(diffs)))
        p = t_two_sided_p(t, len(diffs) - 1)
        table3[key] = (md, pooled, paired, t, p)
        print("%-*s %13s %11s %11s %9s %8s"
              % (LABEL_WIDTH, label, fmt_signed(md, 1), fmt(pooled, 1),
                 fmt(paired, 1), fmt(t, 2), fmt(p, 2)))
    print()

    # ---------------------------------------------------------------- Table 4
    print("Table 4. All ten runs, one row each")
    print()
    header = ("%-6s %-9s %28s %19s %26s"
              % ("Seed", "Algorithm", "Peak validation (episode)",
                 "Final validation", "Final-100 training mean"))
    print(header)
    print("-" * len(header))
    for a in algos:
        for s in seeds:
            r = by[a][s]
            print("%-6d %-9s %28s %19s %26s"
                  % (s, names[a].replace(" DQN", ""),
                     "%s (%d)" % (fmt(r["peak_val_mean"], 1), r["peak_episode"]),
                     fmt(r["final_val_mean"], 1),
                     fmt(r["final100_train_mean"], 1)))
    print()

    # ------------------------------------------- compute cost, quoted in section 4
    print("Compute cost, paired as above (the report quotes these in section 4)")
    print()
    for key, label in (("total_env_steps", "Total environment steps"),
                       ("wall_seconds", "Wall-clock per run (s)")):
        diffs = [by["vanilla"][s][key] - by["double"][s][key] for s in seeds]
        md = mean(diffs)
        paired = sample_sd(diffs)
        t = md / (paired / math.sqrt(len(diffs)))
        p = t_two_sided_p(t, len(diffs) - 1)
        if key == "total_env_steps":
            print("  %-28s mean difference %s steps, t(4) = %s, p = %s"
                  % (label, fmt_signed(md, 0), fmt(t, 2), fmt(p, 2)))
        else:
            print("  %-28s mean difference %s s, t(4) = %s, p = %s"
                  % (label, fmt_signed(md, 1), fmt(t, 2), fmt(p, 2)))
    print()


if __name__ == "__main__":
    main()
