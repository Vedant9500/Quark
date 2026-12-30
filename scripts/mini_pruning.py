#!/usr/bin/env python3
"""Fit a cost-weighted quiet pruning rule on paired Mini search replays."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

# Each row records a single quiet candidate in a non-PV search. The last
# four columns are from isolated replays, never inputs to the predictor.
COLUMNS = """
position reason spent probe_margin best_move cutoff alpha depth ply legal quiet
history main_history improving tt_pv check safe from_attack to_attack piece
eval_gap best_gap tt_hit tt_capture nonpawn normal_margin normal_nodes
deep_margin deep_nodes
""".split()
FEATURES = ("bias", "eval_gap/100", "log2_rank", "history/1000", "depth", "check", "safe", "improving")
ABORTED = -99999


def load(path):
    rows = np.load(path, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != len(COLUMNS) or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"Expected a {len(COLUMNS)}-column integer array in {path}")
    data = dict(zip(COLUMNS, rows.T, strict=True))
    if not len(rows) or not np.isin(data["reason"], [0, 1, 2, 3]).all():
        raise ValueError("Missing or invalid pruning decisions")
    return data


def design(data):
    return np.column_stack((
        np.ones(len(data["depth"])),
        np.clip(data["eval_gap"] / 100, -4, 3),
        np.log2(1 + data["quiet"]),
        np.clip(data["history"] / 1000, -6, 6),
        data["depth"], data["check"], data["safe"], data["improving"],
    ))


def fit(data):
    x = design(data)
    margin = data["deep_margin"]
    y = (margin > 0).astype(float)
    # More weight for a missed cutoff with a large margin. Cap mate scores
    # so a handful of tactical outliers cannot dominate the fit.
    weights = 1 + np.clip(margin / 50, 0, 4)
    weights[margin == ABORTED] = 0

    def objective(w):
        z = x @ w
        p = np.exp(-np.logaddexp(0, -z))
        return weights @ (np.logaddexp(0, z) - y*z) + .5*w @ w, x.T @ (weights * (p-y)) + w

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def margin_score(data):
    # Scale the rounded linear rule into Mini evaluation units. No search
    # outcomes enter this expression. The original history has no check bonus.
    return (data["eval_gap"] + np.trunc(data["history"] / 110)
            - 24 * np.frexp(data["quiet"])[1] - 5 * data["depth"]
            + 16 * data["improving"] + 91 * data["check"] - 132 * (1 - data["safe"]))


def report(data):
    margin = data["deep_margin"]
    valid = margin != ABORTED
    for reason, label in enumerate(("searched", "move count", "futility", "exchange")):
        group = valid & (data["reason"] == reason)
        for mask, subset in ((group, "all"), (group & (data["safe"] == 1) & (data["check"] == 1), "safe checks")):
            if mask.any():
                print(f"{label:12} {subset:12} {mask.sum():7d} samples  "
                      f"{(margin[mask] > 0).sum():6d} above alpha  "
                      f"{(margin[mask] >= 50).sum():6d} at least 50 above alpha")
    searched = valid & (data["reason"] == 0)
    score = margin_score(data)
    for threshold in (100, 125, 150, 175, 200, 225):
        skip = searched & (score < -threshold)
        if skip.any():
            # Work inside sampled subtrees may overlap. These are local
            # indicators, not predictions of whole-engine node savings.
            fraction = data["spent"][skip].sum() / max(data["spent"][searched].sum(), 1)
            print(f"margin {threshold}  skip {skip.sum() / searched.sum():.2%}  "
                  f"sampled work {fraction:.2%}  above alpha {(margin[skip] > 0).mean():.3%}  "
                  f"50+ {(margin[skip] >= 50).mean():.3%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing train.npy and validation.npy")
    args = parser.parse_args()
    train = load(args.directory / "train.npy")
    weights = fit(train)
    print("Coefficients", dict(zip(FEATURES, weights.round(4).tolist(), strict=True)))
    report(load(args.directory / "validation.npy"))


if __name__ == "__main__":
    main()
