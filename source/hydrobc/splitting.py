"""Deterministic train/test and cross-validation assignments for HydroBC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitDiagnostics:
    """Summary of one split family."""

    station_test_fraction: float
    network_test_fraction: float
    temporal_test_start: str
    temporal_purge_start: str
    temporal_latest_target_init: str
    n_cv_folds: int


def _validate_fraction(value: float) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError("test_fraction must be in (0, 1).")
    return value


def _weighted_group_holdout(
    groups: np.ndarray,
    *,
    test_fraction: float,
    seed: int,
) -> dict[object, str]:
    """Assign complete groups to train/test while approximately balancing station count.

    ``groups`` is one value per station. Groups are never split between train and
    test. The random seed only affects the deterministic permutation used to
    choose the held-out groups.
    """
    test_fraction = _validate_fraction(test_fraction)
    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    if unique.size < 2:
        raise ValueError("At least two unique groups are required for a holdout split.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(unique.size)
    target = test_fraction * counts.sum()
    chosen: list[int] = []
    running = 0.0
    for idx in order:
        if len(chosen) >= unique.size - 1:
            break
        chosen.append(int(idx))
        running += int(counts[idx])
        if running >= target:
            break

    # If the first selected group overshoots badly, compare keeping vs removing it.
    if len(chosen) > 1:
        with_last = abs(running - target)
        without_last = abs((running - counts[chosen[-1]]) - target)
        if without_last < with_last:
            chosen.pop()

    test_groups = {unique[idx] for idx in chosen}
    if not test_groups:
        test_groups = {unique[order[0]]}
    if len(test_groups) == unique.size:
        test_groups.remove(unique[order[-1]])

    return {
        group: ("test" if group in test_groups else "train")
        for group in unique
    }


def entity_holdout_labels(
    groups: np.ndarray,
    *,
    test_fraction: float,
    seed: int,
) -> np.ndarray:
    """Return station-level train/test labels for a complete-group holdout."""
    groups = np.asarray(groups)
    mapping = _weighted_group_holdout(groups, test_fraction=test_fraction, seed=seed)
    return np.asarray([mapping[value] for value in groups], dtype=object)


def _balanced_group_folds(
    groups: np.ndarray,
    *,
    n_folds: int,
    seed: int,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Assign complete groups to approximately balanced cross-validation folds."""
    groups = np.asarray(groups)
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if eligible is None:
        eligible = np.ones(groups.size, dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    if eligible.shape != groups.shape:
        raise ValueError("eligible must have the same shape as groups.")

    output = np.full(groups.size, -1, dtype=np.int16)
    train_groups, counts = np.unique(groups[eligible], return_counts=True)
    if train_groups.size == 0:
        return output
    folds = min(n_folds, train_groups.size)

    rng = np.random.default_rng(seed)
    random_rank = rng.permutation(train_groups.size)
    # Largest groups are placed first, with random order used only to break ties.
    sort_key = np.lexsort((random_rank, -counts))
    fold_load = np.zeros(folds, dtype=np.int64)
    mapping: dict[object, int] = {}
    for idx in sort_key:
        fold = int(np.argmin(fold_load))
        mapping[train_groups[idx]] = fold
        fold_load[fold] += int(counts[idx])

    for i, (group, ok) in enumerate(zip(groups, eligible, strict=True)):
        if ok:
            output[i] = mapping[group]
    return output


def entity_cv_folds(
    groups: np.ndarray,
    split_labels: np.ndarray,
    *,
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Assign CV folds only to entities belonging to the training split."""
    split_labels = np.asarray(split_labels, dtype=object)
    return _balanced_group_folds(
        np.asarray(groups),
        n_folds=n_folds,
        seed=seed,
        eligible=split_labels == "train",
    )


def temporal_split_labels(
    init_times: pd.DatetimeIndex,
    has_target_by_init: np.ndarray,
    *,
    test_years: int,
    purge_months: int,
    explicit_test_start: str | None = None,
) -> tuple[np.ndarray, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Build a temporal split with a purge window between training and testing.

    The latest initialization containing at least one finite observed target is
    used to anchor the automatic test window. All later initializations remain in
    the test split even if observations are unavailable, allowing corrected
    forecasts to be produced and plotted without contaminating training.

    The purge window prevents overlapping valid months from appearing in both
    training and test when forecasts have multiple leads.
    """
    init_times = pd.DatetimeIndex(init_times).normalize()
    has_target_by_init = np.asarray(has_target_by_init, dtype=bool)
    if init_times.size != has_target_by_init.size:
        raise ValueError("has_target_by_init must match init_times.")
    if test_years < 1:
        raise ValueError("test_years must be at least 1.")
    if purge_months < 0:
        raise ValueError("purge_months cannot be negative.")
    if not np.any(has_target_by_init):
        raise ValueError("Temporal splitting requires at least one initialization with targets.")

    latest_target_init = init_times[np.flatnonzero(has_target_by_init)[-1]]
    if explicit_test_start:
        test_start = pd.Timestamp(explicit_test_start).to_period("M").to_timestamp()
    else:
        test_start = (
            latest_target_init.to_period("M") - (test_years * 12 - 1)
        ).to_timestamp()
    purge_start = (test_start.to_period("M") - purge_months).to_timestamp()

    labels = np.full(init_times.size, "train", dtype=object)
    labels[(init_times >= purge_start) & (init_times < test_start)] = "excluded"
    labels[init_times >= test_start] = "test"
    return labels, test_start, purge_start, latest_target_init


def temporal_cv_blocks(
    init_times: pd.DatetimeIndex,
    split_labels: np.ndarray,
    *,
    n_folds: int,
) -> np.ndarray:
    """Assign contiguous time blocks to training initializations.

    Phase 6 can use these ordered blocks for expanding-window validation: block k
    is a validation block and only earlier blocks are eligible for its training
    window. Test and purged initializations retain fold ``-1``.
    """
    init_times = pd.DatetimeIndex(init_times)
    split_labels = np.asarray(split_labels, dtype=object)
    if init_times.size != split_labels.size:
        raise ValueError("split_labels must match init_times.")
    output = np.full(init_times.size, -1, dtype=np.int16)
    train_idx = np.flatnonzero(split_labels == "train")
    if train_idx.size == 0:
        return output
    folds = min(max(2, n_folds), train_idx.size)
    blocks = np.array_split(train_idx, folds)
    for fold, indices in enumerate(blocks):
        output[indices] = fold
    return output


def summarize_entity_split(labels: np.ndarray) -> float:
    """Return the realized fraction of entities assigned to test."""
    labels = np.asarray(labels, dtype=object)
    if labels.size == 0:
        return float("nan")
    return float(np.mean(labels == "test"))
