"""WW-HYPE SLC to merged land-cover aggregation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class MergedLandcoverMapping:
    """Explicit mapping from HYPE SLC classes to merged land-cover groups."""

    class_order: tuple[str, ...]
    long_names: dict[str, str]
    slc_classes: dict[str, tuple[int, ...]]
    source_legend: str | None = None
    source_report: str | None = None
    notes: str | None = None

    @property
    def all_slc_classes(self) -> tuple[int, ...]:
        return tuple(
            slc
            for group in self.class_order
            for slc in self.slc_classes[group]
        )


def load_landcover_mapping(path: str | Path) -> MergedLandcoverMapping:
    """Load and validate a merged land-cover mapping from YAML."""
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    groups = payload.get("groups", {})
    class_order = tuple(payload.get("class_order", groups.keys()))

    missing_groups = [group for group in class_order if group not in groups]
    if missing_groups:
        raise ValueError(f"Land-cover mapping is missing group definitions: {missing_groups}")

    long_names: dict[str, str] = {}
    slc_classes: dict[str, tuple[int, ...]] = {}
    for group in class_order:
        definition = groups[group]
        long_names[group] = str(definition.get("long_name", group))
        values = tuple(int(value) for value in definition.get("slc_classes", []))
        if not values:
            raise ValueError(f"Land-cover group '{group}' has no SLC classes.")
        slc_classes[group] = values

    all_classes = [value for group in class_order for value in slc_classes[group]]
    duplicates = sorted({value for value in all_classes if all_classes.count(value) > 1})
    if duplicates:
        raise ValueError(f"SLC classes assigned to more than one land-cover group: {duplicates}")

    metadata = payload.get("metadata", {})
    return MergedLandcoverMapping(
        class_order=class_order,
        long_names=long_names,
        slc_classes=slc_classes,
        source_legend=metadata.get("source_legend"),
        source_report=metadata.get("source_report"),
        notes=metadata.get("notes"),
    )


def merge_slc_fractions(
    slc_fractions: np.ndarray,
    available_slc_classes: np.ndarray,
    mapping: MergedLandcoverMapping,
    *,
    require_complete_coverage: bool = True,
) -> np.ndarray:
    """Aggregate SLC fractions to explicit merged land-cover groups.

    Parameters
    ----------
    slc_fractions
        Array shaped ``(..., n_slc)``.
    available_slc_classes
        Numeric SLC identifiers corresponding to the last axis of ``slc_fractions``.
    mapping
        Explicit SLC-to-land-cover mapping.
    require_complete_coverage
        If True, every available SLC class must be assigned exactly once.
    """
    fractions = np.asarray(slc_fractions, dtype=np.float64)
    slc_ids = np.asarray(available_slc_classes, dtype=np.int64)
    if fractions.shape[-1] != slc_ids.size:
        raise ValueError("Last SLC-fraction dimension does not match available SLC classes.")

    index = {int(slc): position for position, slc in enumerate(slc_ids)}
    configured = set(mapping.all_slc_classes)
    available = set(int(value) for value in slc_ids)

    unknown = sorted(configured.difference(available))
    if unknown:
        raise ValueError(f"Land-cover mapping references unavailable SLC classes: {unknown}")

    if require_complete_coverage:
        unmapped = sorted(available.difference(configured))
        if unmapped:
            raise ValueError(f"Available SLC classes are not mapped: {unmapped}")

    merged = []
    for group in mapping.class_order:
        positions = [index[slc] for slc in mapping.slc_classes[group]]
        merged.append(np.nansum(fractions[..., positions], axis=-1))
    return np.stack(merged, axis=-1)
