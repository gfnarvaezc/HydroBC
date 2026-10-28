"""Hydrological signatures used by the HydroBC bias-correction predictors."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
import xarray as xr


SIGNATURES = (
    "Qm", "q05", "q95", "q70", "mFDC", "DPar", "CV", "Flash",
    "PD", "RLD", "DLD", "BFI", "RC", "EQP", "HPC",
)

SIGNATURE_LONG_NAMES = {
    "Qm": "Mean annual specific runoff",
    "q05": "Normalized high streamflow (5% exceedance)",
    "q95": "Normalized low streamflow (95% exceedance)",
    "q70": "Normalized relatively low streamflow (70% exceedance)",
    "mFDC": "Slope of the flow-duration curve between 30% and 70% exceedance",
    "DPar": "Range of Parde coefficients",
    "CV": "Coefficient of variation of daily streamflow",
    "Flash": "Daily hydrograph flashiness (1 - lag-1 autocorrelation)",
    "PD": "Normalized peak-distribution slope",
    "RLD": "Rising limb density",
    "DLD": "Declining limb density",
    "BFI": "Baseflow index",
    "RC": "Runoff coefficient",
    "EQP": "Streamflow elasticity to precipitation",
    "HPC": "Mean annual number of high-flow pulses",
}


def _safe_nanmean_axis0(values: np.ndarray) -> np.ndarray:
    """Column-wise nanmean without emitting warnings for all-NaN columns."""
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    count = valid.sum(axis=0)
    total = np.where(valid, arr, 0.0).sum(axis=0)
    return np.divide(
        total,
        count,
        out=np.full(arr.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    )


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise ratio defined only for finite positive denominators."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0.0),
    )


@dataclass(frozen=True)
class SignatureConfig:
    """Configuration for simulated hydrological signatures."""

    min_valid_fraction: float = 0.80
    min_valid_years: int = 5
    min_valid_days: int = 365
    min_peaks: int = 10
    bfi_alpha: float = 0.925
    hpc_threshold_multiplier: float = 3.0
    undefined_pd_policy: str = "nan"
    undefined_limb_policy: str = "nan"
    quantile_block_size: int = 512


def _nanquantile_by_block(
    values: np.ndarray,
    quantiles: tuple[float, ...],
    block_size: int,
) -> np.ndarray:
    out = np.full((len(quantiles), values.shape[1]), np.nan, dtype=np.float64)
    for start in range(0, values.shape[1], block_size):
        stop = min(start + block_size, values.shape[1])
        out[:, start:stop] = np.nanquantile(
            values[:, start:stop], quantiles, axis=0, method="linear"
        )
    return out


def _lag1_autocorrelation_matrix(q: np.ndarray) -> np.ndarray:
    x = q[:-1].astype(np.float64, copy=False)
    y = q[1:].astype(np.float64, copy=False)
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum(axis=0)
    sx = np.where(valid, x, 0.0).sum(axis=0)
    sy = np.where(valid, y, 0.0).sum(axis=0)
    mx = np.divide(sx, n, out=np.full(q.shape[1], np.nan), where=n > 0)
    my = np.divide(sy, n, out=np.full(q.shape[1], np.nan), where=n > 0)
    dx = np.where(valid, x - mx, 0.0)
    dy = np.where(valid, y - my, 0.0)
    cov = (dx * dy).sum(axis=0)
    vx = (dx * dx).sum(axis=0)
    vy = (dy * dy).sum(axis=0)
    denom = np.sqrt(vx * vy)
    return np.divide(cov, denom, out=np.full(q.shape[1], np.nan), where=(n >= 3) & (denom > 0))


def _baseflow_index_matrix(q: np.ndarray, alpha: float) -> np.ndarray:
    """Lyne-Hollick-style one-pass digital filter, vectorized over basins."""
    nsub = q.shape[1]
    direct = np.zeros(nsub, dtype=np.float64)
    base_sum = np.zeros(nsub, dtype=np.float64)
    q_sum = np.zeros(nsub, dtype=np.float64)
    previous = np.full(nsub, np.nan, dtype=np.float64)
    previous_valid = np.zeros(nsub, dtype=bool)

    for it in range(q.shape[0]):
        current = q[it].astype(np.float64, copy=False)
        valid = np.isfinite(current) & (current >= 0)
        continuing = valid & previous_valid
        candidate = alpha * direct + ((1.0 + alpha) / 2.0) * (current - previous)
        candidate = np.where(continuing, candidate, 0.0)
        candidate = np.where(valid, np.clip(candidate, 0.0, current), 0.0)
        base = np.where(valid, np.clip(current - candidate, 0.0, current), 0.0)
        base_sum += base
        q_sum += np.where(valid, current, 0.0)
        direct = candidate
        previous = current
        previous_valid = valid

    return np.divide(base_sum, q_sum, out=np.full(nsub, np.nan), where=q_sum > 0)


def _annual_arrays(
    q: np.ndarray,
    dates: pd.DatetimeIndex,
    min_valid_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    years = np.unique(dates.year)
    annual = np.full((len(years), q.shape[1]), np.nan, dtype=np.float64)
    valid_year = np.zeros((len(years), q.shape[1]), dtype=bool)
    for iy, year in enumerate(years):
        mask = dates.year == year
        block = q[mask]
        fraction = np.isfinite(block).sum(axis=0) / float(mask.sum())
        valid = fraction >= min_valid_fraction
        sums = np.nansum(block, axis=0, dtype=np.float64)
        annual[iy, valid] = sums[valid]
        valid_year[iy] = valid
    return years.astype(np.int32), annual, valid_year


def _parde_range(
    q: np.ndarray,
    dates: pd.DatetimeIndex,
    years: np.ndarray,
    valid_year: np.ndarray,
) -> np.ndarray:
    monthly_total = np.zeros((12, q.shape[1]), dtype=np.float64)
    monthly_count = np.zeros((12, q.shape[1]), dtype=np.int32)
    year_to_index = {int(year): i for i, year in enumerate(years)}

    for month in range(1, 13):
        for year in years:
            iy = year_to_index[int(year)]
            mask = (dates.year == year) & (dates.month == month)
            if not mask.any():
                continue
            block = q[mask]
            sums = np.nansum(block, axis=0, dtype=np.float64)
            valid = valid_year[iy]
            monthly_total[month - 1, valid] += sums[valid]
            monthly_count[month - 1, valid] += 1

    monthly_total = np.where(monthly_count > 0, monthly_total, np.nan)
    total = np.nansum(monthly_total, axis=0)
    fraction = np.divide(
        monthly_total,
        total[None, :],
        out=np.full_like(monthly_total, np.nan),
        where=total[None, :] > 0,
    )
    complete = np.isfinite(fraction).sum(axis=0) == 12
    result = np.nanmax(fraction, axis=0) - np.nanmin(fraction, axis=0)
    result[~complete] = np.nan
    return result


def _peak_distribution(q: np.ndarray, qmean: np.ndarray, config: SignatureConfig) -> np.ndarray:
    out = np.full(q.shape[1], np.nan, dtype=np.float64)
    block_size = config.quantile_block_size
    for start in range(0, q.shape[1], block_size):
        stop = min(start + block_size, q.shape[1])
        qb = q[:, start:stop]
        prev = qb[:-2]
        mid = qb[1:-1]
        nxt = qb[2:]
        is_peak = (
            np.isfinite(prev)
            & np.isfinite(mid)
            & np.isfinite(nxt)
            & (mid > prev)
            & (mid >= nxt)
            & (mid > 0)
        )
        peaks = np.where(is_peak, mid, np.nan)
        count = is_peak.sum(axis=0)
        with np.errstate(all="ignore"):
            q90, q50 = np.nanquantile(peaks, [0.90, 0.50], axis=0, method="linear")
        qmean_block = qmean[start:stop]
        valid = (count >= config.min_peaks) & np.isfinite(qmean_block) & (qmean_block > 0)
        values = 100.0 * _safe_ratio(q90 - q50, 40.0 * qmean[start:stop])
        out[start:stop] = np.where(valid, values, np.nan)
        if config.undefined_pd_policy == "zero":
            out[start:stop] = np.where(count < config.min_peaks, 0.0, out[start:stop])
    return out


def _limb_density(
    q: np.ndarray,
    positive: bool,
    undefined_policy: str,
    block_size: int = 1024,
) -> np.ndarray:
    out = np.full(q.shape[1], np.nan, dtype=np.float64)
    for start in range(0, q.shape[1], block_size):
        stop = min(start + block_size, q.shape[1])
        diff = np.diff(q[:, start:stop], axis=0)
        mask = np.isfinite(diff) & ((diff > 0) if positive else (diff < 0))
        total = mask.sum(axis=0)
        starts = mask.copy()
        if mask.shape[0] > 1:
            starts[1:] &= ~mask[:-1]
        limbs = starts.sum(axis=0)
        values = np.divide(
            limbs,
            total,
            out=np.full(stop - start, np.nan, dtype=np.float64),
            where=total > 0,
        )
        if undefined_policy == "zero":
            values = np.where(total == 0, 0.0, values)
        out[start:stop] = values
    return out


def _high_pulse_count(
    q: np.ndarray,
    dates: pd.DatetimeIndex,
    years: np.ndarray,
    valid_year: np.ndarray,
    multiplier: float,
) -> np.ndarray:
    threshold = multiplier * np.nanmedian(q, axis=0)
    counts = np.full((len(years), q.shape[1]), np.nan, dtype=np.float64)
    for iy, year in enumerate(years):
        block = q[dates.year == year]
        above = np.isfinite(block) & (block > threshold[None, :])
        if block.shape[0] == 0:
            continue
        events = above.copy()
        if block.shape[0] > 1:
            events[1:] &= ~above[:-1]
        annual_count = events.sum(axis=0).astype(np.float64)
        counts[iy, valid_year[iy]] = annual_count[valid_year[iy]]
    return _safe_nanmean_axis0(counts)


def _elasticity(q_annual: np.ndarray, p_annual: np.ndarray) -> np.ndarray:
    qbar = _safe_nanmean_axis0(q_annual)
    pbar = _safe_nanmean_axis0(p_annual)
    dq = np.diff(q_annual, axis=0)
    dp = np.diff(p_annual, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = (dq / dp) * (pbar / qbar)[None, :]
    e[(~np.isfinite(dq)) | (~np.isfinite(dp)) | (np.abs(dp) <= 1.0e-9)] = np.nan
    out = np.full(e.shape[1], np.nan, dtype=np.float64)
    for start in range(0, e.shape[1], 1024):
        stop = min(start + 1024, e.shape[1])
        block = e[:, start:stop]
        has_value = np.isfinite(block).any(axis=0)
        if has_value.any():
            out[start:stop][has_value] = np.nanmedian(block[:, has_value], axis=0)
    return out


def compute_simulated_signatures(
    q_specific_mmday: np.ndarray,
    dates: pd.DatetimeIndex,
    subids: np.ndarray,
    *,
    precipitation_annual_mm: np.ndarray | None = None,
    precipitation_years: np.ndarray | None = None,
    config: SignatureConfig | None = None,
) -> xr.Dataset:
    """Compute the 15 simulated hydrological signatures for all HYPE SUBIDs.

    ``q_specific_mmday`` must be daily specific discharge (mm/day), not m3/s.
    The implementation follows the definitions already used in the previous
    CTRIP/R2D2 workflow, but is vectorized for a complete multi-basin HYPE run.
    """
    config = config or SignatureConfig()
    q = np.asarray(q_specific_mmday, dtype=np.float32)
    subids = np.asarray(subids, dtype=np.int64)
    if q.ndim != 2 or q.shape[1] != len(subids):
        raise ValueError("q_specific_mmday must have shape (time, subid).")
    if q.shape[0] != len(dates):
        raise ValueError("Length of dates does not match q_specific_mmday.")

    q = np.where(q < 0, np.nan, q)
    n_valid_days = np.isfinite(q).sum(axis=0)
    with warnings.catch_warnings():
        # All-NaN or data-poor stations are an expected QC state. They are
        # explicitly marked non-representative below, so NumPy's reduction
        # warnings would otherwise create noisy but non-actionable logs.
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        warnings.filterwarnings(
            "ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning
        )
        qmean = np.nanmean(q, axis=0)
        years, q_annual, valid_year = _annual_arrays(q, dates, config.min_valid_fraction)
        n_valid_years = valid_year.sum(axis=0)
        representative = (
            (n_valid_days >= config.min_valid_days)
            & (n_valid_years >= config.min_valid_years)
            & np.isfinite(qmean)
            & (qmean > 0)
        )

        q05v, q70v, q95v, q30v = _nanquantile_by_block(
            q,
            (0.95, 0.30, 0.05, 0.70),
            config.quantile_block_size,
        )

        results: dict[str, np.ndarray] = {}
        results["Qm"] = _safe_nanmean_axis0(q_annual)
        results["q05"] = _safe_ratio(q05v, qmean)
        results["q70"] = _safe_ratio(q70v, qmean)
        results["q95"] = _safe_ratio(q95v, qmean)
        results["mFDC"] = 100.0 * _safe_ratio(q30v - q70v, 40.0 * qmean)
        results["DPar"] = _parde_range(q, dates, years, valid_year)
        qstd = np.nanstd(q, axis=0, ddof=1)
        results["CV"] = _safe_ratio(qstd, qmean)
        results["Flash"] = 1.0 - _lag1_autocorrelation_matrix(q)
        results["PD"] = _peak_distribution(q, qmean, config)
        results["RLD"] = _limb_density(q, True, config.undefined_limb_policy)
        results["DLD"] = _limb_density(q, False, config.undefined_limb_policy)
        results["BFI"] = _baseflow_index_matrix(q, config.bfi_alpha)
        results["HPC"] = _high_pulse_count(
            q, dates, years, valid_year, config.hpc_threshold_multiplier
        )

    results["RC"] = np.full(q.shape[1], np.nan, dtype=np.float64)
    results["EQP"] = np.full(q.shape[1], np.nan, dtype=np.float64)
    if precipitation_annual_mm is not None and precipitation_years is not None:
        p_years = np.asarray(precipitation_years, dtype=np.int32)
        p = np.asarray(precipitation_annual_mm, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != q.shape[1]:
            raise ValueError("precipitation_annual_mm must have shape (year, subid).")
        aligned_p = np.full_like(q_annual, np.nan, dtype=np.float64)
        p_lookup = {int(year): i for i, year in enumerate(p_years)}
        for iy, year in enumerate(years):
            if int(year) in p_lookup:
                aligned_p[iy] = p[p_lookup[int(year)]]
        valid = np.isfinite(q_annual) & np.isfinite(aligned_p) & (q_annual > 0) & (aligned_p > 0)
        q_for_ratio = np.where(valid, q_annual, np.nan)
        p_for_ratio = np.where(valid, aligned_p, np.nan)
        n_pairs = valid.sum(axis=0)
        rc = _safe_ratio(
            _safe_nanmean_axis0(q_for_ratio),
            _safe_nanmean_axis0(p_for_ratio),
        )
        eqp = _elasticity(q_for_ratio, p_for_ratio)
        enough = n_pairs >= config.min_valid_years
        results["RC"] = np.where(enough, rc, np.nan)
        results["EQP"] = np.where(enough, eqp, np.nan)

    for name in SIGNATURES:
        results[name] = np.where(representative, results[name], np.nan)

    dataset = xr.Dataset(
        data_vars={name: ("subid", results[name].astype(np.float32)) for name in SIGNATURES},
        coords={"subid": subids},
    )
    dataset["signature_n_valid_days"] = ("subid", n_valid_days.astype(np.int32))
    dataset["signature_n_valid_years"] = ("subid", n_valid_years.astype(np.int16))
    dataset["signature_representative"] = ("subid", representative.astype(np.int8))
    dataset.attrs.update(
        {
            "title": "Hydrological signatures from WW-HYPE historical simulation",
            "streamflow_input": (
                "daily specific discharge derived from HYPE COUT and model drainage area"
            ),
            "signature_reference_implementation": (
                "HydroBC port of the prior CTRIP/R2D2 signature workflow"
            ),
        }
    )
    for name in SIGNATURES:
        dataset[name].attrs["long_name"] = SIGNATURE_LONG_NAMES[name]
    dataset["Qm"].attrs["units"] = "mm/year"
    dimensionless = (
        "q05", "q95", "q70", "mFDC", "DPar", "CV", "Flash",
        "PD", "RLD", "DLD", "BFI", "RC", "EQP",
    )
    for name in dimensionless:
        dataset[name].attrs["units"] = "1"
    dataset["HPC"].attrs["units"] = "events/year"
    return dataset
