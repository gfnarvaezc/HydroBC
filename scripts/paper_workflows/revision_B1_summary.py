#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

FINAL_EVAL = (
    RUN
    / "optuna"
    / "full"
    / "evaluation"
)

B1 = (
    RUN
    / "revision_20261009"
    / "B1_spatiotemporal_1990_2005_to_2006_2016"
)

B1_EVAL = (
    B1
    / "evaluation"
)

OUT = (
    B1
    / "summary"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CUTOFF = pd.Timestamp(
    "2006-01-01"
)

MIN_CASES = 5

CONTINENTS = [
    "africa",
    "asia",
    "europe",
    "ice-greenland",
    "n-america",
    "oceania",
    "s-america",
]


def canonical_id(values):

    values = pd.Series(
        values
    )

    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    result = values.astype(
        "string"
    )

    valid = numeric.notna()

    result.loc[
        valid
    ] = (
        numeric.loc[
            valid
        ]
        .round()
        .astype(
            "Int64"
        )
        .astype(
            "string"
        )
    )

    return result


def deterministic(
    obs,
    fcst,
):

    obs = np.asarray(
        obs,
        dtype=float,
    )

    fcst = np.asarray(
        fcst,
        dtype=float,
    )

    mask = (
        np.isfinite(obs)
        & np.isfinite(fcst)
    )

    obs = obs[
        mask
    ]

    fcst = fcst[
        mask
    ]

    if len(obs) < MIN_CASES:
        return None

    mean_o = np.mean(
        obs
    )

    mean_f = np.mean(
        fcst
    )

    std_o = np.std(
        obs,
        ddof=1,
    )

    std_f = np.std(
        fcst,
        ddof=1,
    )

    if (
        std_o > 0
        and std_f > 0
    ):

        r = float(
            np.corrcoef(
                obs,
                fcst,
            )[0, 1]
        )

    else:

        r = np.nan


    alpha = (
        float(
            std_f / std_o
        )
        if std_o > 0
        else np.nan
    )

    beta = (
        float(
            mean_f / mean_o
        )
        if abs(
            mean_o
        ) > 1e-12
        else np.nan
    )


    if np.all(
        np.isfinite(
            [
                r,
                alpha,
                beta,
            ]
        )
    ):

        kge = float(
            1.0
            - np.sqrt(
                (r - 1.0) ** 2
                + (alpha - 1.0) ** 2
                + (beta - 1.0) ** 2
            )
        )

    else:

        kge = np.nan


    rmse = float(
        np.sqrt(
            np.mean(
                (
                    fcst
                    - obs
                ) ** 2
            )
        )
    )

    mae = float(
        np.mean(
            np.abs(
                fcst
                - obs
            )
        )
    )


    return {
        "KGE": kge,
        "r": r,
        "alpha": alpha,
        "beta": beta,
        "RMSE": rmse,
        "MAE": mae,
    }


rows = []

case_audit = []


for continent in CONTINENTS:

    final_path = (
        FINAL_EVAL
        / (
            f"forecast_verification_cases_{continent}_"
            "global_mean_log_residual_ensemble_mean_shift.parquet"
        )
    )

    temporal_path = (
        B1_EVAL
        / (
            f"forecast_verification_cases_{continent}_"
            "global_mean_log_residual_ensemble_mean_shift.parquet"
        )
    )


    if not final_path.exists():
        raise FileNotFoundError(
            final_path
        )

    if not temporal_path.exists():
        raise FileNotFoundError(
            temporal_path
        )


    final = pd.read_parquet(
        final_path,
        columns=[
            "station_id",
            "valid_time",
            "initial_month",
            "valid_month",
            "lead",
            "qobs_specific_mmday",
            "raw_mean",
            "corrected_mean",
            "raw_crps",
            "corrected_crps",
        ],
    )


    temporal = pd.read_parquet(
        temporal_path,
        columns=[
            "station_id",
            "valid_time",
            "initial_month",
            "valid_month",
            "lead",
            "corrected_mean",
            "corrected_crps",
        ],
    )


    for frame in [
        final,
        temporal,
    ]:

        frame[
            "station_id"
        ] = canonical_id(
            frame[
                "station_id"
            ]
        )

        frame[
            "valid_time"
        ] = pd.to_datetime(
            frame[
                "valid_time"
            ]
        )


    final = final.loc[
        final[
            "valid_time"
        ]
        >= CUTOFF
    ].copy()


    temporal = temporal.loc[
        temporal[
            "valid_time"
        ]
        >= CUTOFF
    ].copy()


    keys = [
        "station_id",
        "valid_time",
        "initial_month",
        "valid_month",
        "lead",
    ]


    temporal = temporal.rename(
        columns={
            "corrected_mean": (
                "temporal_corrected_mean"
            ),
            "corrected_crps": (
                "temporal_corrected_crps"
            ),
        }
    )


    final = final.rename(
        columns={
            "corrected_mean": (
                "fullperiod_corrected_mean"
            ),
            "corrected_crps": (
                "fullperiod_corrected_crps"
            ),
        }
    )


    merged = final.merge(
        temporal,
        on=keys,
        how="inner",
        validate="one_to_one",
    )


    case_audit.append(
        {
            "continent": continent,
            "fullperiod_cases_2006plus": len(
                final
            ),
            "temporal_cases_2006plus": len(
                temporal
            ),
            "common_cases": len(
                merged
            ),
            "common_stations": merged[
                "station_id"
            ].nunique(),
            "first_valid_time": (
                merged[
                    "valid_time"
                ].min()
                if len(
                    merged
                )
                else pd.NaT
            ),
            "last_valid_time": (
                merged[
                    "valid_time"
                ].max()
                if len(
                    merged
                )
                else pd.NaT
            ),
        }
    )


    group_cols = [
        "station_id",
        "initial_month",
        "lead",
        "valid_month",
    ]


    for keys_group, group in merged.groupby(
        group_cols,
        observed=True,
        sort=False,
    ):

        if len(
            group
        ) < MIN_CASES:
            continue


        obs = group[
            "qobs_specific_mmday"
        ].to_numpy(
            dtype=float
        )


        forecasts = {
            "raw": group[
                "raw_mean"
            ].to_numpy(
                dtype=float
            ),
            "fullperiod": group[
                "fullperiod_corrected_mean"
            ].to_numpy(
                dtype=float
            ),
            "temporal": group[
                "temporal_corrected_mean"
            ].to_numpy(
                dtype=float
            ),
        }


        metrics = {
            name: deterministic(
                obs,
                values,
            )
            for name, values in forecasts.items()
        }


        if any(
            result is None
            for result in metrics.values()
        ):
            continue


        raw_crps = pd.to_numeric(
            group[
                "raw_crps"
            ],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        full_crps = pd.to_numeric(
            group[
                "fullperiod_corrected_crps"
            ],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        temporal_crps = pd.to_numeric(
            group[
                "temporal_corrected_crps"
            ],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )


        valid_prob = (
            np.isfinite(
                raw_crps
            )
            & np.isfinite(
                full_crps
            )
            & np.isfinite(
                temporal_crps
            )
        )


        if valid_prob.sum() >= MIN_CASES:

            crps_raw = float(
                np.mean(
                    raw_crps[
                        valid_prob
                    ]
                )
            )

            crps_full = float(
                np.mean(
                    full_crps[
                        valid_prob
                    ]
                )
            )

            crps_temporal = float(
                np.mean(
                    temporal_crps[
                        valid_prob
                    ]
                )
            )

            crpss_full = (
                1.0
                - crps_full
                / crps_raw
                if crps_raw > 0
                else np.nan
            )

            crpss_temporal = (
                1.0
                - crps_temporal
                / crps_raw
                if crps_raw > 0
                else np.nan
            )

        else:

            crps_raw = np.nan
            crps_full = np.nan
            crps_temporal = np.nan
            crpss_full = np.nan
            crpss_temporal = np.nan


        station_id, initial_month, lead, valid_month = keys_group


        base = {
            "continent": continent,
            "station_id": station_id,
            "initial_month": int(
                initial_month
            ),
            "lead": int(
                lead
            ),
            "valid_month": int(
                valid_month
            ),
            "n_cases": int(
                len(
                    group
                )
            ),
            "CRPS_raw": crps_raw,
            "CRPS_fullperiod": crps_full,
            "CRPS_temporal": crps_temporal,
            "CRPSS_fullperiod": crpss_full,
            "CRPSS_temporal": crpss_temporal,
        }


        for model_name, result in metrics.items():

            for metric_name, value in result.items():

                base[
                    f"{metric_name}_{model_name}"
                ] = value


        rows.append(
            base
        )


groups = pd.DataFrame(
    rows
)


if groups.empty:
    raise RuntimeError(
        "No B1 eligible groups after 2006."
    )


groups.to_parquet(
    OUT
    / "B1_spatiotemporal_station_init_lead.parquet",
    index=False,
)

groups.to_csv(
    OUT
    / "B1_spatiotemporal_station_init_lead.csv",
    index=False,
)


audit = pd.DataFrame(
    case_audit
)

audit.to_csv(
    OUT
    / "B1_case_intersection_audit.csv",
    index=False,
)


summary = (
    groups.groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "station_id",
            "size",
        ),
        n_stations=(
            "station_id",
            "nunique",
        ),

        median_KGE_raw=(
            "KGE_raw",
            "median",
        ),
        median_KGE_fullperiod=(
            "KGE_fullperiod",
            "median",
        ),
        median_KGE_temporal=(
            "KGE_temporal",
            "median",
        ),

        median_r_raw=(
            "r_raw",
            "median",
        ),
        median_r_fullperiod=(
            "r_fullperiod",
            "median",
        ),
        median_r_temporal=(
            "r_temporal",
            "median",
        ),

        median_RMSE_raw=(
            "RMSE_raw",
            "median",
        ),
        median_RMSE_fullperiod=(
            "RMSE_fullperiod",
            "median",
        ),
        median_RMSE_temporal=(
            "RMSE_temporal",
            "median",
        ),

        median_CRPSS_fullperiod=(
            "CRPSS_fullperiod",
            "median",
        ),
        median_CRPSS_temporal=(
            "CRPSS_temporal",
            "median",
        ),
    )
    .reset_index()
)


summary[
    "delta_KGE_temporal_vs_raw"
] = (
    summary[
        "median_KGE_temporal"
    ]
    - summary[
        "median_KGE_raw"
    ]
)

summary[
    "delta_KGE_temporal_vs_fullperiod"
] = (
    summary[
        "median_KGE_temporal"
    ]
    - summary[
        "median_KGE_fullperiod"
    ]
)

summary[
    "delta_RMSE_temporal_vs_raw"
] = (
    summary[
        "median_RMSE_temporal"
    ]
    - summary[
        "median_RMSE_raw"
    ]
)

summary[
    "delta_CRPSS_temporal_vs_fullperiod"
] = (
    summary[
        "median_CRPSS_temporal"
    ]
    - summary[
        "median_CRPSS_fullperiod"
    ]
)


summary.to_csv(
    OUT
    / "B1_spatiotemporal_summary_by_lead.csv",
    index=False,
)


print()
print("=" * 130)
print("B1 — CASE SUPPORT")
print("=" * 130)

print(
    audit.to_string(
        index=False
    )
)


print()
print("=" * 130)
print("B1 — SPATIO-TEMPORAL RESULT BY LEAD")
print("=" * 130)

print(
    summary.round(
        4
    ).to_string(
        index=False
    )
)


# ============================================================================
# Figure
# ============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(
        14.5,
        4.4,
    ),
    sharex=True,
)


for model, label in [
    (
        "raw",
        "Raw WW-HYPE",
    ),
    (
        "fullperiod",
        "PH full-period",
    ),
    (
        "temporal",
        "PH temporal holdout",
    ),
]:

    axes[
        0
    ].plot(
        summary[
            "lead"
        ],
        summary[
            f"median_KGE_{model}"
        ],
        marker="o",
        label=label,
    )


    axes[
        1
    ].plot(
        summary[
            "lead"
        ],
        summary[
            f"median_r_{model}"
        ],
        marker="o",
        label=label,
    )


axes[
    2
].plot(
    summary[
        "lead"
    ],
    summary[
        "median_CRPSS_fullperiod"
    ],
    marker="o",
    label="PH full-period",
)

axes[
    2
].plot(
    summary[
        "lead"
    ],
    summary[
        "median_CRPSS_temporal"
    ],
    marker="o",
    label="PH temporal holdout",
)


axes[
    0
].axhline(
    0,
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)

axes[
    1
].axhline(
    0,
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)

axes[
    2
].axhline(
    0,
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)


axes[
    0
].set_title(
    "(a) Kling–Gupta efficiency"
)

axes[
    1
].set_title(
    "(b) Correlation"
)

axes[
    2
].set_title(
    "(c) CRPSS relative to Raw"
)


axes[
    0
].set_ylabel(
    "Median KGE"
)

axes[
    1
].set_ylabel(
    "Median r"
)

axes[
    2
].set_ylabel(
    "Median CRPSS"
)


for ax in axes:

    ax.set_xlabel(
        "Lead month"
    )

    ax.grid(
        alpha=0.2
    )


handles, labels = axes[
    0
].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    frameon=False,
)

fig.tight_layout(
    rect=[
        0,
        0.10,
        1,
        1,
    ]
)


fig.savefig(
    OUT
    / "B1_spatiotemporal_validation.png",
    dpi=500,
    bbox_inches="tight",
)

fig.savefig(
    OUT
    / "B1_spatiotemporal_validation.pdf",
    bbox_inches="tight",
)

plt.close(
    fig
)


print()
print("Outputs:")
print(OUT)
print()
print("B1 SUMMARY COMPLETE")
