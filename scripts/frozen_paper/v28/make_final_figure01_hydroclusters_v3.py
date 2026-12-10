#!/usr/bin/env python3
"""Create final Figure 1 with hydrologically ordered cluster labels."""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.preprocessing import StandardScaler


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

SHAPE_ROOT = Path(__import__("os").environ["HYDROBC_SHAPE_ROOT"])

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

ASSIGN_PATH = (
    RUN
    / "hydrocluster_station_assignments.csv"
)

FEATURE_ROOT = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_station"
    / "dataset"
)

OUT = (
    RUN
    / "final_paper_figures"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


SOURCES = {
    "africa": {
        "path": SHAPE_ROOT / "africa" / "AF_20200406_simpl1m_rev1.gpkg",
        "layer": "AF_20200406_simpl1m_rev1",
    },
    "asia": {
        "path": SHAPE_ROOT / "asia" / "AS_20200330_simpl1m_moved-subids-to-eur.gpkg",
        "layer": "AS_20200330_simpl1m_moved-subids-to-eur",
    },
    "europe": {
        "path": SHAPE_ROOT / "europe" / "EU_20200330_simpl1m_corr2020417_moved-subids-from-asia.gpkg",
        "layer": "EU_20200330_simpl1m_corr2020417_moved-subids-from-asia",
    },
    "ice-greenland": {
        "path": SHAPE_ROOT / "ice-greenland" / "ICGRNO_20200330_simpl1m_corr20200417.gpkg",
        "layer": "ICGRNO_20200330_simpl1m_corr20200417",
    },
    "n-america": {
        "path": SHAPE_ROOT / "n-america" / "NA_20200330_simpl1m.gpkg",
        "layer": "NA_20200330_simpl1m",
    },
    "oceania": {
        "path": SHAPE_ROOT / "oceania" / "OC_20200330_simpl1m.gpkg",
        "layer": "OC_20200330_simpl1m",
    },
    "s-america": {
        "path": SHAPE_ROOT / "s-america" / "SA_20200406_simpl1m.gpkg",
        "layer": "SA_20200406_simpl1m",
    },
}


# Column order is chosen only for visualization.
SIGNATURE_GROUPS = [
    (
        "Flow distribution",
        ["Qm", "q05", "q70", "q95", "mFDC"],
    ),
    (
        "Dynamics",
        ["DPar", "CV", "Flash"],
    ),
    (
        "Persistence",
        ["PD", "RLD", "DLD"],
    ),
    (
        "Regime",
        ["BFI", "RC", "EQP", "HPC"],
    ),
]

SIGNATURES = [
    signature
    for _, members in SIGNATURE_GROUPS
    for signature in members
]


def canonical_id(values):
    """Convert numeric or textual IDs to canonical integer-like strings."""
    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    result = pd.Series(
        pd.NA,
        index=values.index,
        dtype="string",
    )

    valid = numeric.notna()

    result.loc[valid] = (
        numeric.loc[valid]
        .round()
        .astype("Int64")
        .astype("string")
    )

    return result


def cluster_palette():
    """Return a stable categorical palette for 15 display clusters."""
    cmap = plt.get_cmap("tab20")

    indices = [
        0, 2, 4, 6, 8,
        10, 12, 14, 16, 18,
        1, 3, 5, 7, 9,
    ]

    return {
        cluster: cmap(index)
        for cluster, index in zip(
            range(1, 16),
            indices,
        )
    }


COLORS = cluster_palette()


# =============================================================================
# Assignments
# =============================================================================

assign = pd.read_csv(
    ASSIGN_PATH
)

assign["subid_key"] = canonical_id(
    assign["subid"]
)

assign["station_id"] = canonical_id(
    assign["station_id"]
)


# =============================================================================
# Hydrological signatures
# =============================================================================

feature_parts = []

for continent in SOURCES:

    path = (
        FEATURE_ROOT
        / f"station_features_{continent}.parquet"
    )

    frame = pd.read_parquet(
        path,
        columns=[
            "station_id",
            "subid",
            *SIGNATURES,
        ],
    )

    frame["continent"] = continent

    frame["station_id"] = canonical_id(
        frame["station_id"]
    )

    frame["subid_key"] = canonical_id(
        frame["subid"]
    )

    feature_parts.append(
        frame
    )


features = pd.concat(
    feature_parts,
    ignore_index=True,
)

station_data = assign.merge(
    features[
        [
            "continent",
            "station_id",
            "subid_key",
            *SIGNATURES,
        ]
    ],
    on=[
        "continent",
        "station_id",
        "subid_key",
    ],
    how="left",
    validate="one_to_one",
)


print("=" * 110)
print("STATION / SIGNATURE CHECK")
print("=" * 110)
print("Assignments :", f"{len(assign):,}")
print("Joined rows :", f"{len(station_data):,}")


# =============================================================================
# Reproduce signature preprocessing
# =============================================================================

X = (
    station_data[
        SIGNATURES
    ]
    .apply(
        pd.to_numeric,
        errors="coerce",
    )
)

global_medians = X.median(
    axis=0,
    skipna=True,
)

X_imputed = X.fillna(
    global_medians
)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_imputed
)

scaled = pd.DataFrame(
    X_scaled,
    columns=SIGNATURES,
    index=station_data.index,
)

scaled["original_cluster"] = (
    station_data[
        "hydro_cluster"
    ].astype(int).to_numpy()
)


# =============================================================================
# Hydrological ordering of existing clusters
# =============================================================================

profiles = (
    scaled.groupby(
        "original_cluster",
        observed=True,
    )[SIGNATURES]
    .median()
    .sort_index()
)

original_ids = profiles.index.to_numpy(
    dtype=int
)

profile_matrix = profiles.to_numpy(
    dtype=float
)

Z = linkage(
    profile_matrix,
    method="ward",
    metric="euclidean",
    optimal_ordering=True,
)

leaf_positions = leaves_list(
    Z
)

ordered_original_ids = (
    original_ids[
        leaf_positions
    ]
    .tolist()
)

# Hierarchical leaf orientation is arbitrary.
# Reverse the complete order when this gives a lower-Qm profile first.
first_qm = profiles.loc[
    ordered_original_ids[0],
    "Qm",
]

last_qm = profiles.loc[
    ordered_original_ids[-1],
    "Qm",
]

if first_qm > last_qm:
    ordered_original_ids = list(
        reversed(
            ordered_original_ids
        )
    )


cluster_mapping = pd.DataFrame(
    {
        "original_hydro_cluster": (
            ordered_original_ids
        ),
        "display_cluster": (
            np.arange(
                1,
                16,
            )
        ),
    }
)

cluster_mapping.to_csv(
    OUT
    / "Fig01_cluster_relabeling_original_to_display.csv",
    index=False,
)

mapping_dict = dict(
    zip(
        cluster_mapping[
            "original_hydro_cluster"
        ],
        cluster_mapping[
            "display_cluster"
        ],
    )
)

assign["display_cluster"] = (
    assign[
        "hydro_cluster"
    ]
    .astype(int)
    .map(
        mapping_dict
    )
)

station_data["display_cluster"] = (
    station_data[
        "hydro_cluster"
    ]
    .astype(int)
    .map(
        mapping_dict
    )
)


print()
print("=" * 110)
print("HYDROLOGICAL CLUSTER RELABELING")
print("=" * 110)

print(
    cluster_mapping.to_string(
        index=False
    )
)


# =============================================================================
# Reordered heatmap
# =============================================================================

heatmap_original = profiles.copy()

heatmap_original["display_cluster"] = (
    heatmap_original.index
    .map(
        mapping_dict
    )
)

heatmap = (
    heatmap_original
    .set_index(
        "display_cluster"
    )[SIGNATURES]
    .sort_index()
)

heatmap.to_csv(
    OUT
    / "Fig01_cluster_median_standardized_signatures_v3.csv"
)


# =============================================================================
# Geographic data
# =============================================================================

background_parts = []
cluster_parts = []
join_records = []

for continent, source in SOURCES.items():

    gdf = gpd.read_file(
        source["path"],
        layer=source["layer"],
    )

    gdf = gdf[
        [
            "SUBIDTXT",
            "geometry",
        ]
    ].copy()

    gdf["subid_key"] = (
        gdf["SUBIDTXT"]
        .astype("string")
        .str.strip()
    )

    gdf["continent"] = continent

    background_parts.append(
        gdf[
            [
                "continent",
                "subid_key",
                "geometry",
            ]
        ]
    )

    subset_assign = assign[
        assign[
            "continent"
        ].eq(
            continent
        )
    ].copy()

    matched = gdf.merge(
        subset_assign[
            [
                "continent",
                "station_id",
                "subid_key",
                "hydro_cluster",
                "display_cluster",
                "split",
                "cv_fold",
            ]
        ],
        on=[
            "continent",
            "subid_key",
        ],
        how="inner",
        validate="one_to_one",
    )

    join_records.append(
        {
            "continent": continent,
            "expected": len(
                subset_assign
            ),
            "matched": len(
                matched
            ),
            "match_fraction": (
                len(matched)
                / len(subset_assign)
            ),
        }
    )

    cluster_parts.append(
        matched
    )


background = gpd.GeoDataFrame(
    pd.concat(
        background_parts,
        ignore_index=True,
    ),
    geometry="geometry",
    crs="EPSG:4326",
)

clustered = gpd.GeoDataFrame(
    pd.concat(
        cluster_parts,
        ignore_index=True,
    ),
    geometry="geometry",
    crs="EPSG:4326",
)


join_summary = pd.DataFrame(
    join_records
)

print()
print("=" * 110)
print("GLOBAL GEOMETRY CHECK")
print("=" * 110)

print(
    join_summary.to_string(
        index=False
    )
)

print()
print(
    "Matched clustered subbasins:",
    f"{len(clustered):,}",
)


# =============================================================================
# Split summary using display labels
# =============================================================================

split_summary = (
    assign.groupby(
        "display_cluster",
        observed=True,
    )
    .agg(
        stations=(
            "station_id",
            "size",
        ),
        train=(
            "split",
            lambda x: int(
                (x == "train").sum()
            ),
        ),
        test=(
            "split",
            lambda x: int(
                (x == "test").sum()
            ),
        ),
    )
    .reset_index()
    .sort_values(
        "display_cluster"
    )
)

split_summary["train_fraction"] = (
    split_summary["train"]
    / split_summary["stations"]
)

split_summary["test_fraction"] = (
    split_summary["test"]
    / split_summary["stations"]
)

split_summary.to_csv(
    OUT
    / "Fig01_cluster_split_summary_v3.csv",
    index=False,
)


# =============================================================================
# Main figure
# =============================================================================

fig = plt.figure(
    figsize=(
        14.5,
        10.5,
    )
)

outer = fig.add_gridspec(
    2,
    1,
    height_ratios=[
        1.12,
        1.0,
    ],
    hspace=0.12,
)

bottom = outer[
    1,
    0,
].subgridspec(
    1,
    4,
    width_ratios=[
        0.42,
        1.55,
        0.78,
        0.42,
    ],
    wspace=0.22,
)


# -----------------------------------------------------------------------------
# Panel a: map
# -----------------------------------------------------------------------------

ax_map = fig.add_subplot(
    outer[
        0,
        0,
    ]
)

background.plot(
    ax=ax_map,
    facecolor="0.972",
    edgecolor="none",
    rasterized=True,
)

for cluster in range(
    1,
    16,
):

    subset = clustered[
        clustered[
            "display_cluster"
        ].eq(
            cluster
        )
    ]

    subset.plot(
        ax=ax_map,
        facecolor=COLORS[
            cluster
        ],
        edgecolor="none",
        rasterized=True,
    )


ax_map.set_xlim(
    -180,
    180,
)

ax_map.set_ylim(
    -60,
    88,
)

ax_map.set_aspect(
    "equal",
    adjustable="box",
)

ax_map.set_axis_off()

ax_map.set_title(
    "(a) Hydrological clusters of gauged WW-HYPE subbasins",
    fontsize=13,
    pad=4,
)


legend_handles = [
    mpatches.Patch(
        facecolor=COLORS[c],
        edgecolor="none",
        label=str(c),
    )
    for c in range(
        1,
        16,
    )
]

ax_map.legend(
    handles=legend_handles,
    title="Hydrological cluster",
    ncol=15,
    loc="lower center",
    bbox_to_anchor=(
        0.5,
        -0.043,
    ),
    frameon=False,
    fontsize=7.5,
    title_fontsize=8.5,
    columnspacing=0.8,
    handlelength=1.1,
)


# -----------------------------------------------------------------------------
# Panel b: standardized signature profiles
# -----------------------------------------------------------------------------

ax_heat = fig.add_subplot(
    bottom[
        0,
        1,
    ]
)

matrix = heatmap.to_numpy(
    dtype=float
)

display_limit = 2.5

norm = TwoSlopeNorm(
    vmin=-display_limit,
    vcenter=0.0,
    vmax=display_limit,
)

image = ax_heat.imshow(
    np.clip(
        matrix,
        -display_limit,
        display_limit,
    ),
    aspect="equal",
    interpolation="nearest",
    cmap="RdBu_r",
    norm=norm,
)


ax_heat.set_xticks(
    np.arange(
        len(SIGNATURES)
    )
)

ax_heat.set_xticklabels(
    SIGNATURES,
    rotation=45,
    ha="right",
    rotation_mode="anchor",
    fontsize=9.2,
)

ax_heat.set_yticks(
    np.arange(
        15
    )
)

ax_heat.set_yticklabels(
    np.arange(
        1,
        16,
    ),
    fontsize=9.2,
)

ax_heat.set_ylabel(
    "Hydrological cluster",
    fontsize=9.5,
)

ax_heat.set_xlabel(
    "Hydrological signature",
    fontsize=9.5,
)

ax_heat.set_title(
    "(b) Median standardized hydrological signatures",
    fontsize=12,
    pad=28,
)


# Cell grid
ax_heat.set_xticks(
    np.arange(
        -0.5,
        len(SIGNATURES),
        1,
    ),
    minor=True,
)

ax_heat.set_yticks(
    np.arange(
        -0.5,
        15,
        1,
    ),
    minor=True,
)

ax_heat.grid(
    which="minor",
    linewidth=0.35,
    color="white",
    alpha=0.65,
)

ax_heat.tick_params(
    which="minor",
    bottom=False,
    left=False,
)


# Signature-family separators and labels
start = 0

for group_index, (
    group_name,
    members,
) in enumerate(
    SIGNATURE_GROUPS
):

    end = (
        start
        + len(members)
    )

    center = (
        start
        + end
        - 1
    ) / 2

    ax_heat.text(
        center,
        -0.93,
        group_name,
        ha="center",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        clip_on=False,
    )

    if group_index > 0:
        ax_heat.axvline(
            start - 0.5,
            color="0.20",
            linewidth=1.25,
        )

    start = end


cbar = fig.colorbar(
    image,
    ax=ax_heat,
    fraction=0.025,
    pad=0.015,
    extend="both",
)

cbar.set_label(
    "Median z score",
    fontsize=8.5,
)

cbar.ax.tick_params(
    labelsize=8,
)


# -----------------------------------------------------------------------------
# Panel c: split
# -----------------------------------------------------------------------------

ax_split = fig.add_subplot(
    bottom[
        0,
        2,
    ]
)

table = split_summary.reset_index(
    drop=True
)

y = np.arange(
    len(table)
)

train_fraction = table[
    "train_fraction"
].to_numpy()

test_fraction = table[
    "test_fraction"
].to_numpy()


ax_split.barh(
    y,
    train_fraction,
    height=0.64,
    color="0.75",
    label="Training",
)

ax_split.barh(
    y,
    test_fraction,
    left=train_fraction,
    height=0.64,
    color="0.20",
    label="Outer test",
)

ax_split.axvline(
    0.8,
    color="0.35",
    linestyle="--",
    linewidth=0.9,
)


for i, row in table.iterrows():

    ax_split.text(
        1.018,
        i,
        (
            f"{100 * row['test_fraction']:.1f}%"
            f"  (n={int(row['stations']):,})"
        ),
        va="center",
        ha="left",
        fontsize=7.1,
    )


ax_split.set_xlim(
    0,
    1.42,
)

ax_split.set_ylim(
    -0.65,
    len(table) - 0.35,
)

ax_split.set_yticks(
    y,
)

ax_split.set_yticklabels(
    table[
        "display_cluster"
    ].astype(str),
    fontsize=8,
)

ax_split.invert_yaxis()

ax_split.set_xticks(
    [
        0.0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    ]
)

ax_split.set_xticklabels(
    [
        "0",
        "20",
        "40",
        "60",
        "80",
        "100%",
    ],
    fontsize=8,
)

ax_split.set_xlabel(
    "Fraction of stations",
    fontsize=9,
)

ax_split.set_ylabel(
    "Hydrological cluster",
    fontsize=9,
)

ax_split.set_title(
    "(c) Cluster-stratified spatial split",
    fontsize=11.5,
    pad=7,
)

ax_split.grid(
    axis="x",
    alpha=0.18,
)

ax_split.legend(
    loc="lower center",
    bbox_to_anchor=(
        0.45,
        -0.17,
    ),
    ncol=2,
    frameon=False,
    fontsize=8,
)


fig.subplots_adjust(
    top=0.985,
    bottom=0.075,
    left=0.035,
    right=0.985,
)


for suffix in [
    "png",
    "pdf",
]:

    output = (
        OUT
        / (
            "Fig01_hydrological_regionalization_"
            f"spatial_split_FINAL.{suffix}"
        )
    )

    fig.savefig(
        output,
        dpi=(
            600
            if suffix == "png"
            else None
        ),
        bbox_inches="tight",
    )


plt.close(
    fig
)


print()
print("=" * 110)
print("FINAL CLUSTER MAPPING")
print("=" * 110)

print(
    cluster_mapping.to_string(
        index=False
    )
)

print()
print("=" * 110)
print("OUTPUT")
print("=" * 110)

for path in sorted(
    OUT.glob(
        "Fig01*FINAL*"
    )
):
    print(path)

print(
    OUT
    / "Fig01_cluster_relabeling_original_to_display.csv"
)
