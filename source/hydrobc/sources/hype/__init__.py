"""WW-HYPE input adapter."""

from hydrobc.sources.hype.geodata import HypeGeoData, read_geodata
from hydrobc.sources.hype.merged_output import (
    HypeMergedBlock,
    HypeMergedFileInfo,
    inspect_hype_merged_file,
    read_hype_merged_blocks,
    validate_merged_forecast_blocks,
)
from hydrobc.sources.hype.qobs import (
    HypeQObsFileInfo,
    inspect_hype_qobs_file,
    iter_hype_qobs_chunks,
    read_hype_qobs_matrix,
)
from hydrobc.sources.hype.time_series import (
    HypeTimeFileInfo,
    HypeTimeMetadata,
    inspect_hype_time_file,
    iter_hype_time_chunks,
    read_hype_time_matrix,
    validate_hype_time_file,
)

__all__ = [
    "HypeMergedBlock",
    "HypeMergedFileInfo",
    "HypeGeoData",
    "HypeQObsFileInfo",
    "HypeTimeFileInfo",
    "HypeTimeMetadata",
    "inspect_hype_merged_file",
    "inspect_hype_qobs_file",
    "inspect_hype_time_file",
    "iter_hype_qobs_chunks",
    "iter_hype_time_chunks",
    "read_geodata",
    "read_hype_merged_blocks",
    "read_hype_qobs_matrix",
    "read_hype_time_matrix",
    "validate_hype_time_file",
    "validate_merged_forecast_blocks",
]
