"""Topology operations for river networks represented by SUBID -> MAINDOWN."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TopologyDiagnostics:
    """Structural diagnostics for a HYPE river network."""

    n_subbasins: int
    n_terminal_subbasins: int
    n_networks: int
    n_invalid_downstream: int
    n_cycle_nodes: int


class RiverTopology:
    """Directed acyclic river network with one downstream link per subbasin."""

    def __init__(
        self,
        subid: np.ndarray,
        maindown: np.ndarray,
        terminal_codes: tuple[int, ...] = (-9999,),
    ) -> None:
        self.subid = np.asarray(subid, dtype=np.int64)
        self.maindown = np.asarray(maindown, dtype=np.int64)
        self.terminal_codes = frozenset(int(value) for value in terminal_codes)

        if self.subid.ndim != 1 or self.maindown.ndim != 1:
            raise ValueError("subid and maindown must be one-dimensional arrays.")
        if self.subid.size != self.maindown.size:
            raise ValueError("subid and maindown must have the same length.")
        if np.unique(self.subid).size != self.subid.size:
            raise ValueError("SUBID values must be unique.")

        self._index = {int(value): i for i, value in enumerate(self.subid)}
        self.downstream_index = np.full(self.subid.size, -1, dtype=np.int64)
        invalid: list[tuple[int, int]] = []

        for i, downstream in enumerate(self.maindown):
            if int(downstream) in self.terminal_codes:
                continue
            j = self._index.get(int(downstream))
            if j is None:
                invalid.append((int(self.subid[i]), int(downstream)))
            else:
                self.downstream_index[i] = j

        self.invalid_downstream = tuple(invalid)
        if self.invalid_downstream:
            sample = self.invalid_downstream[:10]
            raise ValueError(
                "MAINDOWN references SUBIDs absent from the table. "
                f"First examples: {sample}"
            )

        self.topological_order = self._build_topological_order()
        self.network_id = self._derive_network_ids()

    def _build_topological_order(self) -> np.ndarray:
        """Return an upstream-to-downstream topological ordering."""
        indegree = np.zeros(self.subid.size, dtype=np.int64)
        for downstream_index in self.downstream_index:
            if downstream_index >= 0:
                indegree[downstream_index] += 1

        queue = deque(np.flatnonzero(indegree == 0).tolist())
        order: list[int] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            downstream = self.downstream_index[node]
            if downstream >= 0:
                indegree[downstream] -= 1
                if indegree[downstream] == 0:
                    queue.append(int(downstream))

        if len(order) != self.subid.size:
            cycle_nodes = self.subid[indegree > 0]
            raise ValueError(
                "The SUBID/MAINDOWN graph contains at least one directed cycle. "
                f"Example cycle-affected SUBIDs: {cycle_nodes[:10].tolist()}"
            )

        return np.asarray(order, dtype=np.int64)

    def _derive_network_ids(self) -> np.ndarray:
        """Assign each SUBID the terminal outlet SUBID of its connected network."""
        network_id = np.full(self.subid.size, -1, dtype=np.int64)
        for node in self.topological_order[::-1]:
            downstream = self.downstream_index[node]
            if downstream < 0:
                network_id[node] = self.subid[node]
            else:
                network_id[node] = network_id[downstream]
        if (network_id < 0).any():
            raise RuntimeError("Failed to derive network IDs for all subbasins.")
        return network_id

    def accumulate(self, values: np.ndarray) -> np.ndarray:
        """Accumulate additive local quantities from upstream to downstream.

        Parameters
        ----------
        values
            Array with first dimension equal to number of subbasins. Additional
            dimensions are propagated unchanged. NaNs are treated as additive zeros;
            use ``weighted_mean`` when missing values require an explicit denominator.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.shape[0] != self.subid.size:
            raise ValueError("First dimension of values must match number of SUBIDs.")

        result = np.nan_to_num(values, nan=0.0).copy()
        for node in self.topological_order:
            downstream = self.downstream_index[node]
            if downstream >= 0:
                result[downstream] += result[node]
        return result

    def weighted_mean(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Compute upstream area-weighted means while respecting missing values."""
        values = np.asarray(values, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        if values.shape[0] != self.subid.size:
            raise ValueError("First dimension of values must match number of SUBIDs.")
        if weights.shape != (self.subid.size,):
            raise ValueError("weights must be one-dimensional with one value per SUBID.")

        expand = (slice(None),) + (None,) * (values.ndim - 1)
        weight_view = weights[expand]
        valid = np.isfinite(values)
        numerator = self.accumulate(np.where(valid, values * weight_view, 0.0))
        denominator = self.accumulate(np.where(valid, weight_view, 0.0))
        return np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan, dtype=np.float64),
            where=denominator > 0,
        )

    def diagnostics(self) -> TopologyDiagnostics:
        terminal = self.downstream_index < 0
        return TopologyDiagnostics(
            n_subbasins=self.subid.size,
            n_terminal_subbasins=int(terminal.sum()),
            n_networks=int(np.unique(self.network_id).size),
            n_invalid_downstream=len(self.invalid_downstream),
            n_cycle_nodes=0,
        )

    @classmethod
    def from_geodata(
        cls,
        table: pd.DataFrame,
        terminal_codes: tuple[int, ...] = (-9999,),
    ) -> "RiverTopology":
        """Construct topology from a parsed GeoData table."""
        return cls(
            subid=table["SUBID"].to_numpy(dtype=np.int64),
            maindown=table["MAINDOWN"].to_numpy(dtype=np.int64),
            terminal_codes=terminal_codes,
        )
