"""Candidate tables, per-width S/N normalisation and friends-of-friends clustering."""

from __future__ import annotations

from .cluster import cluster_candidates, cluster_labels
from .snr import boxcar_snr, boxcar_sums, running_median_detrend, white_noise_snr
from .table import CANDIDATE_DTYPE, CLUSTER_DTYPE, empty_candidates, empty_clusters

__all__ = [
    "CANDIDATE_DTYPE",
    "CLUSTER_DTYPE",
    "boxcar_snr",
    "boxcar_sums",
    "cluster_candidates",
    "cluster_labels",
    "empty_candidates",
    "empty_clusters",
    "running_median_detrend",
    "white_noise_snr",
]
