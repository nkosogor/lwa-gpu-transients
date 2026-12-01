"""lwagt: GPU-accelerated single-pulse / fast-transient searches for the OVRO-LWA.

Subpackages
-----------
core
    Shared components: dedispersion engine (GPU + NumPy reference), RFI excision, candidate
    statistics and clustering, data I/O and plotting.
timemachine
    Raw TBF voltage dumps: beamforming, all-sky beam grids, imaging and localisation (planned).
voltagebeam
    Real-time voltage-beam products: channelisation and single-pulse search (planned).
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
