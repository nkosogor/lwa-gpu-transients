"""Physical and instrument constants.

Only physics constants and fixed properties of the OVRO-LWA signal chain live here. Anything that
depends on a site installation (paths, hosts, calibration tables) belongs in a site configuration
file (see ``configs/example.yaml``).
"""

from __future__ import annotations

#: Dispersion constant (s MHz^2 pc^-1 cm^3): delay = K_DM * DM * f^-2 with f in MHz.
K_DM: float = 4148.808

#: Intra-channel smearing constant of the DDplan convention:
#: t_chan = 8.3 us * DM * df_MHz * f_GHz^-3 (exact value would be 2 * K_DM * 1e-9 = 8.2976e-6).
SMEAR_DDPLAN: float = 8.3e-6

#: OVRO-LWA F-engine: 196 MHz sampling, 8192 coarse channels (coarse channel width in MHz).
LWA_COARSE_BW_MHZ: float = 196.0 / 8192

#: Frequency (MHz) of fine bin 0 of the global fine-channel grid used by the up-channelised
#: (32 fine channels per coarse channel) beam products. Fine bin g sits at
#: ``LWA_FINE_F0_MHZ + g * LWA_COARSE_BW_MHZ / nfine``.
LWA_FINE_F0_MHZ: float = 50.148436

#: Default number of fine channels per coarse channel in the up-channelised beam products.
LWA_NFINE_DEFAULT: int = 32
