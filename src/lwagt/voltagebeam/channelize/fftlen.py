"""FFT lengths for channelising voltage beams.

The channel count that balances intra-channel dispersion smearing against the sampling time of a
channelised beam with bandwidth ``B`` at the lowest frequency ``f_lo`` and dispersion measure DM is

.. math:: N = \\sqrt{8.3\\,\\mathrm{DM}\\,B_\\mathrm{MHz}^2\\,f_\\mathrm{lo,GHz}^{-3}}

(the smearing ``8.3 us DM (B/N) f^-3`` equals the sampling time ``N / B``). FFT libraries are fast
only for lengths with small prime factors: a length such as 26768 = 2^4 7 239 or 60608 = 2^6 947 is
3-10x slower than a nearby 2,3,5,7-smooth length, so :func:`smooth_fft_length` rounds up.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["is_smooth", "nchan_for_dm", "smooth_fft_length"]


def is_smooth(n: int, primes: Sequence[int] = (2, 3, 5, 7)) -> bool:
    """True if ``n`` has no prime factor outside ``primes``."""
    if n < 1:
        return False
    for p in primes:
        while n % p == 0:
            n //= p
    return n == 1


def smooth_fft_length(n: int, primes: Sequence[int] = (2, 3, 5, 7), even: bool = True) -> int:
    """Smallest ``primes``-smooth integer >= ``n`` (even if ``even``)."""
    m = max(int(math.ceil(n)), 1)
    while not (is_smooth(m, primes) and (m % 2 == 0 or not even)):
        m += 1
    return m


def nchan_for_dm(dm: float, bw_mhz: float, f_lo_mhz: float, smooth: bool = True) -> int:
    """FFT length matching dispersion smearing and sampling time (see module docstring).

    Parameters
    ----------
    dm
        Target dispersion measure (pc cm^-3).
    bw_mhz
        Channelised bandwidth (MHz), e.g. the complex sample rate of one DRX tuning.
    f_lo_mhz
        Lowest frequency of the band (MHz).
    smooth
        Round up to a 2,3,5,7-smooth even length.
    """
    n = math.sqrt(8.3 * max(dm, 0.0) * bw_mhz**2 * (f_lo_mhz / 1e3) ** -3)
    n = max(int(math.ceil(n)), 2)
    return smooth_fft_length(n) if smooth else n
