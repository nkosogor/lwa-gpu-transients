"""Array geometry: directions, geometric delays and (optional) sky coordinates.

Conventions: antenna positions are local East-North-Up (ENU) offsets in metres (``(nstand, 3)``),
supplied by the user (no site data ship with the package). A direction is an ENU unit vector
``s = (l, m, n)`` with ``l`` east, ``m`` north and ``n = sin(elevation)``.

Geometric delay of stand ``i`` towards ``s`` (as used for the beam weights):
``d_i = r_i . (s - z) / c`` with ``z`` the zenith; the delay applied is ``max_i(d_i) - d_i`` (non-negative).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "C_LIGHT",
    "StationLocation",
    "azel_to_enu",
    "enu_to_azel",
    "enu_to_radec",
    "geometric_delays",
    "lm_to_enu",
    "radec_to_enu",
]

#: Speed of light (m/s).
C_LIGHT = 299792458.0


def azel_to_enu(az: ArrayLike, el: ArrayLike) -> NDArray[np.float64]:
    """ENU unit vectors (N, 3) of azimuth (from north through east) and elevation, radians."""
    az = np.atleast_1d(np.asarray(az, np.float64))
    el = np.atleast_1d(np.asarray(el, np.float64))
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)


def enu_to_azel(s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Azimuth and elevation (radians) of ENU unit vectors (N, 3)."""
    s = np.atleast_2d(np.asarray(s, np.float64))
    return np.arctan2(s[:, 0], s[:, 1]) % (2 * np.pi), np.arcsin(np.clip(s[:, 2], -1, 1))


def lm_to_enu(l: ArrayLike, m: ArrayLike) -> NDArray[np.float64]:
    """ENU unit vectors (N, 3) of direction cosines (``l`` east, ``m`` north; ``l^2 + m^2 <= 1``)."""
    l = np.atleast_1d(np.asarray(l, np.float64))
    m = np.atleast_1d(np.asarray(m, np.float64))
    n = np.sqrt(np.clip(1.0 - l**2 - m**2, 0.0, 1.0))
    return np.stack([l, m, n], -1)


def geometric_delays(enu: ArrayLike, directions: ArrayLike) -> NDArray[np.float64]:
    """Non-negative geometric delays (s), shape (ndir, nstand).

    Parameters
    ----------
    enu
        (nstand, 3) antenna positions (m, ENU).
    directions
        (ndir, 3) ENU unit vectors.
    """
    r = np.asarray(enu, np.float64)
    s = np.atleast_2d(np.asarray(directions, np.float64))
    d = (s - np.array([0.0, 0.0, 1.0])) @ r.T / C_LIGHT  # (ndir, nstand)
    return d.max(axis=1, keepdims=True) - d


class StationLocation:
    """Geodetic location of the array reference point (for sky-coordinate conversions; needs astropy).

    Parameters
    ----------
    lat_deg, lon_deg, height_m
        Geodetic latitude, longitude (east positive) and height.
    """

    def __init__(self, lat_deg: float, lon_deg: float, height_m: float = 0.0) -> None:
        self.lat_deg, self.lon_deg, self.height_m = float(lat_deg), float(lon_deg), float(height_m)

    @classmethod
    def from_itrf(cls, xyz: ArrayLike) -> StationLocation:
        """From an ITRF (geocentric) position (m)."""
        import astropy.units as u
        from astropy.coordinates import EarthLocation

        loc = EarthLocation.from_geocentric(*np.asarray(xyz, np.float64), unit=u.m)
        return cls(loc.lat.deg, loc.lon.deg, loc.height.to(u.m).value)

    def earth_location(self) -> Any:
        import astropy.units as u
        from astropy.coordinates import EarthLocation

        return EarthLocation.from_geodetic(self.lon_deg * u.deg, self.lat_deg * u.deg, self.height_m * u.m)


def radec_to_enu(
    ra_deg: ArrayLike, dec_deg: ArrayLike, t_unix: float, location: StationLocation
) -> NDArray[np.float64]:
    """ICRS (degrees) -> topocentric ENU unit vectors (N, 3) at ``t_unix`` (needs astropy)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    sc = SkyCoord(np.atleast_1d(ra_deg) * u.deg, np.atleast_1d(dec_deg) * u.deg, frame="icrs")
    aa = sc.transform_to(AltAz(obstime=Time(t_unix, format="unix", scale="utc"), location=location.earth_location()))
    return azel_to_enu(aa.az.rad, aa.alt.rad)


def enu_to_radec(
    s: ArrayLike, t_unix: float, location: StationLocation, frame: Optional[str] = "icrs"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """ENU unit vectors -> (RA, Dec) in degrees at ``t_unix`` (needs astropy)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    az, el = enu_to_azel(s)
    aa = SkyCoord(
        az=az * u.rad, alt=el * u.rad,
        frame=AltAz(obstime=Time(t_unix, format="unix", scale="utc"), location=location.earth_location()),
    )  # fmt: skip
    ic = aa.transform_to(frame)
    return ic.ra.deg, ic.dec.deg
