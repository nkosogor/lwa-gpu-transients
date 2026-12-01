"""PSRFITS search-mode files: reader, 8-bit writer and conversion to the core raw format.

Layout (PSRFITS definition, search mode): a primary header (no data) and a ``SUBINT`` binary table with
one row per sub-integration of ``NSBLK`` spectra. Columns used: ``TSUBINT``, ``OFFS_SUB``,
``DAT_FREQ`` (MHz), ``DAT_WTS``, ``DAT_OFFS``, ``DAT_SCL`` and ``DATA`` of dimension
``(NBIN=1, NCHAN, NPOL, NSBLK)`` (fastest first), i.e. a (nsblk, npol, nchan) array per row. Physical
values are ``(code - ZERO_OFF) * DAT_SCL + DAT_OFFS`` per channel and polarisation.

Supported: ``NBITS = 8``; ``NPOL = 1`` (total intensity) or ``NPOL >= 2`` (the first two
polarisations are summed: AA + BB).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from ...core.io.raw import RawWriter
from .fits import BLOCK, header_bytes, read_header

log = logging.getLogger(__name__)

__all__ = ["PsrfitsFile", "PsrfitsWriter", "psrfits_to_raw", "quantise_8bit"]

_TSIZE = {"L": 1, "X": 1, "B": 1, "I": 2, "J": 4, "K": 8, "A": 1, "E": 4, "D": 8, "C": 8, "M": 16}
_TDTYPE = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}


def _tform(s: str) -> tuple[int, str]:
    s = s.strip()
    i = 0
    while i < len(s) and s[i].isdigit():
        i += 1
    return (int(s[:i]) if i else 1), s[i]


@dataclass
class PsrfitsFile:
    """A PSRFITS search-mode file opened read-only.

    Attributes
    ----------
    primary, subint
        Parsed primary and ``SUBINT`` headers.
    data_offset
        Byte offset of the first table row.
    columns
        ``{name: (byte offset in the row, repeat count, type code)}``.
    """

    path: Path
    primary: dict[str, Any]
    subint: dict[str, Any]
    data_offset: int
    columns: dict[str, tuple[int, int, str]]
    _fd: int = field(default=-1, repr=False)

    @classmethod
    def open(cls, path: Union[str, os.PathLike]) -> PsrfitsFile:
        """Open ``path`` read-only and locate the ``SUBINT`` table."""
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            primary, pos = read_header(fd, 0)
            pos += _data_size(primary)
            while pos < size:
                h, dpos = read_header(fd, pos)
                if str(h.get("EXTNAME", "")).strip() == "SUBINT":
                    cols, o = {}, 0
                    for i in range(1, int(h["TFIELDS"]) + 1):
                        n, t = _tform(h[f"TFORM{i}"])
                        cols[str(h[f"TTYPE{i}"]).strip()] = (o, n, t)
                        o += n * _TSIZE[t]
                    if o != int(h["NAXIS1"]):
                        raise ValueError(f"{path}: SUBINT columns ({o} bytes) do not match NAXIS1")
                    if dpos + _data_size(h) > size + BLOCK:
                        raise ValueError(f"{path}: SUBINT table extends past the end of the file")
                    return cls(Path(path), primary, h, dpos, cols, fd)
                pos = dpos + _data_size(h)
            raise ValueError(f"{path}: no SUBINT table")
        except Exception:
            os.close(fd)
            raise

    # ------------------------------------------------------------------ properties
    @property
    def nchan(self) -> int:
        return int(self.subint["NCHAN"])

    @property
    def npol(self) -> int:
        return int(self.subint.get("NPOL", 1))

    @property
    def nsblk(self) -> int:
        return int(self.subint["NSBLK"])

    @property
    def nrows(self) -> int:
        return int(self.subint["NAXIS2"])

    @property
    def tbin(self) -> float:
        """Sampling time (s)."""
        return float(self.subint["TBIN"])

    @property
    def row_bytes(self) -> int:
        return int(self.subint["NAXIS1"])

    @property
    def start_mjd(self) -> float:
        """MJD of the first sample (``STT_IMJD + (STT_SMJD + STT_OFFS) / 86400``)."""
        p = self.primary
        return float(p.get("STT_IMJD", 0)) + (float(p.get("STT_SMJD", 0)) + float(p.get("STT_OFFS", 0.0))) / 86400.0

    # ------------------------------------------------------------------ rows
    def read_row(self, i: int) -> dict[str, Any]:
        """Row ``i``: ``freq`` (MHz), ``wts``, ``offs``, ``scl`` (npol, nchan), ``data`` (nsblk, npol, nchan) uint8,
        ``offs_sub``, ``tsubint``."""
        if int(self.subint.get("NBITS", 8)) != 8:
            raise NotImplementedError("only 8-bit PSRFITS data are supported")
        b = os.pread(self._fd, self.row_bytes, self.data_offset + i * self.row_bytes)
        if len(b) < self.row_bytes:
            raise OSError(f"{self.path}: short read of row {i}")

        def col(name: str, default: Optional[float] = None) -> Any:
            if name not in self.columns:
                return default
            o, n, t = self.columns[name]
            return np.frombuffer(b, dtype=_TDTYPE[t], count=n, offset=o)

        nchan, npol, nsblk = self.nchan, self.npol, self.nsblk
        offs = col("DAT_OFFS")
        scl = col("DAT_SCL")
        return dict(
            freq=np.asarray(col("DAT_FREQ"), np.float64),
            wts=np.asarray(col("DAT_WTS"), np.float32) if "DAT_WTS" in self.columns else np.ones(nchan, np.float32),
            offs=np.asarray(offs, np.float32).reshape(npol, nchan) if offs is not None else np.zeros((npol, nchan), np.float32),
            scl=np.asarray(scl, np.float32).reshape(npol, nchan) if scl is not None else np.ones((npol, nchan), np.float32),
            data=np.asarray(col("DATA")).reshape(nsblk, npol, nchan),
            offs_sub=float(col("OFFS_SUB", 0.0)[0]) if "OFFS_SUB" in self.columns else 0.0,
            tsubint=float(col("TSUBINT", 0.0)[0]) if "TSUBINT" in self.columns else nsblk * self.tbin,
        )  # fmt: skip

    def dequantise(self, row: dict[str, Any], xp: Any = np) -> Any:
        """Total intensity (nsblk, nchan) float32 of a row (on the device of ``xp``)."""
        zero = float(self.subint.get("ZERO_OFF", 0.0) or 0.0)
        d = xp.asarray(row["data"]).astype(xp.float32)
        scl, offs = xp.asarray(row["scl"]), xp.asarray(row["offs"])
        x = (d[:, 0] - zero) * scl[0] + offs[0]
        if self.npol >= 2:
            x = x + (d[:, 1] - zero) * scl[1] + offs[1]
        return x

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> PsrfitsFile:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _data_size(h: dict[str, Any]) -> int:
    n = int(h.get("NAXIS", 0))
    if n == 0:
        return 0
    size = abs(int(h.get("BITPIX", 8))) // 8
    for i in range(1, n + 1):
        size *= int(h[f"NAXIS{i}"])
    pcount, gcount = int(h.get("PCOUNT", 0)), int(h.get("GCOUNT", 1))
    if size < 0 or pcount < 0 or gcount < 0:
        raise ValueError("invalid FITS header: negative data size")
    size = (size + pcount) * gcount
    return size + (-size) % BLOCK


def quantise_8bit(spec: Any) -> tuple[Any, Any, Any]:
    """Per-channel min/max 8-bit quantisation of a sub-integration.

    Parameters
    ----------
    spec
        (nsblk, nchan) float array (NumPy or CuPy).

    Returns
    -------
    (codes, offs, scl)
        uint8 codes, ``DAT_OFFS`` (channel minimum) and ``DAT_SCL`` (step) so that
        ``codes * scl + offs`` approximates ``spec`` within half a step.
    """
    xp = np if isinstance(spec, np.ndarray) else __import__("cupy")
    vmin = spec.min(0)
    vmax = spec.max(0)
    ok = vmax > vmin
    scl = xp.where(ok, (vmax - vmin) / 255.0, 1.0).astype(xp.float32)
    codes = xp.where(ok[None, :], xp.clip(xp.rint((spec - vmin[None, :]) / scl[None, :]), 0, 255), 0)
    return codes.astype(xp.uint8), vmin.astype(xp.float32), scl


def _sexagesimal(v: float, hours: bool) -> str:
    x = v / 15.0 if hours else v
    sign = "-" if x < 0 else ""
    x = abs(x)
    d = int(x)
    m = int((x - d) * 60)
    s = (x - d - m / 60.0) * 3600.0
    return f"{sign}{d:02d}:{m:02d}:{s:07.4f}"


def _mjd_parts(unix: float) -> tuple[int, int, float]:
    mjd = 40587.0 + unix / 86400.0
    imjd = int(np.floor(mjd))
    sec = unix - (imjd - 40587) * 86400.0
    smjd = int(np.floor(sec))
    return imjd, smjd, sec - smjd


def _utc(unix: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(unix))


class PsrfitsWriter:
    """Stream an 8-bit, total-intensity PSRFITS search-mode file.

    Parameters
    ----------
    path
        Output file.
    freqs_mhz
        Channel centre frequencies (MHz) in storage order (ascending for a positive ``CHAN_BW``).
    nsblk
        Spectra per sub-integration.
    tbin
        Sampling time (s).
    start_unix
        Time of the first sample (Unix seconds, UTC).
    ra_deg, dec_deg
        Pointing (J2000, degrees).
    source, telescope, backend
        Header strings.
    ant_xyz
        Optional ITRF position of the station (m).
    nrows
        Expected number of rows (the header is rewritten with the actual count on :meth:`close`).
    """

    COLUMNS = (
        ("TSUBINT", "1D", "s"), ("OFFS_SUB", "1D", "s"), ("LST_SUB", "1D", "s"), ("RA_SUB", "1D", "deg"),
        ("DEC_SUB", "1D", "deg"), ("GLON_SUB", "1D", "deg"), ("GLAT_SUB", "1D", "deg"), ("FD_ANG", "1E", "deg"),
        ("POS_ANG", "1E", "deg"), ("PAR_ANG", "1E", "deg"), ("TEL_AZ", "1E", "deg"), ("TEL_ZEN", "1E", "deg"),
    )  # fmt: skip

    def __init__(
        self,
        path: Union[str, os.PathLike],
        freqs_mhz: ArrayLike,
        nsblk: int,
        tbin: float,
        start_unix: float,
        ra_deg: float = 0.0,
        dec_deg: float = 0.0,
        source: str = "unknown",
        telescope: str = "OVRO-LWA",
        backend: str = "DRX",
        ant_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        nrows: int = 0,
    ) -> None:
        self.freqs = np.asarray(freqs_mhz, np.float64)
        self.nchan, self.nsblk, self.tbin = len(self.freqs), int(nsblk), float(tbin)
        self.ra, self.dec = float(ra_deg), float(dec_deg)
        chan_bw = float(np.median(np.diff(self.freqs))) if self.nchan > 1 else 0.0
        imjd, smjd, offs = _mjd_parts(start_unix)
        ra_s, dec_s = _sexagesimal(self.ra, True), _sexagesimal(self.dec, False)
        self._primary = header_bytes(
            [
                ("SIMPLE", True, "file conforms to the FITS standard"), ("BITPIX", 8, ""), ("NAXIS", 0, ""),
                ("EXTEND", True, "FITS dataset may contain extensions"), ("HDRVER", "6.1", "header version"),
                ("FITSTYPE", "PSRFITS", "FITS definition for pulsar data files"),
                ("DATE", _utc(time.time()), "file creation date (UTC)"), ("OBSERVER", "lwagt", ""),
                ("PROJID", "", ""), ("TELESCOP", telescope, ""),
                ("ANT_X", float(ant_xyz[0]), "[m] ITRF X"), ("ANT_Y", float(ant_xyz[1]), "[m] ITRF Y"),
                ("ANT_Z", float(ant_xyz[2]), "[m] ITRF Z"), ("FRONTEND", telescope, ""), ("NRCVR", 2, ""),
                ("FD_POLN", "LIN", ""), ("FD_HAND", 1, ""), ("FD_SANG", 0.0, ""), ("FD_XYPH", 0.0, ""),
                ("BACKEND", backend, ""), ("BECONFIG", "N/A", ""), ("BE_PHASE", 0, ""), ("BE_DCC", 0, ""),
                ("BE_DELAY", 0.0, ""), ("TCYCLE", 0.0, ""), ("OBS_MODE", "SEARCH", ""),
                ("DATE-OBS", _utc(start_unix), "start of observation (UTC)"),
                ("OBSFREQ", float(0.5 * (self.freqs.min() + self.freqs.max())), "[MHz] centre frequency"),
                ("OBSBW", float(chan_bw * self.nchan), "[MHz] bandwidth"), ("OBSNCHAN", self.nchan, ""),
                ("CHAN_DM", 0.0, ""), ("SRC_NAME", source, ""), ("COORD_MD", "J2000", ""), ("EQUINOX", 2000.0, ""),
                ("RA", ra_s, ""), ("DEC", dec_s, ""), ("BMAJ", 0.0, ""), ("BMIN", 0.0, ""), ("BPA", 0.0, ""),
                ("STT_CRD1", ra_s, ""), ("STT_CRD2", dec_s, ""), ("TRK_MODE", "TRACK", ""),
                ("STP_CRD1", ra_s, ""), ("STP_CRD2", dec_s, ""), ("SCANLEN", 0.0, ""), ("FD_MODE", "FA", ""),
                ("FA_REQ", 0.0, ""), ("CAL_MODE", "OFF", ""), ("CAL_FREQ", 0.0, ""), ("CAL_DCYC", 0.0, ""),
                ("CAL_PHS", 0.0, ""), ("STT_IMJD", imjd, "start MJD (UTC days)"),
                ("STT_SMJD", smjd, "[s] start time (sec past UTC 00h)"), ("STT_OFFS", float(offs), "[s] start time offset"),
                ("STT_LST", 0.0, ""),
            ]
        )  # fmt: skip
        self.row_bytes = 7 * 8 + 5 * 4 + self.nchan * (8 + 4 + 4 + 4) + self.nchan * self.nsblk
        self._chan_bw = chan_bw
        self.fh = open(path, "wb")  # noqa: SIM115 - streamed until close()
        self.fh.write(self._primary)
        self._sub_pos = self.fh.tell()
        self.fh.write(self._subint_header(nrows))
        self.data_start = self.fh.tell()
        self.k = 0

    def _subint_header(self, nrows: int) -> bytes:
        cards: list[tuple[str, Any, str]] = [
            ("XTENSION", "BINTABLE", "binary table extension"), ("BITPIX", 8, ""), ("NAXIS", 2, ""),
            ("NAXIS1", self.row_bytes, "bytes per row"), ("NAXIS2", int(nrows), "number of rows"),
            ("PCOUNT", 0, ""), ("GCOUNT", 1, ""), ("TFIELDS", 17, ""), ("EXTNAME", "SUBINT", ""),
        ]  # fmt: skip
        cols = [*self.COLUMNS, ("DAT_FREQ", f"{self.nchan}D", "MHz"), ("DAT_WTS", f"{self.nchan}E", ""),
                ("DAT_OFFS", f"{self.nchan}E", ""), ("DAT_SCL", f"{self.nchan}E", ""),
                ("DATA", f"{self.nchan * self.nsblk}B", "Jy")]  # fmt: skip
        for i, (name, form, unit) in enumerate(cols, 1):
            cards += [(f"TTYPE{i}", name, ""), (f"TFORM{i}", form, "")]
            if unit:
                cards.append((f"TUNIT{i}", unit, ""))
        cards += [
            ("TDIM17", f"(1,{self.nchan},1,{self.nsblk})", "(NBIN,NCHAN,NPOL,NSBLK)"),
            ("INT_TYPE", "TIME", ""), ("INT_UNIT", "SEC", ""), ("SCALE", "FluxDen", ""), ("NPOL", 1, ""),
            ("POL_TYPE", "AA+BB", ""), ("TBIN", self.tbin, "[s] time per bin"), ("NBIN", 1, ""),
            ("NBIN_PRD", 0, ""), ("PHS_OFFS", 0.0, ""), ("NBITS", 8, ""), ("ZERO_OFF", 0.0, ""),
            ("NSUBOFFS", 0, ""), ("NCHAN", self.nchan, ""), ("CHAN_BW", self._chan_bw, "[MHz]"),
            ("NCHNOFFS", 0, ""), ("NSBLK", self.nsblk, "spectra per row"),
        ]  # fmt: skip
        return header_bytes(cards)

    def write(self, codes: ArrayLike, offs: ArrayLike, scl: ArrayLike, wts: Optional[ArrayLike] = None) -> None:
        """Append one sub-integration: ``codes`` (nsblk, nchan) uint8, ``offs`` / ``scl`` (nchan,)."""
        c = np.ascontiguousarray(codes, np.uint8)
        if c.shape != (self.nsblk, self.nchan):
            raise ValueError(f"codes must be ({self.nsblk}, {self.nchan})")
        tsub = self.nsblk * self.tbin
        hdr = np.zeros(1, dtype=[("d", ">f8", 7), ("e", ">f4", 5)])
        hdr["d"][0, :5] = (tsub, (self.k + 0.5) * tsub, 0.0, self.ra, self.dec)
        w = np.ones(self.nchan, ">f4") if wts is None else np.asarray(wts, ">f4")
        for part in (hdr, self.freqs.astype(">f8"), w, np.asarray(offs, ">f4"), np.asarray(scl, ">f4"), c):
            self.fh.write(part.tobytes())
        self.k += 1

    def close(self) -> None:
        """Pad the table and write the final row count."""
        n = self.fh.tell() - self.data_start
        self.fh.write(b"\0" * ((-n) % BLOCK))
        self.fh.seek(self._sub_pos)
        self.fh.write(self._subint_header(self.k))
        self.fh.close()

    def __enter__(self) -> PsrfitsWriter:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------------------------- conversion
def _xp(backend: str) -> Any:
    if backend == "auto":
        from ...core.gpu import gpu_available

        backend = "gpu" if gpu_available() else "numpy"
    if backend == "gpu":
        import cupy

        return cupy
    if backend == "numpy":
        return np
    raise ValueError(f"unknown backend {backend!r}")


def _medfilt(xp: Any) -> Any:
    if xp is np:
        from scipy.ndimage import median_filter
    else:
        from cupyx.scipy.ndimage import median_filter
    return median_filter


def _rz_runmed(xp: Any, v: Any, w: int) -> Any:
    """Robust z of ``v`` against a running median over channels."""
    good = xp.isfinite(v)
    fill = xp.median(v[good]) if bool(good.any()) else 0.0
    vv = xp.where(good, v, fill)
    r = vv - _medfilt(xp)(vv, size=w, mode="nearest")
    rg = r[good]
    if rg.size == 0:
        return xp.zeros_like(v)
    med = xp.median(rg)
    mad = 1.4826 * xp.median(xp.abs(rg - med)) + 1e-12
    return (r - med) / mad


def psrfits_to_raw(
    path: Union[str, os.PathLike],
    out: Union[str, os.PathLike],
    fdec: int = 8,
    tdec: int = 4,
    *,
    start: int = 0,
    nrows: int = 0,
    zthr: float = 8.0,
    qmin: int = 2,
    bp_width: int = 257,
    edge: int = 8,
    backend: str = "auto",
) -> Path:
    """Convert an 8-bit PSRFITS file to a decimated fp16 raw beam with fine-channel flagging.

    Per row (sub-integration): dequantise; flag static bad fine channels (log-bandpass or bandpass
    variability outliers against a running median, the DC bin ``nchan // 2`` of an fftshifted
    channelisation, ``edge`` channels at each band edge),
    quantisation-degenerate channels (more than half of the codes <= ``qmin``: the min/max scaling was
    set by a spike) and narrow-band outliers of the row mean (robust z > ``zthr``); divide by the static
    bandpass; average ``fdec`` channels (valid ones only) and ``tdec`` samples.

    Parameters
    ----------
    path, out
        Input PSRFITS file (read-only) and output raw file (``out.json`` sidecar is written too).
    fdec, tdec
        Channel and time decimation.
    start, nrows
        First row and number of rows (0 = all).
    backend
        ``"gpu"``, ``"numpy"`` or ``"auto"``.

    Returns
    -------
    pathlib.Path
        The output path.
    """
    xp = _xp(backend)
    if Path(out).resolve() == Path(path).resolve():
        raise ValueError("output path must differ from the input file")
    with PsrfitsFile.open(path) as pf:
        nchan, nsblk = pf.nchan, pf.nsblk
        n = pf.nrows - start if nrows <= 0 else min(nrows, pf.nrows - start)
        idx = np.unique(np.linspace(start, start + n - 1, min(24, n)).astype(int))
        rows = [pf.read_row(int(i)) for i in idx]
        M = xp.stack([pf.dequantise(r, xp).mean(0) for r in rows])
        bp = xp.median(M, axis=0)
        freq = rows[-1]["freq"]
        zbp = _rz_runmed(xp, xp.log(xp.maximum(bp, 1e-12)), bp_width)
        zlv = _rz_runmed(xp, xp.std(xp.log(xp.maximum(M, 1e-12) / xp.maximum(bp, 1e-12)), axis=0), bp_width)
        static_bad = (xp.abs(zbp) > 6) | (zlv > 6) | (bp <= 0)
        dc = nchan // 2  # DC bin of an fftshifted channelisation
        static_bad[max(0, dc - 2) : dc + 3] = True
        static_bad[:edge] = True
        static_bad[nchan - edge :] = True
        bpn = xp.where(static_bad, xp.inf, bp)
        nco = nchan // fdec
        nfu = nco * fdec
        nto = nsblk // tdec
        fc = freq[:nfu].reshape(nco, fdec).mean(1)
        t0 = time.time()
        meta = dict(
            source_file=Path(path).name, fdec=fdec, tdec=tdec, start_row=start, nrows=int(n),
            tstart_mjd=pf.start_mjd + start * nsblk * pf.tbin / 86400.0, src_name=pf.primary.get("SRC_NAME", ""),
            ra=pf.primary.get("RA", ""), dec=pf.primary.get("DEC", ""),
            static_bad=int(static_bad.sum()),
        )  # fmt: skip
        with RawWriter(out, fc, n * nto, pf.tbin * tdec, scale=None, meta=meta) as w:
            for k in range(n):
                r = pf.read_row(start + k)
                code = xp.asarray(r["data"][:, 0])
                if not bool(code.any()):
                    w.write(k * nto, np.zeros((nco, nto), np.float32))
                    continue
                x = pf.dequantise(r, xp) / bpn
                qbad = (code <= qmin).mean(0) > 0.5
                m = x.mean(0)
                nb = (_rz_runmed(xp, xp.log(xp.maximum(m, 1e-6)), bp_width) > zthr) & ~static_bad
                good = (~(static_bad | qbad | nb | (m <= 0))).astype(xp.float32)
                xs = (x[:, :nfu] * good[None, :nfu]).reshape(nsblk, nco, fdec).sum(2)
                nv = good[:nfu].reshape(nco, fdec).sum(1)
                xs = xp.where(nv[None, :] > 0, xs / xp.maximum(nv, 1)[None, :], 0.0)
                xs = xs[: nto * tdec].reshape(nto, tdec, nco).mean(1)
                blk = xs.T.astype(xp.float32)
                w.write(k * nto, blk.get() if xp is not np else blk)
        log.info("psrfits_to_raw: %d rows -> (%d, %d) in %.1f s", n, nco, n * nto, time.time() - t0)
    return Path(out)
