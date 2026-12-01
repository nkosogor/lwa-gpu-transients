"""Defensive checks on file readers and writers."""

import struct

import pytest

from lwagt.timemachine.tbf.reader import TBFFile
from lwagt.voltagebeam.io.fits import format_card
from lwagt.voltagebeam.io.psrfits import psrfits_to_raw


def test_fits_card_too_long_raises() -> None:
    with pytest.raises(ValueError):
        format_card("SRC_NAME", "x" * 100, "")


def test_psrfits_to_raw_refuses_in_place(tmp_path) -> None:
    f = tmp_path / "beam.fits"
    f.write_bytes(b"")
    with pytest.raises(ValueError):
        psrfits_to_raw(f, f)


def test_tbf_rejects_oversized_header(tmp_path) -> None:
    f = tmp_path / "bad.tbf"
    f.write_bytes(struct.pack("<II", 2**31, 64) + b"{}" + b"\0" * 54)
    with pytest.raises(ValueError):
        TBFFile.open(f)
