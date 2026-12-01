# timemachine.localize

ON - OFF visibilities (`timemachine.xcorr`) -> calibrated Stokes I (`stokes_i`) -> DFT image around
the detecting beam (`Imager`, GPU or CPU) -> 2-D Gaussian fit (`localize`). Calibration helpers: frame
tie (direction-independent position offset), StEFCal gain solver against a user-supplied point-source
sky model (e.g. outriggers with a fixed, calibrated core). Antenna positions, gain tables and source
catalogues are inputs; none ship with the package. Measurement-set export is not included yet.
