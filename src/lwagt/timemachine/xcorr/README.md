# timemachine.xcorr

Correlates TBF voltages only inside windows placed at the dispersed arrival time of a pulse (per
coarse or, with `nup > 1`, per fine channel); `ON - OFF` removes the steady sky. Output:
`Visibilities` (XX, YY, upper triangle with autocorrelations, uncalibrated). Calibration and imaging
are in `timemachine.localize`.
