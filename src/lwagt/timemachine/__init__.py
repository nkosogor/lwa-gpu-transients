"""Time machine: raw TBF voltage dumps -> beams -> single-pulse search, imaging and localisation.

Subpackages
-----------
tbf
    TBF reader, 4-bit unpacking, timing from the header ``seq``, fine-channel labels.
beamform
    Weights, all-sky beam grid, tensor-core int8 / int4 beamformer with fused N = 32 / 128
    up-channelisation and detection, generic and NumPy engines.
xcorr
    Correlator with dispersion-delayed ON / OFF windows and optional up-channelisation.
localize
    Calibration (gains, frame tie, point-source gain solver), DFT imaging, 2-D Gaussian fits.
pipeline
    Fused end-to-end search (beamforming straight into dedispersion): not included yet.
"""
