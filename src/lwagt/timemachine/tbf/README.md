# timemachine.tbf

Reader for raw TBF voltage dumps: JSON header, timing from `seq`, read-only block reads of
(time, coarse channel, stand, pol) 4+4-bit samples, unpacking, fine-channel labels (`fine_freqs`, FFT
or fftshifted order) and alignment of subband files on `seq`. File locations come from the site
configuration (`data_roots`), never from code.
