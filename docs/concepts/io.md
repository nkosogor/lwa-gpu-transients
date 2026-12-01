# Data formats

**Raw + JSON** (`lwagt.core.io.raw`): one flat file `(nchan, nt)` channel-major, float16 by
default, rows sorted by descending frequency, and a sidecar `<file>.json` with `nchan`, `nt`,
`dtype`, `tres`, `freqs_mhz`, `chan_scale`, `offsets`, `chan_index`, `layout`. Values are divided by
a per-channel scale (median of the first block) so power data fit into fp16 (max 65504); the
physical value is `stored * chan_scale + offset` (`RawBeam.physical()`).

```python
from lwagt.core.io import write_raw, read_raw, RawWriter
write_raw("beam.f16", data, freqs, tsamp)      # or stream blocks with RawWriter
b = read_raw("beam.f16"); b.data, b.freqs, b.tsamp
```

**Beam HDF5** (`BeamHDF5`, needs h5py): `Observation1/Tuning1/I` (nt, nchan), `.../freq` (Hz),
`Observation1.attrs["tInt"]`; read in time blocks, returned channel-major in descending frequency.
`hdf5_to_raw()` / `lwagt convert` converts.
