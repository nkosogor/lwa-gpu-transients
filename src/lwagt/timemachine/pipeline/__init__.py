"""Fused end-to-end time-machine search (TBF -> beams -> dedispersion -> candidates). Not included yet.

The components exist (:mod:`lwagt.timemachine.tbf`, :mod:`lwagt.timemachine.beamform`,
:mod:`lwagt.core.dedisp`); the fused driver that beamforms straight into per-subband dedispersion
without writing beams will be added in a later release. Until then, beams can be written with
:func:`lwagt.timemachine.beamform.beamform_tbf` and searched with :func:`lwagt.core.dedisp.search`.
Design notes: ``README.md``.
"""
