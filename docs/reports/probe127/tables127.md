# What one lost sensor costs

Written by `docs/reports/probe127/tables127.py` from `lost_sensor.json`; do not edit by hand.

The layout is the four sensors chosen for normal running (`docs/reports/planned_failures.md`).
Each sensor is taken away in turn and the other three stay. A share is the part of the simulated
releases that at least one sensor detects, in that room's full release batch, on the release
spots all three rooms share. Points lost are the four's share less the three's.

| Sensor taken away, metres along and up | Room as designed, 407 releases | Every machine vent off, 407 releases | After two failures, 407 releases |
| --- | --- | --- | --- |
| None, all four working | 44.0% | 36.1% | 43.7% |
| (2.36, 0.51) | 29.5%, 14.5 lost | 30.7%, 5.4 lost | 43.2%, 0.5 lost |
| (5.69, 0.54) | 33.4%, 10.6 lost | 26.3%, 9.8 lost | 18.2%, 25.6 lost |
| (3.16, 0.51) | 33.4%, 10.6 lost | 23.6%, 12.5 lost | 43.7%, 0.0 lost |
| (7.64, 0.91) | 35.6%, 8.4 lost | 27.8%, 8.4 lost | 35.6%, 8.1 lost |
