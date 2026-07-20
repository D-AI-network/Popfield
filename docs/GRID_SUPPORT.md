# Grid benchmark integration

The grid implementation was integrated from the supplied single-target experiment code without forcing it through the PeMS preprocessing path.

## Preserved protocol

- NYCTaxi: 75 units, 30-minute interval, threshold 10
- CHIBike: 270 units, 30-minute interval, threshold 5
- T-Drive: 1024 units, 60-minute interval, threshold 10
- History/horizon: 6 -> 1
- Split: 70% / 10% / 20%
- Target-only input/output: inflow or outflow
- Training normalization: target mean/std from the training partition only
- Grid metrics: MAE/RMSE/MAPE over targets satisfying the dataset threshold

## Architecture equivalence check

The public `PopField` class supports two input-adapter modes:

- PeMS: learnable `FlowProjection`
- Grid: direct scalar target input, no `FlowProjection` module

For NYCTaxi with the default full model, the refactored model was checked against the supplied grid source using the same seed. Parameter count, state-dict keys, initialized weights, and forward output were identical.
