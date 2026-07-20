# Refactor notes

The repository was refactored from the supplied single-file PeMS experiment script.

## Preserved experiment behavior

- PeMS chronological split: 60/20/20
- Training-only normalization statistics
- Flow feature index 0
- 12 input steps and 12 output steps
- Time-of-day embedding with 288 indices
- Hidden dimension 64 and 2 interaction blocks by default
- Independent FFN module per layer position
- One population-field mixer shared across layer positions
- Last-value residual decoder
- AdamW optimization, ReduceLROnPlateau, early stopping, and gradient clipping
- Best validation-MAE checkpoint used for test evaluation
- Optional post-hoc layer-role diagnostics

## Naming cleanup

- `RCLSMNoStateNet` → `PopField`
- internal `DR_SWM`/`no_state` experiment names removed from the public API
- `MeanFieldSpatialMixer` → `PopulationFieldMixer`

## Equivalence check performed during packaging

For the default PEMS08 architecture:

- original trainable parameters: **143,438**
- refactored trainable parameters: **143,438**
- state-dict key structure: identical
- same seed initialization maximum absolute difference: **0.0**
- same synthetic input forward-output maximum absolute difference: **0.0**

These checks confirm that the model computation path was preserved while reorganizing the code.

## Scope

The supplied source code implemented PeMS03/04/07/08 loading. Grid datasets should be added with their exact preprocessing and evaluation protocols rather than being routed through the PeMS loader.
