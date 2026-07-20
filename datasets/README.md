# Dataset layout

## PeMS

```text
datasets/PEMS03/PEMS03.npz
datasets/PEMS04/PEMS04.npz
datasets/PEMS07/PEMS07.npz
datasets/PEMS08/PEMS08.npz
```

NPZ key: `data`, shape `[T, N, F]`.

## Grid mobility

```text
datasets/NYCTaxi/NYCTaxi.grid
datasets/CHIBike/CHIBike.grid
datasets/TDrive/T-Drive.grid
```

`.grid`, `.csv`, `.txt`, and `.npz` are supported.

Text-format grid data must provide `time`, `row_id`, `column_id`, `inflow`, and `outflow`. NPZ uses key `data`, with first two feature channels `[inflow, outflow]`.

Expected benchmark sizes:

- NYCTaxi: 75 spatial units
- CHIBike: 270 spatial units
- T-Drive: 1024 spatial units

No adjacency matrix or `.geo` file is consumed by PopField.
