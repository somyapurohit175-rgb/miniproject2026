# Model artifacts and evaluation metrics

`metrics_comparison.json` is copied from `data/reference/notebook_output_metrics.json`.
Its values are transcribed from saved outputs of notebooks 03, 03b and 04, not
recomputed in this environment. Read its `scientific_note` and `limitations`
fields before interpreting any comparison.

The trained model files were not present in the uploaded ZIP. Expected handoff
artifacts include `cnn_lstm_best.pt`, `cnn_lstm_fp32.onnx`,
`cnn_lstm_int8.onnx`, baseline estimator serializations and residual statistics.
Until those files arrive, backend health must remain `model_loaded: false`.
