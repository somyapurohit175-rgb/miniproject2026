# FastAPI backend

Run from the repository root:

```bash
uvicorn backend.main:app --reload --port 8000
```

Swagger UI: <http://127.0.0.1:8000/docs>

The service implements the six endpoints in `SPEC.md` and
`docs/API_CONTRACT_ADDENDUM.md`. It delegates deterministic risk scoring and
3-tier incident summaries to the shared modules. It reads
`data/processed/sentinel_final_predictions.csv`, spatial hotspot JSON, and
`models/metrics_comparison.json` when those files exist.

**Important supplied-archive limitation:** the uploaded ZIP did not include
`sentinel_final_predictions.csv`, spatial hotspot JSON, or ONNX model files.
In their absence the API uses the explicitly labelled local reference/mock
series. `/api/health` reports `model_loaded: false`; this code does not pretend
that ONNX inference or Planetary Computer refresh is active. Add the real
artifacts from the ML pipeline before treating the deployment as live.
