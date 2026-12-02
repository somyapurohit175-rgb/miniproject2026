# API Contract Addendum (extends SPEC.md section 4)

SPEC.md only defines `GET /api/water-bodies`. The shapes below are what the frontend (`frontend/api_client.py`) and the stand-in backend
(`dev_tools/mock_backend`) already implement. **Before merging, Utkarsh and Somya must agree these in SPEC.md** (SPEC rule: never change keys without updating it).

| Endpoint | Notes |
|---|---|
| `GET /api/health` | `{status:"ok", model_loaded:bool, onnx_model:str\|null, message?}`. Green = ok + model_loaded; amber = ok/initializing without model; red = unreachable/error |
| `GET /api/water-bodies` | as SPEC 4.1, plus `disclaimer` |
| `GET /api/waterbodies/{id}/timeseries` | `{water_body_id, data_source, observations:[{date, cloud_cover, water_pixel_count, ndwi_mean, ndci_mean, ndti_mean, pred_chla, pred_tss, anomaly_score, is_anomaly}], disclaimer}`; columns = `sentinel_final_predictions.csv` (NaN -> null) |
| `GET /api/waterbodies/{id}/analysis?tss_high=&chla_bloom=&anomaly_z=&regenerate=` | see below |
| `POST /api/waterbodies/{id}/refresh` | `{status:"updated"\|"up_to_date", latest_scene_date, message}` |
| `GET /api/metrics` | `{status, source, regression:[{target,model,test_set,r2,mae,rmse,r2_log}], anomaly:[{detector,precision,recall,f1,roc_auc}], optimization:[{batch,model,size_mb,mean_ms,max_diff}], limitations, scientific_note}`; `status:"pending"` while models are not merged |

Unknown id -> HTTP 404. Non-positive threshold -> HTTP 422.

## `analysis` response
```json
{
  "water_body_id": "bellandur", "name": "...", "city": "...", "center_lat": 0, "center_lon": 0, "bbox": [W,S,E,N],
  "observation_date": "2026-11-23",
  "observation": {"date":"", "pred_chla":0, "pred_tss":0, "anomaly_score":0, "is_anomaly":false,
                  "ndwi_mean":0, "ndci_mean":0, "ndti_mean":0, "water_pixel_count":0, "cloud_cover":0, "spectral_variation":0},
  "risk": {"score":0-100, "level":"LOW|MEDIUM|HIGH",
           "triggered_rules":[{"rule_id","metric","severity":"MODERATE|HIGH","value","threshold","unit","message"}],
           "components":{"chla":{"value","watch","high","unit","weight","sub_score"}, "...":{}},
           "thresholds_used":{"chla":{"watch","high"}, "tss":{}, "anomaly":{}, "spectral":{}, "level_cutoffs":{"medium","high"}}},
  "hotspots": [{"rank","label","lat","lon","severity","ndti","ndci","signal","pixel_count"}],
  "incident_summary": {"event_type","risk_level","affected_location","supporting_observations":[2-4],"recommended_action","generated_by":"ollama|cloud_api|deterministic_template"},
  "summary_source_label": "...", "summary_trace": [{"tier","status","reason?"}],
  "data_source": "real_csv|mock", "hotspot_source": "real_json|mock", "disclaimer": "..."
}
```
`hotspots` map from `spatial_hotspots.json` (`severity_score->severity`, `peak_ndti->ndti`, `peak_ndci->ndci`, `dominant_signal->signal`).
The backend must call `shared.risk_engine.compute_risk` / `apply_overrides` and `shared.llm_summary.generate_incident_summary_with_trace` so risk logic is identical on both sides.
