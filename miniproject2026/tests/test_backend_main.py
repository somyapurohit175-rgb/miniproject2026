"""Contract smoke tests for the production-path FastAPI import."""
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_all_six_api_routes_are_available():
    assert client.get('/api/health').status_code == 200
    assert client.get('/api/water-bodies').status_code == 200
    assert client.get('/api/waterbodies/sukhna/timeseries').status_code == 200
    assert client.get('/api/waterbodies/sukhna/analysis').status_code == 200
    assert client.post('/api/waterbodies/sukhna/refresh').status_code == 200
    assert client.get('/api/metrics').status_code == 200


def test_invalid_water_body_and_threshold_are_rejected():
    assert client.get('/api/waterbodies/not-a-lake/analysis').status_code == 404
    assert client.get('/api/waterbodies/sukhna/analysis', params={'tss_high': 0}).status_code == 422


def test_health_does_not_claim_missing_onnx_model_is_loaded():
    health = client.get('/api/health').json()
    assert health['status'] == 'ok'
    if not health.get('real_files_present', {}).get('final_predictions', False):
        assert health['model_loaded'] is False
