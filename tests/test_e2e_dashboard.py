"""End-to-end integration: live uvicorn (dev stand-in backend) + Streamlit AppTest + fake Ollama.
Covers the 8 Day-4 scenarios. Run: pytest tests/test_e2e_dashboard.py -v
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PORT = 8765


@pytest.fixture(scope="module")
def backend():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OLLAMA_URL": "http://127.0.0.1:9"}  # ollama "stopped"
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "dev_tools.mock_backend.main:app", "--port", str(PORT)], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/api/health", timeout=1).ok:
                break
        except Exception:
            time.sleep(0.2)
    yield f"http://127.0.0.1:{PORT}"
    p.terminate()


@pytest.fixture
def app(backend, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", backend)
    monkeypatch.setenv("USE_MOCK", "0")
    pytest.importorskip("streamlit", reason="Streamlit UI tests require the frontend dependency")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=90)


def test_1_health_indicator(app):
    at = app.run()
    assert not at.exception
    assert any("wq-dot" in m.value for m in at.sidebar.markdown)


def test_2_switch_lakes(app):
    at = app.run()
    titles = {}
    for lid in ["bellandur", "hussain_sagar", "yamuna_okhla", "sukhna"]:
        at.sidebar.selectbox[0].set_value(lid).run()
        assert not at.exception
        titles[lid] = at.title[0].value
    assert len(set(titles.values())) == 4


def test_3_thresholds_flow_to_backend(app, backend):
    at = app.run()
    before = requests.get(f"{backend}/api/waterbodies/bellandur/analysis").json()["risk"]["score"]
    at.sidebar.slider(key="tss_high").set_value(20.0).run()
    at.sidebar.slider(key="chla_bloom").set_value(20.0).run()
    assert not at.exception
    after = requests.get(f"{backend}/api/waterbodies/bellandur/analysis", params={"tss_high": 20, "chla_bloom": 20, "anomaly_z": 2}).json()
    assert after["risk"]["score"] >= before
    assert after["incident_summary"]["risk_level"] == after["risk"]["level"]


def test_4_map_layers():
    from frontend.components.map_view import build_map
    from frontend.utils import local_service as ls
    html = build_map(ls.analysis("bellandur")).get_root().render()
    for name in ["Satellite imagery", "Dark map", "Hotspot heatmap", "Hotspot markers", "L.control.layers"]:
        assert name in html


class _FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers["Content-Length"]); body = json.loads(self.rfile.read(n))
        facts = json.loads(body["prompt"].split("FACTS: ")[1].split("\nReturn")[0])
        resp = {"event_type": "Possible algal bloom proxy", "risk_level": facts["risk_level"], "affected_location": facts["name"],
                "supporting_observations": [f"Predicted TSS proxy {facts['pred_tss']}", f"Risk score {facts['risk_score']}"],
                "recommended_action": "Schedule a field inspection to verify satellite screening estimates."}
        out = json.dumps({"response": json.dumps(resp)}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


def test_5_and_6_ollama_up_then_down(monkeypatch):
    import shared.llm_summary as L
    from frontend.utils import local_service as ls
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(L, "OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}")
    a = ls.analysis("bellandur", regenerate=True)
    assert a["incident_summary"]["generated_by"] == "ollama"
    assert a["incident_summary"]["risk_level"] == a["risk"]["level"]
    srv.shutdown()
    monkeypatch.setattr(L, "OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("GROQ_API_KEY", raising=False); monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    b = ls.analysis("bellandur", regenerate=True)
    assert b["incident_summary"]["generated_by"] == "deterministic_template"
    assert b["risk"]["level"] == a["risk"]["level"]


def test_7_pdf_csv_exports(backend):
    from shared.report_generator import build_history_csv, build_pdf_report
    a = requests.get(f"{backend}/api/waterbodies/sukhna/analysis").json()
    pdf = build_pdf_report(a)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 3000
    ts = requests.get(f"{backend}/api/waterbodies/sukhna/timeseries").json()["observations"]
    csv = build_history_csv("sukhna", ts).decode()
    assert csv.count("\n") == 33 and "not laboratory-confirmed" in csv


def test_8_refresh_endpoint(backend):
    r = requests.post(f"{backend}/api/waterbodies/yamuna_okhla/refresh").json()
    assert r["status"] in ("updated", "up_to_date") and r["latest_scene_date"]


def test_backend_down_shows_warning_not_traceback(monkeypatch):
    pytest.importorskip("streamlit", reason="Streamlit UI tests require the frontend dependency")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9"); monkeypatch.setenv("USE_MOCK", "0")
    import streamlit as st
    st.cache_data.clear()  # earlier tests cached backend answers in-process
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Cannot reach the backend" in w.value for w in at.sidebar.warning)
