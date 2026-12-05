"""Automated tests for AquaWatch frontend helpers, API integration, risk parity, maps, exports, and AppTest."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend.main import create_app
from backend.risk_engine import classify_lake_risk
from backend.services import sentinel_fetch
from backend.services.data_loader import DataLoader
from frontend import api_client, charts, data_loader, exports, map_view, risk_logic
from frontend.styles import MANDATORY_DISCLAIMER

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "frontend" / "app.py"


def _api_registry(client: TestClient) -> dict[str, dict]:
    resp = client.get("/api/water-bodies")
    assert resp.status_code == 200
    return {wb["lake_id"]: wb for wb in resp.json()["water_bodies"]}


def test_site_registry_search_exact_partial_fuzzy_and_unmatched() -> None:
    app = create_app()
    with TestClient(app) as client:
        reg = _api_registry(client)
    assert list(reg.keys()) == ["bellandur", "hussain_sagar", "yamuna_okhla", "sukhna"]
    assert reg["bellandur"]["site_type"] == "lake"
    assert reg["yamuna_okhla"]["site_type"] == "river"
    assert reg["yamuna_okhla"]["pipeline_limitation"] is not None

    ids_all, mode_all = data_loader.search_sites(reg, "")
    assert mode_all == "all"
    assert len(ids_all) == 4

    ids_exact, mode_exact = data_loader.search_sites(reg, "Bellandur Lake")
    assert mode_exact == "exact_or_partial"
    assert ids_exact == ["bellandur"]

    ids_city, mode_city = data_loader.search_sites(reg, "hyderabad")
    assert mode_city == "exact_or_partial"
    assert ids_city == ["hussain_sagar"]

    ids_partial, mode_partial = data_loader.search_sites(reg, "YAMUNA")
    assert mode_partial == "exact_or_partial"
    assert ids_partial == ["yamuna_okhla"]

    ids_fuzzy, mode_fuzzy = data_loader.search_sites(reg, "hussauin")
    assert mode_fuzzy == "fuzzy"
    assert "hussain_sagar" in ids_fuzzy

    ids_none, mode_none = data_loader.search_sites(reg, "atlantis_nonexistent")
    assert mode_none == "none"
    assert ids_none == []


def test_executable_models_and_int8_fp32_baseline_differ_via_api() -> None:
    app = create_app()
    with TestClient(app) as client:
        fp32 = client.get("/api/water-bodies/bellandur/observations", params={"model": "CNN-LSTM (ONNX FP32)"}).json()
        int8 = client.get("/api/water-bodies/bellandur/observations", params={"model": "CNN-LSTM (ONNX INT8)"}).json()
        base = client.get("/api/water-bodies/bellandur/observations", params={"model": "Baseline (RF + MAD Z-Score)"}).json()

        assert fp32["available_models"] == [
            "CNN-LSTM (ONNX FP32)",
            "CNN-LSTM (ONNX INT8)",
            "Baseline (RF + MAD Z-Score)",
        ]
        assert fp32["count"] == int8["count"] == base["count"] == 32
        assert fp32["records"][-1]["chla_est_ug_l"] != base["records"][-1]["chla_est_ug_l"]
        assert fp32["records"][-1]["chla_est_ug_l"] != int8["records"][-1]["chla_est_ug_l"]
        assert int8["records"][-1]["chla_est_ug_l"] > 0.0
        assert int8["records"][-1]["anomaly_score"] >= 0.0


def test_cache_isolation_across_all_sites() -> None:
    app = create_app()
    with TestClient(app) as client:
        reg = _api_registry(client)
        seen_dates: dict[str, tuple[str, str]] = {}
        for sid in ("bellandur", "yamuna_okhla", "bellandur", "hussain_sagar", "sukhna"):
            obs = client.get(f"/api/water-bodies/{sid}/observations").json()
            assert obs["count"] == 32
            first_dt = obs["records"][0]["date"]
            last_dt = obs["records"][-1]["date"]
            hs = client.get(f"/api/hotspots/{sid}", params={"date": last_dt}).json()
            assert hs["date"] == last_dt
            if sid in seen_dates:
                assert seen_dates[sid] == (first_dt, last_dt)
            seen_dates[sid] = (first_dt, last_dt)
            assert reg[sid]["lake_id"] == sid


def test_risk_engine_parity_thresholds_exports_and_llm_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    loader = DataLoader(root_dir=REPO_ROOT)
    loader.load_all()
    for sid in ("bellandur", "hussain_sagar", "yamuna_okhla", "sukhna"):
        anom = loader.get_anomaly_observations(sid)
        hs_map = (loader.hotspots or {}).get(sid, {})
        enr = risk_logic.apply_model_and_thresholds(
            [{**r, "baseline_chla": r["pred_chla_proxy"], "baseline_tss": r["pred_tss_proxy"]} for r in anom],
            hotspots_by_date=hs_map,
            model_choice="Baseline (RF + MAD Z-Score)",
        )
        for row in enr:
            hs_items = hs_map.get(row["date"], [])
            max_sev = max((h["severity_score"] for h in hs_items), default=None)
            be = classify_lake_risk(
                row["baseline_anomaly_score"],
                row["hotspot_count"],
                max_hotspot_severity=max_sev,
            )
            assert row["risk_level"] == be.risk_level
            assert row["risk_score"] == be.risk_score
            assert row["risk_rule_triggered"] == be.risk_rule_triggered

    app = create_app()
    with TestClient(app) as client:
        reg = _api_registry(client)
        enr_low_z = client.get(
            "/api/water-bodies/bellandur/observations",
            params={"model": "CNN-LSTM (ONNX FP32)", "z_thresh": 1.5},
        ).json()["records"]
        enr_high_z = client.get(
            "/api/water-bodies/bellandur/observations",
            params={"model": "CNN-LSTM (ONNX FP32)", "z_thresh": 3.5},
        ).json()["records"]
        assert sum(1 for r in enr_low_z if r["is_anomaly"]) >= sum(1 for r in enr_high_z if r["is_anomaly"])

        # Bellandur 2026-11-23 CNN-LSTM has Chl-a ~46.78 >= 30.0 but LOW risk
        enr_cnn = client.get(
            "/api/water-bodies/bellandur/observations",
            params={"model": "CNN-LSTM (ONNX FP32)"},
        ).json()["records"]
        latest = enr_cnn[-1]
        assert latest["date"] == "2026-11-23"
        assert latest["chla_est_ug_l"] == pytest.approx(46.78, abs=0.05)
        assert latest["risk_level"] == "LOW"
        assert latest["risk_explanation"] is not None

        # Incident report falls back cleanly to Deterministic Template when LLM is offline
        report = risk_logic.build_incident_report(
            water_body=reg["bellandur"],
            latest_row=latest,
            hotspots=latest["hotspots"],
            allow_llm=True,
        )
        assert report is not None
        assert report["summary_source"] == "Deterministic Template"
        assert report["risk_level"] == "LOW"
        assert report["is_lab_confirmed"] is False
        assert report["disclaimer"] == MANDATORY_DISCLAIMER

        # PDF and CSV export generation
        pdf_bytes = exports.build_inspection_pdf_bytes(
            water_body=reg["bellandur"],
            report=report,
            latest_row=latest,
            model_choice="CNN-LSTM (ONNX FP32)",
        )
        assert pdf_bytes.startswith(b"%PDF")
        csv_bytes = exports.build_filtered_csv_bytes(enr_cnn)
        csv_text = csv_bytes.decode("utf-8")
        assert "date,cloud_pct,valid_water_pixels,ndwi_mean,ndci_mean,ndti_mean,chla_est_ug_l,tss_est_mg_l,anomaly_score,is_anomaly,risk_score,risk_level" in csv_text


def test_map_layers_boundary_and_legend_for_all_overlays() -> None:
    app = create_app()
    with TestClient(app) as client:
        reg = _api_registry(client)
        for sid, wb in reg.items():
            obs = client.get(f"/api/water-bodies/{sid}/observations").json()["records"]
            latest = obs[-1]
            for overlay in map_view.OVERLAY_OPTIONS:
                layer_key = data_loader.normalize_overlay_layer_key(overlay)
                patch_layer = None
                if layer_key in ("NDWI", "NDCI", "NDTI"):
                    raw_patch = client.get(
                        f"/api/water-bodies/{sid}/patch-layer",
                        params={"date": latest["date"], "layer": layer_key},
                    ).json()
                    patch_layer = {
                        "grid": np.asarray([[np.nan if v is None else float(v) for v in row] for row in raw_patch["grid"]], dtype=np.float32),
                        "water_mask": np.asarray(raw_patch["water_mask"], dtype=bool),
                        "bounds": raw_patch["bounds"],
                        "vmin": raw_patch["vmin"],
                        "vmax": raw_patch["vmax"],
                        "date": raw_patch["date"],
                    }
                fmap, notice = map_view.build_water_body_map(
                    water_body=wb,
                    boundary=wb["boundary"],
                    hotspots=latest["hotspots"],
                    latest_row=latest,
                    overlay=overlay,
                    patch_layer=patch_layer,
                )
                assert fmap is not None
                assert notice is None
                html = fmap.get_root().render()
                assert "bottom: 14px; right: 12px;" in html
                assert "Low (&lt;0.40)" in html
                assert "Medium (0.40–0.69)" in html
                assert "High (&ge;0.70)" in html


def test_gloria_api_and_charts_build() -> None:
    app = create_app()
    with TestClient(app) as client:
        gl = client.get("/api/gloria").json()
    assert gl["available"] is True
    scatter_df = pd.DataFrame(gl["scatter_rows"])
    assert not scatter_df.empty
    fig = charts.build_gloria_scatter_chart(scatter_df)
    assert len(fig.data) == 1


def test_fetch_latest_scene_handles_cloudy_and_network_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = DataLoader(root_dir=REPO_ROOT)
    loader.load_all()
    wb = loader.validate_water_body_id("bellandur")
    bd = loader.get_boundary("bellandur")
    anom = loader.get_anomaly_observations("bellandur")

    import pystac_client

    # 1. Network failure / timeout
    monkeypatch.setattr(
        pystac_client.Client,
        "open",
        lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("Simulated STAC timeout")),
    )
    res_net = sentinel_fetch.fetch_and_process_latest_scene(
        lake_id="bellandur",
        lake_name=wb.lake_name,
        bbox=wb.bbox,
        boundary=bd,
        existing_records=anom,
        patch_archive=None,
        inference_service=None,
    )
    assert res_net["updated"] is False
    assert res_net["status"] == "unavailable"
    assert "2026-11-23" in res_net["message"]

    # 2. High cloud cover rejection
    class _FakeItem:
        id = "S2A_CLOUDY_TEST"
        datetime = __import__("datetime").datetime(2026, 11, 28, 5, 0, 0)
        properties = {"eo:cloud_cover": 87.4}
        assets = {k: object() for k in sentinel_fetch.REQUIRED_ASSETS}

    class _FakeSearch:
        def items(self):
            return [_FakeItem()]

    class _FakeCatalog:
        def search(self, **kwargs):
            return _FakeSearch()

    monkeypatch.setattr(pystac_client.Client, "open", lambda *a, **kw: _FakeCatalog())
    res_cloud = sentinel_fetch.fetch_and_process_latest_scene(
        lake_id="bellandur",
        lake_name=wb.lake_name,
        bbox=wb.bbox,
        boundary=bd,
        existing_records=anom,
        patch_archive=None,
        inference_service=None,
    )
    assert res_cloud["updated"] is False
    assert res_cloud["status"] == "too_cloudy"
    assert "87.4%" in res_cloud["message"]
    assert "2026-11-23" in res_cloud["message"]


def test_apptest_connected_backend_all_sites_layers_and_error_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("AQUAWATCH_API_URL", "http://testserver")

    app = create_app()
    with TestClient(app) as client:
        def _route_httpx(method: str, url: str, **kwargs):
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            return client.request(
                method,
                path,
                params=kwargs.get("params"),
                json=kwargs.get("json"),
            )

        monkeypatch.setattr(httpx, "request", _route_httpx)

        at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
        assert not at.exception
        assert not at.error
        assert at.session_state["sb_site_dropdown"] == "bellandur"
        initial_html = "\n".join(m.value for m in at.markdown)
        assert "Bellandur Lake" in initial_html
        assert MANDATORY_DISCLAIMER in initial_html

        # Changing sidebar dropdown immediately switches active lake, re-centers map, and updates header/KPIs
        at.selectbox(key="sb_site_dropdown").select("yamuna_okhla").run()
        assert not at.exception
        assert not at.error
        assert at.session_state["last_lake_id"] == "yamuna_okhla"
        header_html = "\n".join(m.value for m in at.markdown)
        assert "Yamuna River (Okhla Stretch)" in header_html
        assert "2026-11-24" in header_html

        # Switch to remaining two sites (hussain_sagar, sukhna)
        for sid, expected_name, expected_dt in (
            ("hussain_sagar", "Hussain Sagar", "2026-11-18"),
            ("sukhna", "Sukhna Lake", "2026-11-24"),
        ):
            at.selectbox(key="sb_site_dropdown").select(sid).run()
            assert not at.exception
            assert not at.error
            assert at.session_state["last_lake_id"] == sid
            md = "\n".join(m.value for m in at.markdown)
            assert expected_name in md
            assert expected_dt in md

        # Switch map layer without resetting committed site
        at.radio(key="map_overlay").set_value("NDWI Water Mask").run()
        assert not at.exception
        assert at.session_state["last_lake_id"] == "sukhna"

        # Switch to Baseline model immediately
        at.selectbox(key="sb_model_select").select("Baseline (RF + MAD Z-Score)").run()
        assert not at.exception
        assert at.session_state["sb_model_select"] == "Baseline (RF + MAD Z-Score)"

        # Partial 1-date range selection must not crash and shows helpful hint
        at.date_input(key="date_range").set_value((date(2026, 1, 1),)).run()
        assert not at.exception
        assert any("Select an end date" in info.value for info in at.info)

        # Quick preset "Last 30 days" filters active window cleanly
        at.button(key="preset_last_30_days").click().run()
        assert not at.exception
        assert at.session_state["date_preset"] == "Last 30 days"

        # Empty date range shows friendly empty state instead of stale view
        at.date_input(key="date_range").set_value((date(2024, 7, 1), date(2024, 7, 2))).run()
        assert not at.exception
        assert "No data for this lake and date range" in "\n".join(m.value for m in at.markdown)

        # Reset filters restores full range and defaults
        at.button(key="btn_reset_filters").click().run()
        assert not at.exception
        assert at.session_state["date_preset"] == "Full range"
        assert at.session_state["sb_risk_filter"] == "All"

        # Navigate across all 4 sections stably via segmented_control
        for nav_key in ("trends", "report", "eval", "overview"):
            at.segmented_control(key="main_nav").set_value(nav_key).run()
            assert not at.exception
            assert not at.error
            assert at.session_state["main_nav"] == nav_key

        # Fuzzy search "hussauin" suggests Hussain Sagar without silently switching
        at.text_input(key="sb_site_search").set_value("hussauin").run()
        assert not at.exception
        assert at.session_state["last_lake_id"] == "sukhna"
        assert any(b.key == "suggest_hussain_sagar" for b in at.button)

        # Unmatched search keeps current site and warns
        at.text_input(key="sb_site_search").set_value("unknown_lake_zzz").run()
        assert not at.exception
        assert at.session_state["last_lake_id"] == "sukhna"
        assert any("No matching water body found" in w.value for w in at.warning)

    # Test unreachable backend error state (no silent fallback to mock/local data)
    monkeypatch.setenv("AQUAWATCH_API_URL", "http://127.0.0.1:59999")
    monkeypatch.setattr(
        httpx,
        "request",
        lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("Connection refused")),
    )
    at_err = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at_err.exception
    assert len(at_err.error) >= 1
    assert "Backend Connection Failed" in at_err.error[0].value


def test_api_client_cold_start_timeout_retries_and_error_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_client.time, "sleep", lambda _s: None)
    api_client.fetch_water_bodies.clear()

    # 1. Transient ReadTimeout / ConnectTimeout retries up to 2 times and succeeds on 3rd attempt
    attempts: list[tuple[str, str, httpx.Timeout]] = []

    class _FakeResp:
        status_code = 200

        def __init__(self, payload: dict):
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    def _flaky_health(method: str, url: str, **kwargs):
        attempts.append((method, url, kwargs["timeout"]))
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("Simulated connect timeout")
        if len(attempts) == 2:
            raise httpx.ReadTimeout("Simulated read timeout")
        return _FakeResp({"status": "ok"})

    monkeypatch.setattr(httpx, "request", _flaky_health)
    res = api_client.fetch_health("https://aquawatch-api-7pw1.onrender.com")
    assert res == {"status": "ok"}
    assert len(attempts) == 3
    assert all(u == "https://aquawatch-api-7pw1.onrender.com/api/health" for _, u, _ in attempts)
    assert attempts[0][2].read == 60.0

    # 2. fetch_water_bodies uses 60s read timeout and retries transient ReadTimeout
    wb_attempts = 0

    def _flaky_wb(method: str, url: str, **kwargs):
        nonlocal wb_attempts
        wb_attempts += 1
        assert kwargs["timeout"].read == 60.0
        if wb_attempts == 1:
            raise httpx.ReadTimeout("Cold start waking up")
        return _FakeResp({"water_bodies": [], "disclaimer": "ok"})

    monkeypatch.setattr(httpx, "request", _flaky_wb)
    reg, disc = api_client.fetch_water_bodies("https://aquawatch-api-7pw1.onrender.com")
    assert reg == {}
    assert disc == "ok"
    assert wb_attempts == 2

    # 3. Exhausting 2 retries on remote URL gives cloud wake-up guidance
    remote_calls = 0

    def _always_timeout(method: str, url: str, **kwargs):
        nonlocal remote_calls
        remote_calls += 1
        raise httpx.ReadTimeout("Still waking")

    monkeypatch.setattr(httpx, "request", _always_timeout)
    with pytest.raises(api_client.BackendAPIError) as exc_remote:
        api_client.fetch_health("https://aquawatch-api-7pw1.onrender.com")
    assert remote_calls == 3  # initial + 2 retries
    assert "waking up from inactivity" in exc_remote.value.detail
    assert "uvicorn backend.main:app" not in exc_remote.value.detail

    # 4. Local URL timeout preserves local uvicorn startup guidance
    local_calls = 0

    def _local_timeout(method: str, url: str, **kwargs):
        nonlocal local_calls
        local_calls += 1
        raise httpx.ConnectTimeout("Local connect timeout")

    monkeypatch.setattr(httpx, "request", _local_timeout)
    with pytest.raises(api_client.BackendAPIError) as exc_local:
        api_client.fetch_health("http://127.0.0.1:8000")
    assert local_calls == 3
    assert "uvicorn backend.main:app" in exc_local.value.detail

    # 5. Unrelated errors (HTTP 500 or ConnectError) are NOT retried
    err_calls = 0

    class _Err500:
        status_code = 500
        text = "Internal Error"

        def json(self) -> dict:
            return {"detail": "Model missing"}

    def _http_500(method: str, url: str, **kwargs):
        nonlocal err_calls
        err_calls += 1
        return _Err500()

    monkeypatch.setattr(httpx, "request", _http_500)
    with pytest.raises(api_client.BackendAPIError) as exc_500:
        api_client.fetch_health("https://aquawatch-api-7pw1.onrender.com")
    assert err_calls == 1
    assert exc_500.value.status_code == 500

    conn_err_calls = 0

    def _connect_err(method: str, url: str, **kwargs):
        nonlocal conn_err_calls
        conn_err_calls += 1
        raise httpx.ConnectError("DNS/network failure")

    monkeypatch.setattr(httpx, "request", _connect_err)
    with pytest.raises(api_client.BackendAPIError):
        api_client.fetch_health("https://aquawatch-api-7pw1.onrender.com")
    assert conn_err_calls == 1
    api_client.fetch_water_bodies.clear()


def test_apptest_no_duplicate_calls_and_interactive_filters_and_pinning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("AQUAWATCH_API_URL", "http://testserver")

    api_client.fetch_water_bodies.clear()
    api_client.fetch_observations.clear()
    api_client.fetch_hotspots.clear()
    api_client.fetch_patch_layer.clear()
    api_client.fetch_evaluation.clear()
    api_client.fetch_gloria.clear()

    app = create_app()
    with TestClient(app) as client:
        recorded: list[tuple[str, str]] = []

        def _route_httpx(method: str, url: str, **kwargs):
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            recorded.append((method, path))
            return client.request(
                method,
                path,
                params=kwargs.get("params"),
                json=kwargs.get("json"),
            )

        monkeypatch.setattr(httpx, "request", _route_httpx)

        at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
        assert not at.exception
        assert not at.error

        # Initial load should call /observations once (shared cache) and skip redundant /hotspots
        obs_calls = [p for _, p in recorded if p == "/api/water-bodies/bellandur/observations"]
        hs_calls = [p for _, p in recorded if p.startswith("/api/hotspots/")]
        assert len(obs_calls) == 1
        assert len(hs_calls) == 0

        # Date preset click should trigger 0 HTTP requests (local date slicing of cached archive)
        recorded.clear()
        at.button(key="preset_last_30_days").click().run()
        assert not at.exception
        assert recorded == []

        # Manual custom date input updates date_preset immediately in the same rerun
        at.date_input(key="date_range").set_value((date(2026, 1, 1), date(2026, 6, 1))).run()
        assert not at.exception
        assert at.session_state["date_preset"] == "Custom"

        # Reset back to full range and test risk filter consistency + hotspot pin/unpin
        at.button(key="btn_reset_filters").click().run()
        assert not at.exception
        at.segmented_control(key="sb_risk_filter").set_value("LOW").run()
        assert not at.exception
        filter_strip = "\n".join(m.value for m in at.markdown)
        assert "0 hotspot(s) (1 HIGH)" not in filter_strip

        # Pin and clear hotspot pin on bellandur (which has 3 hotspots on 2026-11-23)
        at.segmented_control(key="sb_risk_filter").set_value("All").run()
        pin_btns = [b for b in at.button if (b.key or "").startswith("inspect_hs_bellandur_")]
        assert len(pin_btns) > 0
        pin_btns[0].click().run()
        assert not at.exception
        assert at.session_state["selected_hotspot_id"] is not None
        at.button(key="clear_hs_bellandur").click().run()
        assert not at.exception
        assert at.session_state["selected_hotspot_id"] is None

        # Model evaluation tab populates all 3 models (including CNN-LSTM INT8)
        at.segmented_control(key="main_nav").set_value("eval").run()
        assert not at.exception
        assert not at.error


def test_app_compat_wrappers_handle_legacy_api_client_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure app.py never raises TypeError if a stale api_client lacks new kwargs."""
    import importlib
    import frontend.app as app_mod

    orig_fetch = app_mod.fetch_observations
    orig_post = app_mod.post_report

    def legacy_fetch(
        base_url: str,
        lake_id: str,
        *,
        model: str = "CNN-LSTM (ONNX FP32)",
        start_date: str | None = None,
        end_date: str | None = None,
        z_thresh: float = 2.0,
        chla_thresh: float = 30.0,
        tss_thresh: float = 50.0,
    ) -> dict:
        return {
            "archive_min_date": "2024-06-01",
            "archive_max_date": "2026-11-23",
            "available_models": [model],
            "records": [],
        }

    def legacy_post(
        base_url: str,
        lake_id: str,
        *,
        date: str | None,
        include_llm_summary: bool = True,
        model: str | None = None,
        anomaly_thresh: float | None = None,
        chla_bloom: float | None = None,
        tss_high: float | None = None,
        latest_row: dict | None = None,
        site_type: str = "lake",
    ) -> dict:
        return {"lake_id": lake_id, "observation_date": date, "risk_level": "LOW"}

    monkeypatch.setattr(app_mod, "fetch_observations", legacy_fetch)
    monkeypatch.setattr(app_mod, "post_report", legacy_post)

    min_d, max_d, models = app_mod._get_lake_archive_meta("http://testserver", "bellandur")
    assert min_d == date(2024, 6, 1)
    assert max_d == date(2026, 11, 23)
    assert models == ["CNN-LSTM (ONNX FP32)"]

    rep = app_mod._post_report_compat(
        "http://testserver",
        "bellandur",
        date="2026-11-23",
        regenerate=True,
    )
    assert rep["risk_level"] == "LOW"

    monkeypatch.setattr(app_mod, "fetch_observations", orig_fetch)
    monkeypatch.setattr(app_mod, "post_report", orig_post)
    importlib.invalidate_caches()
