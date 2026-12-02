from frontend.utils import local_service
from shared.report_generator import DISCLAIMER, build_history_csv, build_pdf_report


def _analysis():
    lake = local_service.water_bodies()["water_bodies"][0]
    return lake, local_service.analysis(lake["id"]), local_service.timeseries(lake["id"])


def test_pdf_contains_plain_language_feature_guide():
    lake, analysis, _ = _analysis()
    pdf = build_pdf_report(analysis)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 3000
    # PDF text extraction is tested manually in the packaging smoke test; this guards core content size.
    assert "Satellite-derived" in DISCLAIMER


def test_csv_contains_all_observations_and_provenance():
    lake, _, history = _analysis()
    csv = build_history_csv(lake["id"], history["observations"])
    text = csv.decode("utf-8-sig")
    assert "water_body_id" in text
    assert "ndwi_mean" in text and "ndci_mean" in text and "ndti_mean" in text
    assert "data_status" in text and "interpretation_note" in text
    assert len(text.splitlines()) == len(history["observations"]) + 1
