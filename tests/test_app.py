import json
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as api


ROOT = Path(__file__).resolve().parents[1]
REQUEST = json.loads((ROOT / "example_request.json").read_text(encoding="utf-8"))
METADATA = json.loads((ROOT / "artifacts/metadata.json").read_text(encoding="utf-8"))
HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(api, "API_KEY", HEADERS["X-API-Key"])
        patch.setenv("MODEL_DIR", str(ROOT / "artifacts"))
        with TestClient(api.app) as test_client:
            yield test_client


def test_health_loads_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": METADATA["model_version"]}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key"}], ids=["missing", "wrong"])
def test_predict_requires_api_key(client, headers):
    response = client.post("/v1/predict", headers=headers, json=REQUEST)
    assert response.status_code == 401
    assert "rain_probability" not in response.json()


def test_predict_returns_model_output(client):
    response = client.post("/v1/predict", headers=HEADERS, json=REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == METADATA["model_version"]
    assert 0 <= body["rain_probability"] <= 1
    assert body["horizon_hours"] == 1
    assert body["rain_expected"] is (body["rain_probability"] >= body["decision_threshold"])
    start = datetime.fromisoformat(body["window_start"])
    end = datetime.fromisoformat(body["window_end"])
    assert start == datetime.fromisoformat(REQUEST["feature_time"])
    assert end - start == timedelta(hours=1)


@pytest.mark.parametrize("section", ["features", "units"])
def test_predict_rejects_invalid_feature_contract(client, section):
    payload = deepcopy(REQUEST)
    feature = METADATA["required_raw_features"][0]
    if section == "features":
        del payload["features"][feature]
    else:
        payload["units"][feature] = "invalid-unit"

    response = client.post("/v1/predict", headers=HEADERS, json=payload)
    assert response.status_code == 422
    assert feature in response.json()["detail"]
    assert "rain_probability" not in response.json()


@pytest.mark.parametrize(("latitude", "status"), [(-1.70, 200), (-1.00, 200), (-1.71, 422), (-0.99, 422)])
def test_predict_validates_latitude_boundaries(client, latitude, status):
    response = client.post("/v1/predict", headers=HEADERS, json={**REQUEST, "latitude": latitude})
    assert response.status_code == status
    assert ("rain_probability" in response.json()) == (status == 200)


@pytest.mark.parametrize("feature_time", ["2026-01-01T12:00:00", "2026-01-01T12:30:00+00:00"])
def test_predict_requires_an_exact_hour_with_timezone(client, feature_time):
    response = client.post(
        "/v1/predict", headers=HEADERS, json={**REQUEST, "feature_time": feature_time}
    )
    assert response.status_code == 422
    assert "feature_time" in response.json()["detail"]
    assert "rain_probability" not in response.json()
