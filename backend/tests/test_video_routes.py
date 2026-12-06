from fastapi.testclient import TestClient

from app.main import app


def test_get_video_returns_404_for_unknown_id():
    response = TestClient(app).get("/api/videos/unknown-video-id")

    assert response.status_code == 404
    assert response.json()["detail"] == "Không tìm thấy video"
