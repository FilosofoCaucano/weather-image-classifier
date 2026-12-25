"""Starts the real API with the trained model and sends it requests, as the web app does."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import App  # noqa: E402

URL = "/api/image-classification"


@pytest.fixture
def client():
    return App.app.test_client()


def photo(mode="RGB", size=(320, 200)):
    pixels = np.random.default_rng(0).integers(0, 255, (size[1], size[0], len(mode)), dtype=np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels, mode).save(data, "PNG")
    data.seek(0)
    return data


def test_the_trained_weights_fit_the_network():
    assert App.model.output_shape == (None, len(App.CLASSES))
    result = App.model.predict(np.zeros((2, 128, 128, 3), dtype=np.float32), verbose=0)
    assert np.allclose(result.sum(axis=1), 1, atol=1e-4)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_a_photo_gets_a_class_and_a_confidence(client, mode):
    answer = client.post(URL, data={"file": (photo(mode), "photo.png")})
    assert answer.status_code == 200
    assert answer.json["class"] in App.CLASSES
    assert 100 / len(App.CLASSES) <= answer.json["confidence"] <= 100


def test_a_request_without_a_file_is_rejected(client):
    assert client.post(URL, data={}).status_code == 400


def test_a_file_that_is_not_an_image_is_rejected(client):
    answer = client.post(URL, data={"file": (io.BytesIO(b"not an image"), "notes.txt")})
    assert answer.status_code == 400
