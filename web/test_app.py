import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from inference import decode_image


def payload():
    f = io.BytesIO()
    Image.new('RGB', (256, 256), 'gray').save(f, format='PNG')
    return dict(image=base64.b64encode(f.getvalue()).decode(), age=45, sex='F', consent=True)


def test_real_model_and_endpoint():
    with TestClient(main.app) as client:
        assert client.get('/healthz').status_code == 200
        result = client.post('/api/predict', json=payload())
        assert result.status_code == 200, result.text
        value = result.json()
        assert 0 <= value['score'] <= 1
        assert value['threshold'] == 0.11968134557055485
        assert value['above_threshold'] == (value['score'] >= value['threshold'])
        assert value['research_only'] and not value['independent_validation']
        assert result.headers['cache-control'] == 'no-store'
        assert client.get('/').status_code == 200


@pytest.mark.parametrize('key,value', [('age', 17), ('age', 91), ('age', True), ('age', 40.5), ('sex', 'unknown'), ('consent', False), ('image', 'not_base64')])
def test_reject_invalid_inputs(key, value):
    with TestClient(main.app) as client:
        data = payload(); data[key] = value
        assert client.post('/api/predict', json=data).status_code == 422


def test_missing_models_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setenv('MODEL_DIR', str(tmp_path))
    with TestClient(main.app) as client:
        assert client.get('/healthz').status_code == 503
        assert client.get('/api/status').json()['ready'] is False
        assert client.post('/api/predict', json=payload()).status_code == 503


def test_invalid_image_and_size():
    for content in [b'', b'not an image', b'x' * (4 * 1024 * 1024 + 1)]:
        with pytest.raises(ValueError):
            decode_image(content)


def test_preprocessing_shape():
    data = base64.b64decode(payload()['image'])
    x = decode_image(data)
    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == np.float32 and np.isfinite(x).all()
