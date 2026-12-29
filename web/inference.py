"""CPU inference for the frozen N17 Retrain90 model. No training or uploads."""
from pathlib import Path
import hashlib
import io
import json
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_BYTES = 4 * 1024 * 1024


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700, 700)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def linear_probability(spec, x):
    x = np.asarray(x, dtype=np.float64)
    if 'mean' in spec:
        x = (x - np.asarray(spec['mean'])) / np.asarray(spec['scale'])
    return sigmoid(x @ np.asarray(spec['coef']) + spec['intercept'])


def decode_image(data):
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError('Ảnh phải có dung lượng từ 1 byte đến 4 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ('PNG', 'JPEG') or getattr(im, 'n_frames', 1) != 1:
                    raise ValueError('Chỉ hỗ trợ ảnh PNG/JPEG tĩnh.')
                if im.width < 32 or im.height < 32 or im.width * im.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError('Kích thước ảnh phải từ 32 × 32 và không quá 12 megapixel.')
                if im.mode not in ('1', 'L', 'LA', 'P', 'RGB', 'RGBA'):
                    raise ValueError('Hãy xuất ảnh PNG/JPEG 8-bit; chưa hỗ trợ DICOM hoặc ảnh 16-bit.')
                # Matches torchvision Resize((224,224)) on a PIL RGB source.
                rgb = im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
                x = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ValueError('Không đọc được ảnh PNG/JPEG hợp lệ.') from e
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class Predictor:
    def __init__(self, root):
        import torch
        from torch import nn
        from torchvision.models import densenet121, efficientnet_b0
        root = Path(root)
        self.spec = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if self.spec['model_id'] != 'N17-Retrain90-20261211T052934Z_7661e300':
            raise ValueError('Unexpected model bundle')
        for name, digest in self.spec['sha256'].items():
            if Path(name).name != name or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Model checksum mismatch')
        torch.set_num_threads(1)
        self.torch = torch
        dense = densenet121(weights=None, drop_rate=.1)
        dense.classifier = nn.Linear(1024, 3)
        eff = efficientnet_b0(weights=None)
        eff.classifier[-1] = nn.Linear(1280, 3)
        self.models = [dense, eff]
        for name, model in zip(['dense', 'eff'], self.models):
            path = root / f'{name}.pt'
            if path.exists():
                source = path
            else:
                parts = sorted(root.glob(f'{name}.pt.part*'))
                if not parts:
                    raise FileNotFoundError(f'Missing {name} checkpoint')
                source = io.BytesIO(b''.join(p.read_bytes() for p in parts))
            state = torch.load(source, map_location='cpu', weights_only=True)
            model.load_state_dict(state['model'], strict=True)
            model.eval()

    def predict(self, x, age, sex):
        age_scaled = (age - 18) / 72
        sex_binary = {'F': 0, 'M': 1}[sex]
        probabilities = []
        for model in self.models:
            with self.torch.inference_mode():
                logits = model(self.torch.from_numpy(x)).numpy()
            if logits.shape != (1, 3) or not np.isfinite(logits).all():
                raise ValueError('Invalid expert output')
            probabilities.extend(self.torch.sigmoid(self.torch.from_numpy(logits))[0].numpy().astype(np.float64).tolist())
        metadata = float(linear_probability(self.spec['metadata'], [age_scaled, sex_binary]))
        features = np.r_[logit(np.r_[probabilities, metadata]), age_scaled, sex_binary]
        raw = float(linear_probability(self.spec['fusion'], features))
        score = float(linear_probability(self.spec['calibrator'], [float(logit(raw))]))
        if not np.isfinite(score):
            raise ValueError('Invalid fusion output')
        threshold = self.spec['threshold']
        return {'score': score, 'threshold': threshold, 'above_threshold': score >= threshold,
                'model_id': self.spec['model_id'], 'target': 'composite_slvh_dlv',
                'research_only': True, 'independent_validation': False}
