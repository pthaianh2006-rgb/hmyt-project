# N17 CheXchoNet research web

Upload an authorized, deidentified 8-bit PNG/JPEG chest radiograph (max 4 MB),
provide age 18–90 and original metadata sex F/M, and run the frozen N17 model.
Research use only; no independent/external validation and no clinical diagnosis.

## Provenance

Original run: `20261211T052934Z_7661e300`.
Source: `pthaianh2006-rgb/hmyt-project` at
`afac41b153e6cec44be5eab389ee611d7ee0c889`,
`submissions/x_quang_metadata_nhom17/src/completed_20261211/retrain90`.
The two original checkpoint checksums match the public final receipts.
`prepare_native.py` verifies the four original artifacts, keeps original PyTorch experts,
extracts the fitted logistic transforms, and verifies synthetic end-to-end parity.
ONNX export was rejected after numerical parity checks; production uses original checkpoints. These are software correctness
checks, not clinical validation or performance measurements on new patients.

## Local run

Use Python 3.12, install `requirements.txt`, place the verified converted bundle
in `models/` (dense.pt, eff.pt, manifest.json), and run:

```
uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Do not add original patient images, metadata rows or source .joblib files to the
web repository. Keep exported weights in a private deployment repository.
The original academic repository and PR remain separate.

## Render

Use a private repository containing this app plus its converted `models/` bundle.
The supplied `render.yaml` selects the free web service. Build:
`pip install -r requirements.txt`. Start:
`uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log`.
Health check: `/healthz`; it returns 503 until weights pass verification.
Free services can sleep and restart; startup never downloads pretrained weights.
Measure deployed memory before deciding whether a paid plan is needed.

Images are processed in memory and are not written to files or external AI APIs.
One inference runs at a time. No application access logging, no analytics and no
patient identifiers are requested. Hosting infrastructure may still keep its own
operational metadata. Do not upload identifiable medical images to the public demo.

## Tests

Install pytest and httpx, then run `python -m pytest -q test_app.py` after installing
the verified bundle. Preparation additionally requires joblib,
scikit-learn 1.6.1; these are not server runtime dependencies.

