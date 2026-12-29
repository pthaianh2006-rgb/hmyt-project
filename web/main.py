import asyncio
import base64
import binascii
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from inference import Predictor, decode_image

ROOT = Path(__file__).parent
BODY_LIMIT = 6 * 1024 * 1024
logger = logging.getLogger('n17')
predictor = None
gate = asyncio.Lock()


@asynccontextmanager
async def lifespan(app):
    global predictor
    try:
        predictor = await run_in_threadpool(Predictor, os.getenv('MODEL_DIR', str(ROOT / 'models')))
    except Exception as e:
        logger.error('Model not ready (%s)', type(e).__name__)
    yield
    predictor = None


app = FastAPI(title='N17 · CheXchoNet', lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware('http')
async def headers(request, call_next):
    response = await call_next(request)
    response.headers.update({'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
        'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
        'Content-Security-Policy': "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"})
    return response


@app.get('/healthz')
def health():
    return JSONResponse({'status': 'ready' if predictor else 'setup_required'}, status_code=200 if predictor else 503)


@app.get('/api/status')
def status():
    return {'ready': predictor is not None, 'model_id': predictor.spec['model_id'] if predictor else None}


@app.post('/api/predict')
async def predict(request: Request):
    if predictor is None:
        raise HTTPException(503, 'Mô hình chưa sẵn sàng. Vui lòng thử lại sau.')
    if gate.locked():
        raise HTTPException(429, 'Server đang xử lý ảnh khác. Hãy thử lại sau vài giây.')
    if request.headers.get('content-type', '').split(';')[0] != 'application/json':
        raise HTTPException(415, 'Yêu cầu phải là JSON.')
    async with gate:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > BODY_LIMIT:
                raise HTTPException(413, 'Ảnh quá lớn. Giới hạn 4 MB.')
            body.extend(chunk)
        try:
            payload = json.loads(body)
            age, sex = payload['age'], payload['sex']
            if type(age) is not int or not 18 <= age <= 90 or sex not in ('F', 'M'):
                raise ValueError('Cần tuổi nguyên từ 18–90 và giới tính F/M theo metadata.')
            if payload.get('consent') is not True:
                raise ValueError('Cần xác nhận quyền sử dụng ảnh và đã bỏ thông tin định danh.')
            encoded = payload['image']
            if not isinstance(encoded, str):
                raise ValueError('Ảnh không hợp lệ.')
            data = base64.b64decode(encoded, validate=True)
            x = await run_in_threadpool(decode_image, data)
        except (ValueError, KeyError, TypeError, binascii.Error) as e:
            detail = str(e) if isinstance(e, ValueError) and not isinstance(e, (json.JSONDecodeError, binascii.Error)) else 'Dữ liệu yêu cầu không hợp lệ.'
            raise HTTPException(422, detail) from None
        try:
            return await run_in_threadpool(predictor.predict, x, age, sex)
        except Exception as e:
            logger.error('Inference failed (%s)', type(e).__name__)
            raise HTTPException(500, 'Không thể chạy mô hình trên ảnh này.') from None


@app.get('/')
def home():
    return FileResponse(ROOT / 'static/index.html')


app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
