import io
import os
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from .style_extractor import create_style_profile, load_profile
from .generator import generate_images


app = FastAPI(title="Style Extractor + Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# serve static demo UI
static_dir = os.path.join(os.path.dirname(__file__), '..', 'static')
if os.path.exists(static_dir):
    # Mount static files under /static to avoid shadowing API routes
    app.mount('/static', StaticFiles(directory=static_dir), name='static')

    # Serve the demo index at `/` explicitly so API endpoints are not blocked.
    @app.get('/', include_in_schema=False)
    def serve_index():
        index_path = os.path.join(static_dir, 'index.html')
        return FileResponse(index_path)


@app.post('/profiles/create')
async def profiles_create(images: List[UploadFile] = File(...)):
    # Accept 3-5 images
    if not (1 <= len(images) <= 10):
        raise HTTPException(status_code=400, detail='Upload between 1 and 10 images')

    image_bytes = []
    for f in images:
        contents = await f.read()
        image_bytes.append(contents)

    profile = create_style_profile(image_bytes)
    return JSONResponse(profile)


@app.get('/profiles/{profile_id}')
def get_profile(profile_id: str):
    p = load_profile(profile_id)
    if not p:
        raise HTTPException(status_code=404, detail='Profile not found')
    return JSONResponse(p)


@app.post('/generate')
async def generate(prompt: str, profile_id: str, style_strength: float = 0.8, variations: int = 3, backend: str = 'pillow', hf_token: str = None):
    if not (0.0 <= style_strength <= 1.0):
        raise HTTPException(status_code=400, detail='style_strength must be between 0 and 1')
    try:
        zip_path = generate_images(prompt, profile_id, float(style_strength), int(variations), backend=backend, hf_token=hf_token)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/sd/check')
def sd_check(hf_token: str = None, model_id: str = None):
    """Check whether the Stable Diffusion pipeline can be instantiated with the given token/model.

    Use this to validate `HUGGINGFACE_TOKEN` and model id before attempting generation.
    """
    try:
        from . import sd_generator
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'diffusers/torch not installed: {e}')

    ok, msg = sd_generator.check_pipeline(model_id=model_id, use_auth_token=hf_token)
    if not ok:
        raise HTTPException(status_code=500, detail=msg)
    return JSONResponse({'ok': True, 'message': msg})

    return FileResponse(zip_path, media_type='application/zip', filename=os.path.basename(zip_path))
