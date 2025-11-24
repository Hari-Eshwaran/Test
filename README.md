# Style Transfer App (FastAPI)

This project provides a lightweight FastAPI app that demonstrates a "style extractor" and "style-applied image generator" pipeline. It is a simplified, local implementation that uses image processing (Pillow + NumPy) to build a "User Style Profile" from 3–5 user images and then generates stylized images from a text prompt combined with that profile.

Features
- Upload 3–5 images to create a `User Style Profile` (dominant colors, texture metrics)
- Generate images from a prompt + style profile with a `style_strength` slider and multiple variations
- Simple static UI for quick testing

Limitations
- This is a lightweight, deterministic approach using simple image processing to emulate "style". It is not a neural style-transfer or diffusion-based generator. To integrate advanced generative models, replace the generator logic in `app/generator.py` with calls to your model (e.g., Stable Diffusion, a style-transfer network, or external API).

Quick start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the app:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

3. Open the demo UI in your browser:

http://localhost:8000/

API endpoints
- `POST /profiles/create` - Upload 3–5 images as multipart form data (`images` field). Returns a `profile_id`.
- `GET /profiles/{profile_id}` - Retrieve the stored profile JSON.
- `POST /generate` - JSON body: `prompt` (str), `profile_id` (str), `style_strength` (0.0-1.0), `variations` (int). Returns a ZIP file with generated images.

Files of interest
- `app/main.py` - FastAPI application and endpoints
- `app/style_extractor.py` - Creates style profile from images
- `app/generator.py` - Generates stylized images using the profile
- `static/index.html` - Minimal UI for testing

If you want, I can add a Dockerfile, expand the UI, or plug in a neural generator backend. Which would you like next?

Stable Diffusion (optional)
--------------------------------
If you want higher-quality, neural-generated outputs you can enable the Stable Diffusion backend. This project contains an optional `app/sd_generator.py` which uses Hugging Face `diffusers`.

Quick notes to enable SD backend:

- Install PyTorch and Diffusers (platform-specific). Example (Linux + CUDA 11.8):

```bash
# install torch for your CUDA version - example only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install diffusers[torch] transformers accelerate safetensors
```

- Set your Hugging Face token as environment variable `HUGGINGFACE_TOKEN` or set `SD_MODEL_ID` to a local model id. Example:

```bash
# Set your token in the shell (do NOT commit this value to source control)
export HUGGINGFACE_TOKEN="hf_xxx"
export SD_MODEL_ID="runwayml/stable-diffusion-v1-5"
```

Security note:
- Do not paste or commit your Hugging Face token into files in this repository. The demo UI supports sending a token in the request for ephemeral use (only use this against a local server you trust). Prefer setting `HUGGINGFACE_TOKEN` as an environment variable on the machine running the server.

- Use the SD backend by passing `backend=sd` to the `/generate` endpoint (or add it to the demo query):

```bash
curl -X POST "http://localhost:8000/generate?prompt=An+oil+painting&profile_id=<ID>&style_strength=0.8&variations=2&backend=sd" --output gen.zip
```

Notes and caveats:
- Running Stable Diffusion locally typically requires a GPU and correct PyTorch build.
- If `diffusers`/`torch` are not installed or `HUGGINGFACE_TOKEN` is missing (for gated models), the API will return an error explaining what's missing.
- You can also use external APIs (Stability.ai or Replicate) instead of local models; I can add an API-backed generator if you prefer.
