import os
import io
import tempfile
from typing import List

from PIL import Image

try:
    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
except Exception:
    torch = None


def _get_pipeline(model_id: str = None, use_auth_token: str = None):
    if torch is None:
        raise RuntimeError('PyTorch/diffusers not installed. Install extra dependencies to use SD backend.')

    model = model_id or os.environ.get('SD_MODEL_ID') or 'runwayml/stable-diffusion-v1-5'
    token = use_auth_token or os.environ.get('HUGGINGFACE_TOKEN')

    # Use CPU when GPU not available; for GPU, user should install proper torch with CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load pipeline; allow passing auth token for private models
    pipe = StableDiffusionPipeline.from_pretrained(
        model,
        torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
        use_auth_token=token,
    )

    # better scheduler (optional)
    try:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    except Exception:
        pass

    pipe = pipe.to(device)

    # Enable attention slicing to lower memory on limited GPUs/CPU
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass

    # If running on CPU, enable CPU offload if available to reduce memory
    try:
        if device == 'cpu':
            pipe.enable_model_cpu_offload()
    except Exception:
        pass
    return pipe


def check_pipeline(model_id: str = None, use_auth_token: str = None):
    """Attempt to instantiate the pipeline to validate token/model availability.

    Returns: (True, message) on success or (False, error_message) on failure.
    """
    try:
        _get_pipeline(model_id=model_id, use_auth_token=use_auth_token)
        return True, 'Pipeline loaded successfully'
    except Exception as e:
        return False, str(e)


def generate_sd_images(prompt: str, profile: dict, style_strength: float = 0.8, variations: int = 3, model_id: str = None, guidance_scale: float = 7.5, use_auth_token: str = None):
    """Generate images using Stable Diffusion pipeline. Returns list of PIL Images.

    Notes:
    - `profile` is available to condition generation; for now it's used to craft an augmented prompt (color hints).
    - This function expects diffusers & torch installed and (optionally) `HUGGINGFACE_TOKEN` set.
    """
    pipe = _get_pipeline(model_id=model_id, use_auth_token=use_auth_token)

    # Build an augmented prompt using dominant colors or texture hints
    aug = ''
    if profile:
        colors = profile.get('dominant_colors', [])
        if colors:
            # append color adjectives
            cols = ', '.join([f'rgb({c[0]},{c[1]},{c[2]})' for c in colors[:2]])
            aug += f', color palette: {cols}'
        tex = profile.get('texture')
        if tex:
            aug += f', textured, grain level {round(tex,1)}'

    full_prompt = prompt + aug

    images = []
    # Use a deterministic seed per variation for reproducibility
    for i in range(max(1, variations)):
        generator = None
        try:
            generator = torch.Generator(device=pipe.device).manual_seed((i + 1) * 12345)
        except Exception:
            generator = None

        result = pipe(full_prompt, num_inference_steps=25, guidance_scale=guidance_scale, generator=generator)
        img = result.images[0]
        images.append(img)

    return images
