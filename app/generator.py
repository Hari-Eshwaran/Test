import io
import json
import os
import random
import zipfile
from typing import List

from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import numpy as np

from .style_extractor import load_profile


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _render_prompt_image(prompt: str, size=(512, 512)) -> Image.Image:
    img = Image.new('RGB', size, color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 24)
    except Exception:
        font = ImageFont.load_default()
    # wrap text
    margin = 20
    offset = 20
    for line in _wrap_text(prompt, 40):
        draw.text((margin, offset), line, font=font, fill=(240, 240, 240))
        offset += 26
    return img


def _wrap_text(text, width):
    words = text.split()
    lines = []
    cur = ''
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = (cur + ' ' + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _apply_color_grade(img: Image.Image, colors: List[List[int]], strength: float):
    # blend a color overlay using the top dominant color
    if not colors:
        return img
    top = tuple(colors[0])
    overlay = Image.new('RGB', img.size, top)
    return Image.blend(img, overlay, alpha=0.15 * strength)


def _apply_texture_overlay(img: Image.Image, profile_id: str, strength: float):
    # If there are saved thumbs, use them as texture overlays
    profile_dir = os.path.join(os.path.dirname(__file__), '..', 'profiles', profile_id)
    if not os.path.exists(profile_dir):
        return img
    thumbs = [f for f in os.listdir(profile_dir) if f.startswith('thumb_')]
    if not thumbs:
        return img
    tpath = os.path.join(profile_dir, random.choice(thumbs))
    tex = Image.open(tpath).convert('RGB').resize(img.size)
    tex = tex.filter(ImageFilter.GaussianBlur(radius=5))
    return Image.blend(img, tex, alpha=0.25 * strength)


def _add_variation(img: Image.Image, seed: int):
    random.seed(seed)
    enh = ImageEnhance.Brightness(img)
    img = enh.enhance(0.9 + random.random() * 0.3)
    enh2 = ImageEnhance.Color(img)
    img = enh2.enhance(0.9 + random.random() * 0.4)
    # small color jitter
    arr = np.array(img).astype(np.int16)
    jitter = np.random.randint(-8, 9, arr.shape, dtype=np.int16)
    arr = np.clip(arr + jitter, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate_images(prompt: str, profile_id: str, style_strength: float = 0.8, variations: int = 3, backend: str = 'pillow', hf_token: str = None):
    profile = load_profile(profile_id)
    if profile is None:
        raise ValueError('profile not found')

    imgs = []

    if backend == 'sd':
        # defer to Stable Diffusion backend if available
        try:
            from .sd_generator import generate_sd_images
        except Exception as e:
            raise RuntimeError('Stable Diffusion backend not available: ' + str(e))

        # generate PIL images via SD; pass hf_token when provided
        imgs = generate_sd_images(prompt, profile, style_strength=style_strength, variations=variations, use_auth_token=hf_token)
    else:
        # fallback: simple Pillow-based generator
        for i in range(max(1, variations)):
            base = _render_prompt_image(prompt)
            # apply color grade
            img = _apply_color_grade(base, profile.get('dominant_colors', []), style_strength)
            # apply contrast/edge influence
            contrast = 1.0 + (profile.get('edge_density', 0.0) - 0.02) * style_strength * 2.0
            img = ImageEnhance.Contrast(img).enhance(contrast)
            # texture overlay
            img = _apply_texture_overlay(img, profile_id, style_strength)
            # variation
            img = _add_variation(img, seed=random.randint(0, 2**30))
            imgs.append(img)

    # save as zip
    out_path = os.path.join(OUTPUT_DIR, f'{profile_id}_{random.randint(0,99999)}.zip')
    with zipfile.ZipFile(out_path, 'w') as z:
        for idx, im in enumerate(imgs):
            bio = io.BytesIO()
            im.save(bio, format='PNG')
            z.writestr(f'gen_{idx+1}.png', bio.getvalue())

    return out_path
