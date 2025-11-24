import io
import json
import os
import uuid
from collections import Counter

from PIL import Image, ImageFilter
import numpy as np


PROFILES_DIR = os.path.join(os.path.dirname(__file__), "..", "profiles")
os.makedirs(PROFILES_DIR, exist_ok=True)


def _most_common_colors(img: Image.Image, num_colors: int = 3):
    # Resize small to find dominant colors
    small = img.convert('RGB').resize((64, 64))
    arr = np.array(small).reshape(-1, 3)
    # Convert to tuples and count
    tuples = [tuple(c) for c in arr]
    counts = Counter(tuples)
    most = counts.most_common(num_colors)
    return [list(col) for col, _ in most]


def _edge_density(img: Image.Image):
    gray = img.convert('L')
    edges = gray.filter(ImageFilter.FIND_EDGES)
    arr = np.array(edges)
    # consider pixels > 20 as edge
    return float((arr > 20).sum()) / arr.size


def _texture_metric(img: Image.Image):
    gray = np.array(img.convert('L'), dtype=np.float32)
    return float(gray.std())


def create_style_profile(image_bytes_list):
    """Create a simple style profile JSON from a list of image bytes.

    Returns: profile dict with id and metrics.
    """
    images = []
    for b in image_bytes_list:
        images.append(Image.open(io.BytesIO(b)).convert('RGB'))

    # compute average dominant colors across images
    dominants = []
    edge_densities = []
    textures = []
    thumbs = []
    for im in images:
        dominants.extend(_most_common_colors(im, num_colors=1))
        edge_densities.append(_edge_density(im))
        textures.append(_texture_metric(im))
        # thumbnail for preview
        t = im.copy()
        t.thumbnail((256, 256))
        buf = io.BytesIO()
        t.save(buf, format='PNG')
        thumbs.append(buf.getvalue())

    # pick top 3 colors overall
    flat = [tuple(c) for c in dominants]
    from collections import Counter

    # Ensure colors are plain Python ints (not numpy.uint8) so JSON is serializable
    top = [[int(x) for x in c] for c, _ in Counter(flat).most_common(3)]

    profile = {
        'id': str(uuid.uuid4()),
        'dominant_colors': top,
        'edge_density': float(np.mean(edge_densities)),
        'texture': float(np.mean(textures)),
        'num_images': len(images),
    }

    # save profile JSON and thumbnails
    profile_dir = os.path.join(PROFILES_DIR, profile['id'])
    os.makedirs(profile_dir, exist_ok=True)
    with open(os.path.join(profile_dir, 'profile.json'), 'w') as f:
        json.dump(profile, f)

    # save thumbs
    for i, tb in enumerate(thumbs):
        with open(os.path.join(profile_dir, f'thumb_{i}.png'), 'wb') as f:
            f.write(tb)

    return profile


def load_profile(profile_id: str):
    path = os.path.join(PROFILES_DIR, profile_id, 'profile.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)
