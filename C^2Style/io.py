"""Input canonicalization and result metadata shared by the inference entry."""
import hashlib
import json
from pathlib import Path

from PIL import Image


def file_hash(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def identity(path):
    return dict(path=str(Path(path).resolve()), sha256=file_hash(path))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def canonical_content(path, size):
    """Preserve the original CenterCrop rounding and LANCZOS preprocessing."""
    with Image.open(path) as image:
        image = image.convert('RGB')
        width, height = image.size
        side = min(width, height)
        left, top = int(round((width - side) / 2.0)), int(round((height - side) / 2.0))
        return image.crop((left, top, left + side, top + side)).resize(size, Image.Resampling.LANCZOS)
