"""Download a poster into memory (never saved to disk), preferring Wikimedia's small thumbnail."""
import io
import re

from PIL import Image

from image_search.preprocessing.polite import get

THUMB_WIDTH = 250


def thumb_url(url, width=THUMB_WIDTH):
    """Wikimedia image URL -> URL of a `width`-pixel thumbnail (None if the URL has another shape)."""
    if '/thumb/' in url:
        return re.sub(r'/\d+px-([^/]+)$', rf'/{width}px-\1', url)
    m = re.match(r'(https://upload\.wikimedia\.org/wikipedia/[^/]+)/([0-9a-f]/[0-9a-f]{2})/([^/]+)$', url)
    if not m:
        return None
    base, folder, name = m.groups()
    thumb_name = f'{width}px-{name}' + ('.png' if name.lower().endswith('.svg') else '')
    return f'{base}/thumb/{folder}/{name}/{thumb_name}'


def fetch_image(url):
    """-> (RGB image, 'ok') or (None, reason)."""
    small = thumb_url(url)
    r, status = get(small) if small else (None, 'no_thumb')
    if r is None:
        r, status = get(url)
    if r is None:
        return None, status
    try:
        return Image.open(io.BytesIO(r.content)).convert('RGB'), 'ok'
    except Exception as e:
        return None, f'bad_image_{type(e).__name__}'
