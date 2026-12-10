from PIL import Image, ImageOps


def open_image(path_or_image):
    """File path or PIL image -> upright RGB image (phone photos carry their rotation in EXIF)."""
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return ImageOps.exif_transpose(img).convert('RGB')
