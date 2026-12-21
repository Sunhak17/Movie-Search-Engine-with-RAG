from PIL import Image, ImageOps

def open_image(path_or_image):
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return ImageOps.exif_transpose(img).convert('RGB')
