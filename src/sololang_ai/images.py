"""Prepare an uploaded photo before it is sent to the model.

Every photo is decoded, rotated upright, flattened to RGB, shrunk, and re-encoded as a fresh
JPEG. Re-encoding drops all metadata (including GPS location), makes sure what we send really
is an image, and keeps the cost and size of each model call predictable.
"""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from .llm.types import ImageInput

# The formats OpenAI accepts (HEIC is not supported, so phones must convert before upload).
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}
MAX_PIXELS = 50_000_000


class InvalidImageError(Exception):
    """The upload can't be used; `status_code` is the HTTP status to answer with."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def prepare_image(data: bytes, *, max_side: int) -> ImageInput:
    try:
        opened = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The file is not a readable image.") from exc

    if opened.format not in ALLOWED_FORMATS:
        raise InvalidImageError(
            f"Unsupported image type ({opened.format}). Use JPEG, PNG, WEBP or GIF.", 415
        )
    width, height = opened.size
    if width * height > MAX_PIXELS:
        raise InvalidImageError("The image is too large (over 50 megapixels).", 413)
    if getattr(opened, "is_animated", False):
        raise InvalidImageError("Animated images are not supported.", 415)

    try:
        opened.load()
    except (OSError, SyntaxError) as exc:
        raise InvalidImageError("The image file is damaged or incomplete.") from exc

    upright: Image.Image = ImageOps.exif_transpose(opened) or opened
    image = _to_rgb(upright)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    return ImageInput(data=buffer.getvalue(), media_type="image/jpeg")


def _to_rgb(image: Image.Image) -> Image.Image:
    # Transparent pixels would turn black on a plain convert, so put them on white paper.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")
