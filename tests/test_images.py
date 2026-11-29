import io

import pytest
from PIL import Image

from sololang_ai.images import InvalidImageError, prepare_image

from .conftest import image_bytes


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_output_is_a_fresh_jpeg() -> None:
    result = prepare_image(image_bytes("PNG"), max_side=2048)

    assert result.media_type == "image/jpeg"
    assert decode(result.data).format == "JPEG"


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "GIF"])
def test_accepts_the_formats_openai_supports(fmt: str) -> None:
    assert prepare_image(image_bytes(fmt), max_side=2048).media_type == "image/jpeg"


def test_large_images_are_shrunk_keeping_proportions() -> None:
    result = prepare_image(image_bytes("PNG", size=(4000, 2000)), max_side=1000)

    assert decode(result.data).size == (1000, 500)


def test_small_images_are_not_enlarged() -> None:
    result = prepare_image(image_bytes("PNG", size=(300, 200)), max_side=2048)

    assert decode(result.data).size == (300, 200)


def test_exif_rotation_is_applied_and_metadata_is_stripped() -> None:
    source = Image.new("RGB", (400, 200), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 degrees clockwise to display
    exif[0x8825] = {1: "N"}  # a GPS block, which must not survive
    buffer = io.BytesIO()
    source.save(buffer, format="JPEG", exif=exif)

    result = decode(prepare_image(buffer.getvalue(), max_side=2048).data)

    assert result.size == (200, 400)  # upright: width and height swapped
    assert len(result.getexif()) == 0


def test_transparent_png_goes_on_white_not_black() -> None:
    buffer = io.BytesIO()
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(buffer, format="PNG")

    pixel = decode(prepare_image(buffer.getvalue(), max_side=2048).data).getpixel((5, 5))

    assert isinstance(pixel, tuple) and min(pixel) > 240


def test_rejects_non_images() -> None:
    with pytest.raises(InvalidImageError) as error:
        prepare_image(b"this is not an image", max_side=2048)
    assert error.value.status_code == 400


def test_rejects_unsupported_formats() -> None:
    with pytest.raises(InvalidImageError) as error:
        prepare_image(image_bytes("BMP"), max_side=2048)
    assert error.value.status_code == 415


def test_rejects_animated_gifs() -> None:
    frames = [Image.new("RGB", (10, 10), color) for color in ("red", "blue")]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:])

    with pytest.raises(InvalidImageError) as error:
        prepare_image(buffer.getvalue(), max_side=2048)
    assert error.value.status_code == 415


def test_rejects_truncated_files() -> None:
    data = image_bytes("PNG", size=(300, 300))

    with pytest.raises(InvalidImageError):
        prepare_image(data[: len(data) // 2], max_side=2048)
