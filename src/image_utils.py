from pathlib import Path
from PIL import Image, ImageOps
from src.config import ALLOWED_EXTENSIONS, MAX_IMAGE_SIZE


def validate_and_prepare_image(image_path: str) -> Image.Image:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Görsel bulunamadı: {image_path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen dosya türü: {path.suffix}")

    img = Image.open(path)
    # Telefon çekimlerinde yan dönen EXIF yönünü düzelt
    img = ImageOps.exif_transpose(img)
    # PNG gibi şeffaf kanallı görselleri standart RGB formatına çevir
    if img.mode != "RGB":
        img = img.convert("RGB")
    # Kota ve hız için en-boy oranını bozmadan küçült
    img.thumbnail(MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
    return img