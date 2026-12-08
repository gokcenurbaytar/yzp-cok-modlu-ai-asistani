import os
import re
import shutil
import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
except ImportError:
    pytesseract = None


def _configure_tesseract() -> bool:
    """Tesseract kurulum yolunu otomatik bulur."""
    if pytesseract is None:
        return False

    if shutil.which("tesseract"):
        return True

    possible_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True

    return False


def _preprocess_for_ocr(image: Image.Image) -> np.ndarray:
    """OpenCV ile görseli gri tonlama ve eşikleme uygulayarak OCR'a hazırlar."""
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    if max(h, w) < 1400:
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def run_ocr(images: list[Image.Image]) -> dict:
    """Yüklenen görseller üzerinde OpenCV + Tesseract OCR çalıştırır."""
    if not _configure_tesseract():
        return {
            "available": False,
            "text": "",
            "error": "Tesseract OCR kurulu değil (yalnızca Model kanalı aktif).",
        }

    extracted_parts = []
    for idx, img in enumerate(images, start=1):
        processed = _preprocess_for_ocr(img)
        try:
            text = pytesseract.image_to_string(processed, lang="tur+eng", config="--psm 6")
        except Exception:
            text = pytesseract.image_to_string(processed, lang="eng", config="--psm 6")

        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if len(images) > 1:
            extracted_parts.append(f"[Görsel {idx}]\n{cleaned}")
        else:
            extracted_parts.append(cleaned)

    full_text = "\n\n".join(extracted_parts).strip()
    return {
        "available": True,
        "text": full_text,
        "error": None,
    }


def _extract_numeric_tokens(text: str) -> set[str]:
    """Metindeki anlamlı sayı, tarih parçası ve kodları (2+ haneli) çıkarır."""
    normalized = text.replace(",", ".")
    raw_tokens = re.findall(r"\b\d+(?:\.\d+)?\b", normalized)
    return {t for t in raw_tokens if len(t.replace(".", "")) >= 2}


def verify_with_ocr(images: list[Image.Image], model_response: str) -> dict:
    """Model yanıtı ile OCR çıktısını çapraz kontrol edip güven etiketi üretir."""
    ocr_res = run_ocr(images)

    if not ocr_res["available"]:
        return {
            "ocr_available": False,
            "status": "unavailable",
            "confidence_label": "Tek Kanal (OCR Kurulu Değil)",
            "summary": ocr_res["error"],
            "ocr_text": "",
            "matched_numbers": [],
            "unmatched_numbers": [],
        }

    ocr_text = ocr_res["text"]
    if not ocr_text:
        return {
            "ocr_available": True,
            "status": "warning",
            "confidence_label": "Orta Güven (OCR Metin Bulamadı)",
            "summary": "Görselde klasik OCR ile okunabilir metin tespit edilemedi; yanıt yalnızca görsel modele dayanıyor.",
            "ocr_text": "",
            "matched_numbers": [],
            "unmatched_numbers": [],
        }

    ocr_numbers = _extract_numeric_tokens(ocr_text)
    model_numbers = _extract_numeric_tokens(model_response)

    matched = sorted(model_numbers & ocr_numbers)
    unmatched = sorted(model_numbers - ocr_numbers)

    ocr_words = set(re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}", ocr_text.lower()))
    model_words = set(re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}", model_response.lower()))
    word_overlap = len(ocr_words & model_words)

    if unmatched:
        return {
            "ocr_available": True,
            "status": "warning",
            "confidence_label": "Dikkat: Sayısal Çelişki / Doğrulanamayan Değer",
            "summary": f"Model yanıtındaki şu sayılar klasik OCR metninde bulunamadı: {', '.join(unmatched)}",
            "ocr_text": ocr_text,
            "matched_numbers": matched,
            "unmatched_numbers": unmatched,
        }

    if matched:
        return {
            "ocr_available": True,
            "status": "verified",
            "confidence_label": "Yüksek Güven (Çift Kanal Doğrulandı)",
            "summary": f"Model ve OCR kanalları uyumlu. Doğrulanan sayısal değerler: {', '.join(matched)}",
            "ocr_text": ocr_text,
            "matched_numbers": matched,
            "unmatched_numbers": [],
        }

    if word_overlap >= 2:
        return {
            "ocr_available": True,
            "status": "verified",
            "confidence_label": "Yüksek Güven (Çift Kanal Doğrulandı)",
            "summary": "Model yanıtı ile OCR metni arasında çelişki tespit edilmedi.",
            "ocr_text": ocr_text,
            "matched_numbers": [],
            "unmatched_numbers": [],
        }

    return {
        "ocr_available": True,
        "status": "verified",
        "confidence_label": "Orta-Yüksek Güven (Çelişki Yok)",
        "summary": "OCR metni okundu; doğrudan sayısal çelişki bulunmadı.",
        "ocr_text": ocr_text,
        "matched_numbers": [],
        "unmatched_numbers": [],
    }