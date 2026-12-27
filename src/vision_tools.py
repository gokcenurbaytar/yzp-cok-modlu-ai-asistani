import difflib
import io
import re
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.ocr_verifier import _configure_tesseract

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import pypdfium2 as pdfium
except ImportError:
    pdfium = None


def pdf_bytes_to_images(pdf_bytes: bytes, max_pages: int = 8) -> list[tuple[str, Image.Image]]:
    """PDF sayfalarını yüksek çözünürlüklü RGB PIL görsellerine çevirir."""
    if pdfium is None:
        raise RuntimeError("PDF desteği için 'pip install pypdfium2' kurulumu gereklidir.")

    pdf = pdfium.PdfDocument(pdf_bytes)
    pages: list[tuple[str, Image.Image]] = []
    try:
        total = min(len(pdf), max_pages)
        for idx in range(total):
            page = pdf[idx]
            bitmap = page.render(scale=2.0)
            pil_img = bitmap.to_pil().convert("RGB")
            pages.append((f"Sayfa {idx + 1}", pil_img))
            page.close()
    finally:
        pdf.close()
    return pages


def assess_image_quality(image: Image.Image) -> dict:
    """OpenCV Laplacian varyansı ve parlaklık analizi ile görsel kalitesini ölçer."""
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    score = min(99, max(20, int((lap_var / 200.0) * 100)))

    if lap_var >= 110:
        sharpness = "Net"
        level = "good"
    elif lap_var >= 45:
        sharpness = "Orta"
        level = "warn"
    else:
        sharpness = "Bulanık"
        level = "bad"

    warnings = []
    if sharpness == "Bulanık":
        warnings.append("Görsel bulanık; OCR doğruluğu düşebilir.")
    if brightness < 60:
        warnings.append("Görsel karanlık; Kontrast aracını kullanabilirsin.")

    return {
        "score": score,
        "sharpness": sharpness,
        "level": level,
        "warning": " ".join(warnings) if warnings else None,
    }


def rotate_image_90(image: Image.Image) -> Image.Image:
    """Görseli saat yönünde 90 derece döndürür."""
    return image.rotate(-90, expand=True)


def enhance_contrast_clahe(image: Image.Image) -> Image.Image:
    """OpenCV LAB uzayında CLAHE uygulayarak soluk belgeleri netleştirir."""
    rgb = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)

    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    result_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(result_rgb)


def _ocr_word_boxes(image: Image.Image) -> list[dict]:
    """Tesseract ile kelime bazlı konum kutularını döndürür."""
    if pytesseract is None or not _configure_tesseract():
        return []

    rgb = np.array(image.convert("RGB"))
    try:
        data = pytesseract.image_to_data(
            rgb, lang="tur+eng", config="--psm 6", output_type=pytesseract.Output.DICT
        )
    except Exception:
        data = pytesseract.image_to_data(
            rgb, lang="eng", config="--psm 6", output_type=pytesseract.Output.DICT
        )

    boxes = []
    for i in range(len(data.get("text", []))):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if conf < 20:
            continue
        boxes.append(
            {
                "text": word,
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "w": int(data["width"][i]),
                "h": int(data["height"][i]),
                "conf": conf,
            }
        )
    return boxes


def mask_sensitive_info(image: Image.Image) -> tuple[Image.Image, int]:
    """Uzun kimlik/öğrenci/telefon numaralarını ve e-postaları OpenCV ile bulanıklaştırır."""
    canvas = np.array(image.convert("RGB")).copy()
    boxes = _ocr_word_boxes(image)
    masked_count = 0

    for b in boxes:
        token = b["text"]
        digits_only = re.sub(r"[\s\-\(\)\.+]", "", token)
        is_long_number = bool(re.fullmatch(r"\d{7,}", digits_only))
        is_email = bool(re.search(r"[^@\s]+@[^@\s]+\.[^@\s]+", token))

        if is_long_number or is_email:
            pad = 4
            x1 = max(0, b["x"] - pad)
            y1 = max(0, b["y"] - pad)
            x2 = min(canvas.shape[1], b["x"] + b["w"] + pad)
            y2 = min(canvas.shape[0], b["y"] + b["h"] + pad)

            roi = canvas[y1:y2, x1:x2]
            if roi.size > 0:
                canvas[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (100, 116, 139), 1)
                masked_count += 1

    return Image.fromarray(canvas), masked_count


def draw_verification_boxes(
    image: Image.Image, matched_numbers: list[str]
) -> tuple[Image.Image, int]:
    """Doğrulanan sayısal alanların etrafına yazıyı kapatmayan ince zümrüt çerçeve çizer."""
    canvas = np.array(image.convert("RGB")).copy()
    boxes = _ocr_word_boxes(image)
    targets = set(matched_numbers or [])
    drawn = 0

    if not targets:
        return image, 0

    for b in boxes:
        normalized = b["text"].replace(",", ".")
        nums_in_word = set(re.findall(r"\d+(?:\.\d+)?", normalized))
        if nums_in_word & targets:
            pad = 3
            x1 = max(0, b["x"] - pad)
            y1 = max(0, b["y"] - pad)
            x2 = min(canvas.shape[1], b["x"] + b["w"] + pad)
            y2 = min(canvas.shape[0], b["y"] + b["h"] + pad)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 185, 129), 2)
            drawn += 1

    return Image.fromarray(canvas), drawn


def _normalize_tr(text: str) -> str:
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return text.translate(table).lower()


def check_field_in_ocr(value: str, ocr_text: str) -> tuple[str, bool]:
    """Tablodaki tek bir alan değerinin klasik OCR metniyle uyumluluğunu kontrol eder."""
    if not ocr_text or not value:
        return "—", False

    val_norm = _normalize_tr(str(value)).replace(",", ".")
    ocr_norm = _normalize_tr(ocr_text).replace(",", ".")

    nums = re.findall(r"\d+(?:\.\d+)?", val_norm)
    if nums:
        if all(n in ocr_norm for n in nums):
            return "✓ Uyumlu", True
        return "! Kontrol", False

    words = [w for w in re.findall(r"[a-z]{3,}", val_norm)]
    if not words:
        return "✓ Uyumlu" if val_norm.strip() in ocr_norm else "—", val_norm.strip() in ocr_norm

    matched_words = sum(1 for w in words if w in ocr_norm)
    if matched_words / len(words) >= 0.5:
        return "✓ Uyumlu", True
    return "~ Kısmi", False


def compare_ocr_texts(text_a: str, text_b: str) -> list[dict]:
    """İki görselin OCR metinlerini satır bazında kıyaslar."""
    lines_a = [ln.strip() for ln in text_a.splitlines() if ln.strip()]
    lines_b = [ln.strip() for ln in text_b.splitlines() if ln.strip()]
    diff_rows = []

    for line in difflib.ndiff(lines_a, lines_b):
        if line.startswith("- "):
            diff_rows.append({"Durum": "1. Görselde Var", "Metin": line[2:]})
        elif line.startswith("+ "):
            diff_rows.append({"Durum": "2. Görselde Var", "Metin": line[2:]})
        elif line.startswith("  "):
            diff_rows.append({"Durum": "Ortak", "Metin": line[2:]})

    return diff_rows


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Veriler") -> bytes:
    """DataFrame tablosunu indirilebilir Excel (.xlsx) dosyasına çevirir."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()


def session_to_markdown(session_id: str, messages: list[dict]) -> str:
    """Aktif oturumdaki analizleri indirilebilir Markdown raporuna dönüştürür."""
    lines = [f"# ÇokModlu AI — Analiz Raporu (#{session_id})", ""]
    for msg in messages:
        role = "Kullanıcı" if msg["role"] == "user" else "ÇokModlu AI"
        lines.append(f"## {role} ({msg.get('timestamp', '')})")
        if msg.get("attachments"):
            lines.append(f"- **Ekler:** {', '.join(msg['attachments'])}")
        if msg.get("extraction"):
            data = msg["extraction"]
            lines.append(f"- **Belge Türü:** {data.get('belge_turu', '-')}")
            lines.append(f"- **Başlık:** {data.get('baslik') or '-'}")
            lines.append(f"- **Özet:** {data.get('ozet', '')}")
            fields = data.get("cikarilan_alanlar") or []
            if fields:
                lines.append("")
                lines.append("| Alan | Değer |")
                lines.append("| :--- | :--- |")
                for f in fields:
                    lines.append(f"| {f['anahtar']} | {f['deger']} |")
        else:
            lines.append(msg.get("content", ""))

        ver = msg.get("verification")
        if ver:
            lines.append(
                f"\n> **Doğrulama:** {ver.get('confidence_label', '')} — {ver.get('summary', '')}"
            )
        lines.append("")
    return "\n".join(lines)