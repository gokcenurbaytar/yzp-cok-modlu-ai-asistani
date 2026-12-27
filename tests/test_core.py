import io
import pandas as pd
from PIL import Image

import src.database as db_module
from eval.run_eval import build_benchmark_image
from src.providers import get_provider
from src.vision_tools import (
    assess_image_quality,
    check_field_in_ocr,
    compare_ocr_texts,
    dataframe_to_excel_bytes,
    enhance_contrast_clahe,
    mask_sensitive_info,
    pdf_bytes_to_images,
    rotate_image_90,
)


def _make_sample_image(width: int = 240, height: int = 120) -> Image.Image:
    return Image.new("RGB", (width, height), color="white")


def test_rotate_image_90_swaps_dimensions():
    img = _make_sample_image(240, 120)
    rotated = rotate_image_90(img)
    assert rotated.size == (120, 240)


def test_enhance_contrast_clahe_preserves_size():
    img = _make_sample_image(200, 140)
    enhanced = enhance_contrast_clahe(img)
    assert isinstance(enhanced, Image.Image)
    assert enhanced.size == img.size


def test_assess_image_quality_schema():
    img = build_benchmark_image()
    info = assess_image_quality(img)
    assert info["level"] in {"good", "warn", "bad"}
    assert 0 <= info["score"] <= 100
    assert isinstance(info["sharpness"], str)


def test_mask_sensitive_info_returns_image_and_count():
    img = _make_sample_image(300, 150)
    masked, count = mask_sensitive_info(img)
    assert isinstance(masked, Image.Image)
    assert masked.size == img.size
    assert isinstance(count, int) and count >= 0


def test_pdf_bytes_to_images_reads_multipage_pdf():
    page_1 = _make_sample_image(200, 260)
    page_2 = _make_sample_image(200, 260)
    buf = io.BytesIO()
    page_1.save(buf, format="PDF", save_all=True, append_images=[page_2])

    pages = pdf_bytes_to_images(buf.getvalue(), max_pages=5)
    assert len(pages) == 2
    for label, pil_img in pages:
        assert isinstance(label, str) and len(label) > 0
        assert isinstance(pil_img, Image.Image)


def test_check_field_in_ocr_match_and_mismatch():
    ocr_text = "Ogrenci No: 363425013\nToplam Butce: 450 TL"
    _, ok_match = check_field_in_ocr("363425013", ocr_text)
    _, ok_miss = check_field_in_ocr("999999999", ocr_text)
    assert ok_match is True
    assert ok_miss is False


def test_compare_ocr_texts_detects_differences():
    rows = compare_ocr_texts("Marmara\n450 TL", "Marmara\n500 TL")
    assert isinstance(rows, list)
    assert len(rows) > 0


def test_dataframe_to_excel_bytes_valid_xlsx_header():
    df = pd.DataFrame([{"Alan": "Tutar", "Değer": "450 TL", "OCR": "Onaylı"}])
    xlsx_bytes = dataframe_to_excel_bytes(df, "TestSayfa")
    assert isinstance(xlsx_bytes, bytes)
    assert len(xlsx_bytes) > 0
    assert xlsx_bytes[:2] == b"PK"


def test_mock_provider_handles_text_only():
    provider = get_provider("mock")
    reply = provider.generate("Merhaba", [])
    assert isinstance(reply, str) and len(reply.strip()) > 0


def test_database_session_cache_and_analytics(tmp_path, monkeypatch):
    test_db = tmp_path / "test_assistant.db"
    monkeypatch.setattr(db_module, "DB_PATH", str(test_db))
    db_module.init_db()

    sid = "test0001"
    db_module.ensure_session(sid, "Ornek Oturum", "Serbest Analiz")
    sessions = db_module.list_sessions(limit=10)
    assert any(s["id"] == sid for s in sessions)

    db_module.save_message(
        session_id=sid,
        role="user",
        content="Test sorusu",
        attachments=[],
        timestamp="12:00",
    )
    db_module.save_message(
        session_id=sid,
        role="assistant",
        content="Test yaniti",
        verification=None,
        provider="mock",
        timestamp="12:00",
        from_cache=False,
    )
    messages = db_module.get_session_messages(sid)
    assert len(messages) == 2

    k1 = db_module.compute_cache_key("mock", "Serbest Analiz", "Ayni soru", [])
    k2 = db_module.compute_cache_key("mock", "Serbest Analiz", "Ayni soru", [])
    k3 = db_module.compute_cache_key("mock", "Serbest Analiz", "Farkli soru", [])
    assert k1 == k2
    assert k1 != k3

    db_module.set_cached_response(k1, "mock", "Serbest Analiz", "Onbellek yaniti", is_json=False)
    cached = db_module.get_cached_response(k1)
    assert cached is not None and cached["response_text"] == "Onbellek yaniti"

    stats = db_module.get_analytics_summary()
    assert stats["total_sessions"] >= 1
    assert stats["total_answers"] >= 1
    assert stats["cache_entries"] >= 1

    db_module.clear_cache()
    assert db_module.get_cached_response(k1) is None

    db_module.delete_session(sid)
    assert not any(s["id"] == sid for s in db_module.list_sessions(limit=20))