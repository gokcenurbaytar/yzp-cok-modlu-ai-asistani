import io
from typing import Optional
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, GEMINI_MODEL


class KeyValueItem(BaseModel):
    anahtar: str = Field(description="Belgedeki alan adı (ör. Tarih, Toplam Tutar, Öğrenci No)")
    deger: Optional[str] = Field(
        default=None,
        description="Görselde açıkça okunan değer. Görselde yoksa veya okunamıyorsa kesinlikle null bırak.",
    )


class DocumentExtractionResult(BaseModel):
    belge_turu: str = Field(description="Görselin türü (ör. Fiş, Fatura, Akademik Plan, Ders Notu, Ekran Görüntüsü)")
    baslik: Optional[str] = Field(default=None, description="Belgenin ana başlığı; yoksa null")
    ozet: str = Field(description="Görselin içeriğini anlatan 1-2 cümlelik net özet")
    cikarilan_alanlar: list[KeyValueItem] = Field(
        default_factory=list,
        description="Görselden çıkarılan kilit bilgi çiftleri",
    )
    okunamayan_veya_eksik_bilgiler: list[str] = Field(
        default_factory=list,
        description="Görselde bulunmayan, bulanık olan veya emin olunamayan alanların listesi",
    )
    guven_notu: str = Field(description="Modelin okuma kalitesi ve halüsinasyon riski hakkındaki kısa notu")


SYSTEM_INSTRUCTION = """
Sen yüksek doğruluklu bir belge ve görsel analiz asistanısın.
Görevin, verilen görseldeki bilgileri yalnızca görsel kanıtlara dayanarak yapılandırılmış JSON formatında çıkarmaktır.

KRİTİK HALÜSİNASYON ENGELLEME KURALLARI:
1. Görselde açıkça görmediğin veya okuyamadığın HİÇBİR bilgiyi tahmin etme, tamamlama veya uydurma.
2. Emin olmadığın veya belgede yer almayan değerler için ilgili alanı mutlaka null (None) bırak.
3. Kullanıcının promptta özellikle sorduğu ama görselde bulunmayan her bilgiyi (ör. bütçe, tarih, imza) mutlaka 'okunamayan_veya_eksik_bilgiler' listesine ekle ve 'cikarilan_alanlar' içinde değerini null olarak belirt."""


def extract_structured_data(
    image: Image.Image,
    user_prompt: str = "Bu belgedeki tüm önemli bilgileri çıkar.",
) -> DocumentExtractionResult:
    if not GEMINI_API_KEY or "buraya_" in GEMINI_API_KEY:
        raise ValueError("Geçerli bir GEMINI_API_KEY bulunamadı. .env dosyasını kontrol edin.")

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=60000),
    )

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    image_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[image_part, user_prompt],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=DocumentExtractionResult,
            temperature=0.1,
        ),
    )

    return DocumentExtractionResult.model_validate_json(response.text)