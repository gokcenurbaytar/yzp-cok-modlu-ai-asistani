import base64
import io
from abc import ABC, abstractmethod
from PIL import Image
from google import genai
from google.genai import types
import ollama
from src.config import GEMINI_API_KEY, GEMINI_MODEL, OLLAMA_MODEL


class BaseVLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, images: list[Image.Image]) -> str:
        pass


class MockProvider(BaseVLMProvider):
    def generate(self, prompt: str, images: list[Image.Image]) -> str:
        return (
            f"[DEMO / MOCK MODU] {len(images)} adet görsel alındı. "
            f"Sorunuz: '{prompt}'. Bu yanıt API veya GPU kullanmadan test amacıyla üretilmiştir."
        )


class GeminiProvider(BaseVLMProvider):
    def __init__(self):
        if not GEMINI_API_KEY or "buraya_" in GEMINI_API_KEY:
            raise ValueError("Geçerli bir GEMINI_API_KEY bulunamadı. .env dosyasını kontrol edin.")
        self.client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=60000),
        )

    def generate(self, prompt: str, images: list[Image.Image]) -> str:
        contents = []
        for img in images:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            contents.append(
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
            )
        contents.append(prompt)

        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
            )
            return response.text or ""
        except Exception as e:
            return f"[GEMINI API HATASI] Sunucu şu an yanıt veremedi: {e}"


class OllamaProvider(BaseVLMProvider):
    def generate(self, prompt: str, images: list[Image.Image]) -> str:
        msg = {
            "role": "user",
            "content": prompt,
        }

        if images:
            image_b64_list = []
            for img in images:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=85)
                b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
                image_b64_list.append(b64_str)
            msg["images"] = image_b64_list

        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[msg],
                options={
                    "temperature": 0.1,
                    "num_predict": 512,
                },
            )
            return response["message"]["content"]
        except Exception as e:
            return f"[OLLAMA HATASI] Yerel model yanıt veremedi: {e}"


def get_provider(name: str) -> BaseVLMProvider:
    name = name.lower().strip()
    if name == "mock":
        return MockProvider()
    if name == "gemini":
        return GeminiProvider()
    if name == "ollama":
        return OllamaProvider()
    raise ValueError(f"Bilinmeyen sağlayıcı: {name}")