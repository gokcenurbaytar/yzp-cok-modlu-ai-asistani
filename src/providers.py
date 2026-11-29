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
            img.save(buf, format="JPEG", quality=85)
            contents.append(
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
            )
        contents.append(prompt)

        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
            )
            return response.text
        except Exception as e:
            return f"[GEMINI API HATASI] Sunucu şu an yanıt veremedi: {e}"


class OllamaProvider(BaseVLMProvider):
    def generate(self, prompt: str, images: list[Image.Image]) -> str:
        image_bytes_list = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            image_bytes_list.append(buf.getvalue())

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": image_bytes_list,
                }
            ],
        )
        return response["message"]["content"]


def get_provider(name: str) -> BaseVLMProvider:
    name = name.lower().strip()
    if name == "mock":
        return MockProvider()
    if name == "gemini":
        return GeminiProvider()
    if name == "ollama":
        return OllamaProvider()
    raise ValueError(f"Bilinmeyen sağlayıcı: {name}")