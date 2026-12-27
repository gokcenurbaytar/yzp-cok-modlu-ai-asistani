import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "mock")
MAX_IMAGE_SIZE = (768, 768)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}