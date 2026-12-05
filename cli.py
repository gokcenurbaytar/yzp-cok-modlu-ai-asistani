import argparse
from src.image_utils import validate_and_prepare_image
from src.providers import get_provider
from src.extractor import extract_structured_data
from src.config import DEFAULT_PROVIDER


def main():
    parser = argparse.ArgumentParser(description="Çok Modlu AI Asistanı CLI")
    parser.add_argument("--image", required=True, help="Görsel dosya yolu")
    parser.add_argument("--prompt", default="Bu görselde ne var?", help="Görsel hakkındaki soru")
    parser.add_argument(
        "--provider",
        default=DEFAULT_PROVIDER,
        choices=["mock", "gemini", "ollama"],
        help="Kullanılacak model sağlayıcı",
    )
    parser.add_argument(
        "--mode",
        default="chat",
        choices=["chat", "extract"],
        help="chat: serbest sohbet, extract: yapılandırılmış JSON çıkarımı",
    )
    args = parser.parse_args()

    img = validate_and_prepare_image(args.image)

    if args.mode == "extract":
        try:
            result = extract_structured_data(img, args.prompt)
            print("\n--- YAPILANDIRILMIŞ JSON ÇIKTISI ---")
            print(result.model_dump_json(indent=2))
        except Exception as e:
            print(f"\n[ÇIKARIM HATASI] İşlem tamamlanamadı: {e}")
    else:
        provider = get_provider(args.provider)
        answer = provider.generate(args.prompt, [img])
        print(f"\n--- Sağlayıcı: {args.provider.upper()} ---")
        print(answer)


if __name__ == "__main__":
    main()