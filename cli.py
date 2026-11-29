import argparse
from src.image_utils import validate_and_prepare_image
from src.providers import get_provider
from src.config import DEFAULT_PROVIDER


def main():
    parser = argparse.ArgumentParser(description="Çok Modlu AI Asistanı CLI")
    parser.add_argument("--image", required=True, help="Görsel dosya yolu")
    parser.add_argument("--prompt", required=True, help="Görsel hakkındaki soru")
    parser.add_argument(
        "--provider",
        default=DEFAULT_PROVIDER,
        choices=["mock", "gemini", "ollama"],
        help="Kullanılacak model sağlayıcı",
    )
    args = parser.parse_args()

    img = validate_and_prepare_image(args.image)
    provider = get_provider(args.provider)
    answer = provider.generate(args.prompt, [img])

    print(f"\n--- Sağlayıcı: {args.provider.upper()} ---")
    print(answer)


if __name__ == "__main__":
    main()