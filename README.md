# ÇokModlu AI — AI Analiz Stüdyosu

Metin, görsel, çok sayfalı PDF, kamera görüntüsü ve sesli girdileri birlikte işleyen; Tesseract OCR çapraz doğrulaması, OpenCV görüntü ön işleme/gizlilik maskeleme, SQLite kalıcı hafıza ve kota korumalı önbellek sunan çok modlu yapay zeka uygulaması.

## Öne Çıkan Özellikler

- **Çok Modlu Girdi Desteği:** Metin, görsel (PNG, JPG, WEBP), çok sayfalı PDF (6 sayfa sınırı ve otomatik uyarı), canlı kamera çekimi ve mikrofonla sesli soru (audio/wav — sessizlik/RMS kontrolü, otomatik ses seviyesi dengeleme ve teşhis oynatıcısı ile).
- **Üçlü Sağlayıcı Mimarisi:** Gemini (Google Bulut API), Ollama (yerel/çevrimdışı açık kaynak) ve Mock (kotasız test sağlayıcısı) arasında arayüzden anında geçiş.
- **5 Çalışma Modu:**
  - **Serbest Analiz:** Genel görsel/metin soru-cevap
  - **Belge & Tablo:** Pydantic tabanlı yapılandırılmış JSON çıkarımı
  - **Ders Notu:** Başlıklı özet ve 2 çalışma sorusu üretimi
  - **Kod Çözücü:** Hata Özeti, Kök Neden ve Düzeltilmiş Çözüm formatı
  - **Çoklu Karşılaştırma:** İki veya daha fazla görselde ortaklık/fark ve satır satır OCR fark tablosu
- **Halüsinasyon Azaltma & Çift Kanallı Doğrulama:**
  - Tesseract OCR ile bağımsız sayısal ve Türkçe karakter duyarlı yakın (fuzzy) alan eşleştirme
  - Görsel üzerinde doğrulanan sayısal alanların yeşil çerçeve ile işaretlenmesi
  - Fatura/fiş belgelerinde Decimal hassasiyetli Ara Toplam + KDV ≈ Genel Toplam aritmetik tutarlılık denetimi
  - `eval/run_eval.py` ile olgusal ve tuzak (görselde olmayan bilgi) sorularında otomatik doğrulama (Gemini: %100 olgusal doğruluk, %100 halüsinasyon engelleme, %100 OCR uyumu)
- **Görüntü Ön İşleme, Gizlilik & Modern Arayüz:**
  - 90° döndürme, CLAHE kontrast iyileştirme, Laplacian netlik/kalite skoru
  - Bitişik/boşluklu telefon, kimlik/hesap numarası ve e-posta adresleri için gizlilik maskeleme
  - Boyutlandırılabilir Split-View (Dengeli, Geniş Görsel, Geniş Analiz) ve tam ekran belge büyütme (🔍 Büyüt)
- **Kalıcı Hafıza & Kota Korumalı Önbellek:** Sohbet geçmişi, arama, yeniden adlandırma ve yanıt önbelleği SQLite üzerinde; yüklenen belge ve görseller `data/uploads/<session_id>/` altında saklanır.
- **Human-in-the-Loop (HITL) & Dışa Aktarım:** Çıkarılan tablolar `st.data_editor` ile düzenlenip JSON, CSV, Excel (.xlsx) veya oturum Markdown (.md) raporu olarak indirilebilir.
- **Toplu Belge & Raporlar Sekmesi:** Birden fazla belgeyi seçili sağlayıcıyla tek tabloda birleştirme, KPI kartları, mod kullanım dağılımı ve canlı değerlendirme raporu görüntüleme.

## Kurulum ve Çalıştırma

```powershell
# 1. Sanal ortamı oluşturup etkinleştirin
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Ortam değişkenlerini ayarlayın
Copy-Item .env.example .env
# .env dosyasına GEMINI_API_KEY değerinizi ekleyin

# 4. Web arayüzünü başlatın
streamlit run app.py
```

Not: OCR doğrulama ve maskeleme özellikleri için sistemde Tesseract OCR kurulu olması önerilir.

## CLI, Birim Testleri ve Değerlendirme

```bash
# Çekirdek birim testleri (10/10)
python -m pytest -v

# Halüsinasyon ve olgusal doğrulama benchmark raporu
python eval/run_eval.py --provider gemini
python eval/run_eval.py --provider mock

# Komut satırı arayüzü (CLI)
python cli.py --help
python cli.py --image data/test.PNG --prompt "Belgedeki sayisal bilgileri yaz" --provider mock --mode chat
```

## Proje Yapısı

```text
yzp-cok-modlu-ai-asistani/
├── app.py                 # Streamlit Split-View arayüzü (Stüdyo, Toplu Belge, Raporlar)
├── cli.py                 # Komut satırı arayüzü
├── src/
│   ├── config.py          # Ortam değişkenleri ve sağlayıcı yapılandırması
│   ├── providers.py       # Gemini, Ollama ve Mock sağlayıcıları
│   ├── extractor.py       # Pydantic tabanlı yapılandırılmış veri çıkarımı
│   ├── ocr_verifier.py    # Tesseract OCR çift kanallı doğrulama
│   ├── image_utils.py     # Görsel doğrulama ve ön hazırlık
│   ├── vision_tools.py    # PDF->görsel, CLAHE, maskeleme, kutu çizimi, Excel/MD export
│   └── database.py        # SQLite oturum, SHA önbellek ve analitik metrikler
├── eval/
│   ├── run_eval.py        # Olgusal + tuzak soru değerlendirme koşucusu
│   └── EVAL_REPORT.md     # Üretilen doğrulama raporu
├── tests/
│   └── test_core.py       # Çekirdek modül birim testleri
├── .streamlit/config.toml # Koyu tema ve arayüz ayarları
├── .env.example           # Örnek ortam değişkeni şablonu
└── requirements.txt       # Python bağımlılıkları
```

## Gizlilik Notu

`.env`, `data/uploads/` ve yerel SQLite veritabanı (`.db`) dosyaları `.gitignore` ile sürüm kontrolü dışında tutulur. Değerlendirme ve test senaryolarında gerçek kişisel veriler yerine kurmaca örnekler kullanılır.

## Sanal Ortam (`.venv`) Çalıştırma Komutları

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# PowerShell izin hatası verirse önce bunu çalıştırın
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Windows (Aktivasyonsuz doğrudan başlatma)
.venv\Scripts\python.exe -m streamlit run app.py
```

```cmd
:: Windows (CMD)
.venv\Scripts\activate.bat
```

```bash
# macOS / Linux
source .venv/bin/activate
```