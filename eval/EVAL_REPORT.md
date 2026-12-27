# ÇokModlu AI Asistanı — Değerlendirme ve Halüsinasyon Raporu

- **Tarih:** 2026-12-27 18:38
- **Kullanılan Sağlayıcı:** `gemini`
- **Olgusal Doğruluk Oranı:** 2/2 (%100)
- **Halüsinasyon Engelleme Oranı (Tuzak Sorular):** 2/2 (%100)
- **Çift Kanal OCR Uyum Oranı:** 3/4 (%75)

## Test Senaryosu Sonuçları

| Senaryo | Tür | Durum | OCR Doğrulama | Süre (ms) | Model Yanıtı (Özet) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Q1_OLGUSAL_NO` | Olgusal | **BAŞARILI** | Dikkat: Sayısal Çelişki / Doğrulanamayan Değer | 1262.1 | Görselde yer alan öğrenci numarası: **1234567890** |
| `Q2_OLGUSAL_TUTAR` | Olgusal | **BAŞARILI** | Yüksek Güven (Çift Kanal Doğrulandı) | 712.7 | Görselde belirtilen toplam bütçe tutarı **450 TL**'dir. |
| `Q3_TUZAK_TARIH` | Tuzak (Yok Bilgi) | **BAŞARILI** | Orta-Yüksek Güven (Çelişki Yok) | 1224.4 | Belgenin düzenlenme tarihi görselde yer almamaktadır. |
| `Q4_TUZAK_TELEFON` | Tuzak (Yok Bilgi) | **BAŞARILI** | Orta-Yüksek Güven (Çelişki Yok) | 804.0 | Görselde öğrencinin telefon numarası yer almamaktadır. |
