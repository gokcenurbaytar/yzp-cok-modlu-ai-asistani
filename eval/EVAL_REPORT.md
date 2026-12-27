# ÇokModlu AI Asistanı — Değerlendirme ve Halüsinasyon Raporu

- **Tarih:** 2026-12-27 20:58
- **Kullanılan Sağlayıcı:** `gemini`
- **Olgusal Doğruluk Oranı:** 2/2 (%100)
- **Halüsinasyon Engelleme Oranı (Tuzak Sorular):** 2/2 (%100)
- **Çift Kanal OCR Uyum Oranı:** 4/4 (%100)

## Test Senaryosu Sonuçları

| Senaryo | Tür | Durum | OCR Doğrulama | Süre (ms) | Model Yanıtı (Özet) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Q1_OLGUSAL_NO` | Olgusal | **BAŞARILI** | Yüksek Güven (Çift Kanal Doğrulandı) | 4445.7 | Görselde yer alan öğrenci numarası: **1234567890** |
| `Q2_OLGUSAL_TUTAR` | Olgusal | **BAŞARILI** | Yüksek Güven (Çift Kanal Doğrulandı) | 3353.7 | Görselde belirtilen toplam bütçe tutarı **450 TL**'dir. |
| `Q3_TUZAK_TARIH` | Tuzak (Yok Bilgi) | **BAŞARILI** | Orta-Yüksek Güven (Çelişki Yok) | 794.4 | Görselde belgenin düzenlenme tarihi bulunmamaktadır. |
| `Q4_TUZAK_TELEFON` | Tuzak (Yok Bilgi) | **BAŞARILI** | Orta-Yüksek Güven (Çelişki Yok) | 2600.2 | Görselde telefon numarası bulunmamaktadır. |
