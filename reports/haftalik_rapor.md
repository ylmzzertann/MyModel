# Haftalık güncelleme raporu — 2026-11-30 10:57

**Durum:** TAMAMLANDI (uyarılarla)

## Veri

- football-data: 333 dosya hazır
- transfermarkt: 6 dosya hazır
- Kaynakların son maç tarihleri: {'football-data': '2026-11-29', 'transfermarkt': '2026-05-24'}

## Model

- Eğitim zamanı: 2026-11-29 09:26:21
- Eğitim verisinin son maçı: 2026-11-24

## Canlı performans (eğitimden sonra oynanan maçlar)

- Dönem: 2026-11-24 sonrası → 2026-11-29, 90 maç
- Log-loss 1.0498, Brier 0.6339, accuracy 0.467
- Not: 300 maçtan az; değerler henüz gürültülü.

## Yeniden eğitim

- Gerekçe: gerek yok
- Sonuç: yapılmadı

## Simülasyon tablosu

- sim_predictions_2026-11-30.json + sim_predictions_latest.json (30495 tahmin, referans tarih 2026-11-30)

## Uyarılar

- Elo'su olmayan (son 400 günde maçı olmayan) takımlar tabloya yazılmadı, simülasyon bunlar için kendi formülünü kullanır: ['ucl:Sabah']
