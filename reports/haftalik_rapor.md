# Haftalık güncelleme raporu — 2026-11-28 13:04

**Durum:** TAMAMLANDI (uyarılarla)

## Veri

- football-data: 333 dosya hazır
- transfermarkt: 6 dosya hazır
- Kaynakların son maç tarihleri: {'football-data': '2026-11-25', 'transfermarkt': '2026-05-24'}

## Model

- Eğitim zamanı: 2026-11-16 15:08:47
- Eğitim verisinin son maçı: 2026-11-09

## Canlı performans (eğitimden sonra oynanan maçlar)

- Dönem: 2026-11-09 sonrası → 2026-11-24, 141 maç
- Log-loss 0.9716, Brier 0.5731, accuracy 0.518
- Kapanış oranlarıyla kıyas (141 maç): model 0.9716, piyasa 0.9504, fark +0.0212
- Not: 300 maçtan az; değerler henüz gürültülü.

## Yeniden eğitim

- Gerekçe: gerek yok
- Sonuç: yapılmadı

## Simülasyon tablosu

- sim_predictions_2026-11-28.json + sim_predictions_latest.json (11130 tahmin, referans tarih 2026-11-28)

## Uyarılar

- Elo'su olmayan (son 400 günde maçı olmayan) takımlar tabloya yazılmadı, simülasyon bunlar için kendi formülünü kullanır: ['ucl:Sabah']
