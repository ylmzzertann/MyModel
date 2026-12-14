# Haftalık güncelleme raporu — 2026-12-14 10:00

**Durum:** TAMAMLANDI (uyarılarla)

## Veri

- football-data: 333 dosya hazır
- transfermarkt: 6 dosya hazır
- Kaynakların son maç tarihleri: {'football-data': '2026-12-09', 'transfermarkt': '2026-05-24'}

## Model

- Eğitim zamanı: 2026-11-29 09:26:21
- Eğitim verisinin son maçı: 2026-11-24

## Canlı performans (eğitimden sonra oynanan maçlar)

- Dönem: 2026-11-24 sonrası → 2026-12-07, 295 maç
- Log-loss 1.0172, Brier 0.6083, accuracy 0.475
- Kapanış oranlarıyla kıyas (295 maç): model 1.0172, piyasa 0.9873, fark +0.0299
- Not: 300 maçtan az; değerler henüz gürültülü.

## Yeniden eğitim

- Gerekçe: gerek yok
- Sonuç: yapılmadı

## Simülasyon tablosu

- sim_predictions_2026-12-14.json + sim_predictions_latest.json (27360 tahmin, referans tarih 2026-12-14)

## Uyarılar

- Elo'su olmayan (son 400 günde maçı olmayan) takımlar tabloya yazılmadı, simülasyon bunlar için kendi formülünü kullanır: ['ucl:Sabah', 'uecl:Borac B.Luka', 'uecl:Riga FC', 'uecl:Inter Escaldes', 'uecl:CSKA Sofia', 'uecl:Kauno Žalgiris', 'uecl:Iberia 1999', 'uecl:Egnatia', "uel:H.Be'er Sheva", 'uel:Levski Sofia', 'uel:Ararat-Armenia', 'uel:Torreense']
