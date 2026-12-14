# DEVAM — yeni oturum için durum devri

**Son güncelleme: 14.12.2026.** Yeni bir oturuma başlarken ilk bu dosyayı oku. Projenin ne olduğu ve nasıl çalıştığı [README.md](README.md), simülasyona bağlama rehberi [ENTEGRASYON.md](ENTEGRASYON.md) dosyasında.

## Tek paragrafta proje

Avrupa futbolu maç sonucu tahmin modeli. 27 ligin 2008'den bugüne maçları (football-data.co.uk) ve UEFA maçları + oyuncu verisi (Transfermarkt veri seti) ile eğitiliyor. Çıktı iki türlü: kazanma/beraberlik/kaybetme olasılıkları ve tam skor dağılımı. Model üç parçanın topluluğu: XGBoost, Lojistik Regresyon ve Poisson skor modeli. Haftalık bir Windows görevi veriyi indirip takım durumlarını yeniliyor, performansı ölçüyor, gerektiğinde modeli yeniden eğitiyor ve simülasyon için tahmin tablosu üretiyor.

**29.11.2026'da model değişti: oyuncu bazlı özellikler modelden çıkarıldı.** Gerekçe aşağıda, "Oyuncu verisi çöktü" bölümünde. Bu bir iyileştirme değil, hasar kontrolü.

## Şu anki durum (14.12.2026)

| | |
|---|---|
| Üretim modeli | 29.11.2026'da elle eğitildi, **oyuncu verisi olmadan**, 12 özellik |
| Sözleşme hash'i | `a928508ab9e9470e1dd3974f7e5207f9aa6970e9f7fe22733faba5524390311a` |
| Önceki model | `models/arsiv/2026-11-29_0430/` (16.11 tarihli, oyuncu verili, 18 özellik) |
| Maç verisi | 09.12.2026'ya kadar güncel; eğitim verisinin son maçı 24.11.2026 |
| Oyuncu verisi | **Kullanılmıyor** (kaynak 28.06.2026'da donmuş) |
| Simülasyon tablosu | `exports/sim_predictions_latest.json`, referans tarih 14.12.2026, **27.360 tahmin** (2,1 MB) — 30.11'de kataloğun tamamına açıldı, 06.12'de simülasyonun 2026-27 kadrolarıyla yeniden üretildi; ikisi de aşağıda |
| Haftalık görev | Kurulu ve çalışıyor. Son çalışma 14.12 10:00 (sonuç 2 = uyarı), sonraki **21.12.2026 09:00** |
| Model kalitesi | CV ölçütü 0.96081 · test log-loss 0.9919 (tüm maçlar), 0.9551 (UEFA) |

Seçilen özellik grupları: `base` + `shots` + `goals_form` + `market` (12 özellik). Topluluk ağırlıkları 0.15 XGBoost / 0.15 LogReg / 0.70 Poisson, T = 0.92846, Dixon-Coles ρ = −0.02997. Önceki modelde ağırlıklar 0.45 / 0.25 / 0.30'du; oyuncu değerleri gidince ağırlık Poisson skor modeline kaydı.

### Otomasyon iki aydır çalışıyor ve sonuç iyileşti

Toplam 14 çalıştırma kaydı var; bir kısmı kurulum sırasındaki elle testlerim. Zamanlanmış çalıştırmaların hepsi tamamlandı. Tek `HATA` kaydı 21.09'daki ilk testime ait ve aynı gün düzeltildi. Üç yeniden eğitim yapıldı: 21.09 (elle test), 19.10 ve 16.11 (otomatik). Üçü de kalite kapısını geçti, eski modeller `models/arsiv/` altında.

Canlı performans, modelin eğitimden **sonra** oynanan maçlardaki gerçek başarısı. Bahis piyasasıyla farkı giderek kapandı:

| Tarih | Maç | Model log-loss | Piyasa farkı |
|---|---|---|---|
| 28.09 | 160 | 1.0217 | +0.042 |
| 12.10 | 166 | 1.0248 | +0.047 |
| 02.11 | 405 | 0.9568 | +0.007 |
| 09.11 | 571 | 0.9390 | +0.007 |
| 16.11 | 625 | 0.9483 | **+0.005** |
| 28.11 | 141 | 0.9716 | +0.021 |

**Dikkat:** bu satırların hepsi oyuncu verili modele ait ve çoğu, oyuncu verisi hâlâ canlıyken ölçüldü. 29.11'deki model değişikliğinden sonra canlı performans penceresi sıfırlandı; yeni modelin ilk canlı ölçümü 24.11.2026 sonrası maçlarla gelecek. Eski satırlarla yeni satırlar doğrudan karşılaştırılmamalı.

Geçmişin tamamı: `reports/guncelleme_gecmisi.csv` ve `models/canli_performans.csv`.

## Tablo kataloğun tamamına açıldı — 30.11.2026

`build_fixtures` eşleşmeleri `mapping.groupby("competition")` ile üretiyordu: yalnızca yarışma İÇİ
eşleşmeler, 36×35×3 yarışma = 11.130 tahmin. Simülasyonun maç simülatörü ise iki kulübü **katalogdan**
seçtiriyor (97 kulüp, 9312 sıralı çift), yani Galatasaray–Fiorentina gibi yarışmalar arası bir eşleşme de
sorulabiliyor — ve bunların %61'i tabloda yoktu, simülasyon onları kendi Poisson formülüyle oynatıyordu.

Artık deplasman tarafı kataloğun tamamı: **30.495 tahmin, çiftlerin %97,9'u.** Eksik kalan 192 çiftin
hepsi `Sabah`'ın eşleşmeleri (Elo'su yok, zaten tabloya yazılmıyor).

Değişiklik yalnızca EKLİYOR: aynı referans tarihiyle (29.11) üretilen eski ve yeni tablo karşılaştırıldı —
11.130 girişin hiçbiri kaybolmadı, hiçbirinin değeri değişmedi. Maliyeti saniyenin altında; dosya biçimi
(`predictions[yarışma][ev][deplasman][tür]`) ve `get_entry` imzası aynı kaldı. Yarışma anahtarının anlamı
değişti, bu ENTEGRASYON.md'de yazılı: artık "ev sahibi o turnuvada listeli" demek.

## Oyuncu verisi çöktü — 29.11.2026'da ne yapıldı ve neden

Transfermarkt veri setinin güncellemesi Temmuz 2026'da durdu; oyuncu kadro kayıtları **28.06.2026**'da donuk.

**Önceki devirde bu madde yanlış tarihlenmişti.** "28.06.2026 + 200 gün = 14.01.2027'de tüm takımlar için NaN olacak" yazıyordu. Kod öyle çalışmıyor: `features.py`'daki `PLAYER_STATE_MAX_GAP_DAYS = 200` kuralı **her kulübün kendi son maçından** sayılıyor, veri setinin genel son tarihinden değil. Yani tek bir tarih yok, kulüp kulüp kayan bir eşik var:

| Kulüp | Son TM maçı | Oyuncu özelliği NaN'a düştü |
|---|---|---|
| Bayern Munich | 16.05.2026 | 02.12.2026 |
| PSG, Galatasaray | 17.05.2026 | 03.12.2026 |
| Barcelona, Real Madrid, Inter | 23.05.2026 | 09.12.2026 |
| Arsenal, Liverpool, Man City, Man Utd | 24.05.2026 | 10.12.2026 |

Simülasyondaki 107 takım için: 29.11'de 51 takım zaten NaN, 10.12'de 91, 31.12'de hepsi. 14.01.2027 yalnızca haziranda ön eleme oynamış son 48 kulübün tarihiydi.

**Asıl sorun bilgi kaybı değil, çarpıtmaydı.** Kulüpler farklı tarihlerde düştüğü için arada asimetrik bir pencere var: bir takımın değeri var, rakibinin yok. Model bunu "rakip zayıf" diye okuyor. Ölçüldü (aşağıda) ve tek maç örneğinde Bayern–Barcelona'da `home_win` aynı Elo ile 0.599 → 0.498 → 0.620 oynuyordu; tek değişen tarihti.

### Ölçüm (29.11.2026, 4 CV sezonu, 28.010 doğrulama maçı)

Aynı katmanlar, aynı satırlar. Eğitim verisine dokunulmadı; yalnızca doğrulama satırlarındaki oyuncu kolonları boşaltıldı:

| Rejim | Ölçüt | Log-loss (tüm) | Log-loss (UEFA) |
|---|---|---|---|
| Oyuncu verili model, gerçek değerler | 0.95893 | 0.98170 | 0.93616 |
| Oyuncu verili model, iki taraf da NaN | 0.96178 | 0.98358 | 0.93998 |
| Oyuncu verili model, yalnız ev sahibi NaN | 0.96266 | 0.98496 | 0.94035 |
| Oyuncu verili model, yalnız deplasman NaN | 0.96200 | 0.98380 | 0.94019 |
| **Oyuncu verisiz eğitilmiş model** | **0.96081** | 0.98271 | 0.93892 |

Okunuşu:
- Veriyi kaybetmenin bedeli **0.0029**. Kaçınılmaz kısım bu.
- Yeniden eğitmek bunun **üçte birini geri alıyor** (0.00097). Asimetrik pencerede kazanç daha büyük (~0.002).
- Asimetrik rejim, her iki tarafın da NaN olduğu rejimden **daha kötü** — yani 29.11–31.12 arası en kötü dönem.
- 28 bin maçta ortalama sapma: ev sahibinin verisi bittiğinde ortalama `home_win` 0.4526 → 0.4473, `away_win` 0.3112 → 0.3202. Küçük ama sistematik ve hep aynı yönde.

Oyuncu verisiz model uçurumdan hiç etkilenmiyor: aynı maç 29.11 / 04.12 / 11.12 / 20.12 / 20.01 tarihlerinde `home_win` = 0.556 veriyor, düz.

### Bedeli: UEFA maçları

Dürüst olmak gerekirse kayıp UEFA'da duruyor — projenin en güçlü olduğu yerde. Aynı test maçlarında (n birebir aynı):

| Alt küme | n | Oyuncu verili | Oyuncu verisiz | Fark |
|---|---|---|---|---|
| UEFA tümü | 927 | 0.9505 | 0.9551 | +0.0046 kötü |
| UEFA ana turnuva | 528 | 0.9349 | 0.9406 | +0.0057 kötü |

İç ligde ise yeni model bir tık daha iyi (test log-loss 0.9967 → 0.9958, piyasa farkı +0.0177 → +0.0176) ve kalibrasyon düzeldi (test ECE 0.0192 → 0.0171, UEFA 0.0212 → 0.0169). Not: iç lig test setleri birebir aynı değil (yeni modelin testi 141 maç daha uzun), UEFA alt kümeleri aynı.

**Bu 0.0057'yi geri almanın tek yolu canlı oyuncu/kadro verisi.** Aşağıdaki açık işlerin 2. maddesi.

### Otomasyon artık bunu geri almıyor

`src/weekly_update.py` içine `EXCLUDED_FEATURE_GROUPS` sabiti eklendi: `lines`, `xi_value`, `squad_value`, `production`, `experience`, `continuity`. Yeniden eğitim bunları `--exclude-groups` ile çıkarıyor.

Bu gerekliydi: özellik adaylarını eleyen `candidate_groups`, bir kolonu yalnızca **eğitim döneminde** (2014–2025) boşsa atıyor; oyuncu özellikleri o dönemde dolu. Yani 27.12'deki otomatik yeniden eğitim bu sabit olmasa `lines`'ı yine seçer ve üretimde yine NaN beslerdi. Sorun her yeniden eğitimde yeniden üretilirdi.

**Canlı bir oyuncu/kadro kaynağı eklenirse:** bu altı grubu `EXCLUDED_FEATURE_GROUPS` listesinden çıkar ve modeli yeniden eğit. Listeyi tamamen boşaltma: `stakes` başka bir nedenle orada (aşağıda, 14.12 bulgusu).

## Bulgu: UEFA sonuçları Elo'yu beslemiyor — ölçüldü, beklenenden farklı çıktı (06.12.2026)

Önceki devirde "UEFA maç sonuçları da aynı kaynaktan geliyor, 2026-27 UEFA maçları Elo'yu
beslemiyor" diye bir satır vardı; ne kadar olduğu ölçülmemişti. Önce veriden doğrulandı:

| | |
|---|---|
| Verideki son UEFA maçı | **07.05.2026** |
| 2026-27 sezonunda modelin gördüğü UEFA maçı | **0** |
| Karşılaştırma: normal bir sezon | 927 (2025-26), 922 (2024-25) |
| football-data (iç lig) | 29.11.2026'ya kadar güncel |

Mekanizma: UEFA maçlarının **tek** kaynağı Transfermarkt veri seti, o da 24.05.2026'da dondu.
Kulüplerin kendi gücü iç lig maçlarından güncellenmeye devam ediyor; donan şey liglerin birbirine
göre kalibrasyonu (ligler arası tek bağ UEFA maçları) ve UEFA maçlarındaki gol formu.

### Deney

Aynı durum bir yıl geriye taşındı: `source == "transfermarkt"` ve tarihi 31.05.2025'ten sonra olan
bütün maçlar (1.858 maç: 958 UEFA, 900 iç lig) tarihten silindi, Elo ve piyasa Elo'su yeniden
hesaplandı, sonra **üretim modeli hiç değiştirilmeden** 2025-26 sezonunun UEFA maçlarına soruldu.
Sansürden uzaklık 38 ile 340 gün arasında değişiyor, yani "bugün neredeyiz" (213 gün) ve
"ilkbaharda nerede olacağız" aynı koşuda görünüyor. Doğrulama: sansürsüz koşul üretimin
özelliklerini 12 kolonda da **birebir** (sapma 0.0) yeniden üretti.

Her üç koşulda da tahmin edilebilen 796 maçta, maç başına eşleştirilmiş fark:

| Koşul | Log-loss | Fark | t | %95 güven aralığı |
|---|---|---|---|---|
| A — her şey taze | 0.9474 | — | | |
| B — Elo, piyasa, gol formu, şut payları donmuş | 0.9548 | +0.0074 | +1.53 | [−0.0018, +0.0166] |
| C — yalnız Elo ve piyasa Elo'su donmuş | 0.9495 | +0.0020 | +0.51 | [−0.0060, +0.0097] |

**Doğruluk kaybı ölçülemedi.** Güven aralığı sıfırı kesiyor ve maçların **%50'si** kötüleşti —
yazı tura. Yalnız Elo donduğunda etki pratikte yok (+0.0020, t = 0.51). Uzaklık kovalarında da
tek yönlü bir eğilim yok: 91–180 günde +0.0269 (t = +2.98) ama 271+ günde **−0.0303** (t = −2.19),
yani orada donmuş veri daha iyi. Ters işaretli iki "anlamlı" sonuç, yedi kovanın gürültüsünün
imzası. Eğer mekanizma gerçek olsaydı kayıp uzaklıkla birlikte artardı; artmıyor.

Nedeni anlaşılır: kulübün kendi gücü iç lig maçlarından güncellenmeye devam ediyor ve sinyalin
neredeyse tamamı orada. Ligler arası kalibrasyonun 6–12 ayda kayması bu ufukta önemsiz.

### Asıl bedel doğrulukta değil, kapsamada

927 UEFA maçının **131'i (%14)** tahmin edilemez hale geldi: **44 kulübün Elo'su tamamen kayboldu.**
O kulüplerin veri setindeki tek kaynağı Transfermarkt — football-data.co.uk onların liglerini
kapsamıyor, dolayısıyla kaynak donunca o kulüplerin hiç maçı kalmıyor. Hepsi küçük lig kulübü;
listede tek bir büyük lig kulübü yok (Kairat Almaty, Shkendija, AEK Larnaca, Levski Sofia, Drita,
Zrinjski, Hamrun, Breidablik, Lincoln Red Imps, Kauno Žalgiris, Dinamo City…). Eksik taraf 63 maçta
ev sahibi, 58 maçta deplasman, 10 maçta ikisi.

Yarışmaya göre: **Konferans Ligi eleme 65, Konferans Ligi 46**, Şampiyonlar Ligi 8, ŞL eleme 7,
Avrupa Ligi eleme 5. Darbe Konferans Ligi'ne iniyor — ve bu zaten canlıda görülüyor: yukarıdaki
kapsama ölçümünde Konferans Ligi'nin 108 maçının yalnızca 69'u modelden geliyordu. Aynı mekanizma.

**Uyarı:** üretim modeli `--refit-all` ile geliştirme + test verisiyle yeniden eğitildi, yani bu 796
maç modelin kendi eğitim kümesinde. Mutlak log-loss değerleri iyimser; karşılaştırılabilir olan,
koşullar arasındaki fark (model üç koşulda da aynı).

### Bunun kararlara etkisi

- **UEFA sonucu almak, Elo kalibrasyonu için ölçülebilir bir kazanç getirmiyor.** Bu madde
  önceliğini kaybetti.
- Değerli olan şey **küçük lig kulüplerinin maçları**. 44 kulüp kapsam dışı ve sayı her hafta
  değişmiyor, kalıcı: o ligler hiçbir zaman football-data'da yok.
- **football-data.org'un ücretsiz katmanı bu sorunu çözmez.** Ücretsiz katmanda yalnızca
  Şampiyonlar Ligi var (Avrupa ve Konferans Ligi ücretli); kayıp 131 maçın yalnızca 15'i ŞL
  tarafında. Konferans Ligi eleme turları orada yok.
- Ölçüm betikleri geçici klasörde; depoya alınmadı. Tekrar gerekirse yeniden yazılması gerekir.

## Bulgu: haftalık görev saati erken — ve bir saat daha erkene kaydı

23.11 pazartesi çalıştırmasında veri yalnızca 16.11'e kadardı; 21–22 Kasım hafta sonu maçları eksikti. football-data dosyaları pazartesi sabahı henüz güncellenmemiş oluyor.

Üstüne: görev artık 10:00'da değil. `NextRunTime` **30.11.2026 09:00**. Tetikleyici 09:00'ı `-05:00` ofsetiyle tutuyor, yaz saati bitince duvar saati bir saat geriye kaymış (23.11 çalıştırması 10:00'daydı). README'de hâlâ "pazartesi 10:00" yazıyordu, düzeltildi.

**Öneri:** görevi salı ya da çarşambaya almak, veya haftada iki kez çalıştırmak. 29.11'de soruldu, **şimdilik değiştirilmedi**; gerekçe hâlâ geçerli, istenirse tek komutla değişir (komut aşağıda).

**Not — "son çalışma sonucu 2" hata değil.** Görev Zamanlayıcı'da bunu görürsen panik yok: `weekly_update` tasarım gereği uyarıyla tamamlandığında `2`, hatada `1`, temiz tamamlandığında `0` döner (`src/weekly_update.py:374`). Her hafta `ucl:Sabah` uyarısı düştüğü için sonuç pratikte her zaman 2. Gerçek başarısızlık `1`'dir ve raporda `HATA` yazar.

## Bulgu: simülasyon takım adlarını değiştirince tablo üretilemiyor

29.11'de tahmin tablosu ilk denemede yazılmadı: simülasyon `S.Bratislava` adını `S. Bratislava` (boşluklu) ve `Shakhtar Donetsk` adını `Shakhtar` yapmış. Eşleştirme dosyası `sim_name` ile anahtarlandığı için elle doğrulanmış Slovan Bratislava eşleştirmesi düşüp `unresolved` olmuştu. Aynı anahtar (`tm:540`) yeni ada taşındı; `Shakhtar` kendiliğinden eşleşti.

Bunu bilerek bekle: **simülasyon bir takımı yeniden adlandırdığında haftalık görev `HATA` ile biter** (tablo hiç yazılmaz). Çözümü `data/sim_team_mapping.csv`'de ilgili satıra `key` girmek.

## Simülasyon 2026-27 kadrolarına geçti — 06.12.2026

Simülasyon projesi Avrupa ve Konferans Ligi torbalarını gerçek 2026-27 kadrolarıyla değiştirdi (orada HANDOFF §5.32). Katalog **97 → 108 kulüp**: 48 giren, 37 çıkan, ve artık hiçbir kulüp iki yarışmada listeli değil.

Tablo yeniden üretildi: `python -m src.export_predictions --teams-dir "<simülasyon>/API/data" --date 2026-12-06` → **27.360 tahmin, 9.120 çift** (2,0 MB).

**Kapsama oranı düştü, modelin kapsamı düşmedi.** Tabloya giren çift sayısı öncesiyle birebir aynı (9.120); katalog altından büyüdüğü için oran **%97,9 → %78,9** oldu (11.556 çiftin 9.120'si). Gelen on bir kulübün veri setinde son 400 günde maçı yok, dolayısıyla Elo'su da yok: Torreense, H.Be'er Sheva, Levski Sofia, Ararat-Armenia, Borac B.Luka, Riga FC, Inter Escaldes, CSKA Sofia, Kauno Žalgiris, Iberia 1999, Egnatia. Hepsi küçük lig kulüpleri — simülasyon tarafında da şablon kadroyla oynuyorlar, yani iki eksiklik aynı kulüplere düşüyor. Simülasyon bu maçlarda kendi Poisson formülüne dönüyor ve yanıtında bunu söylüyor.

### Bir kulüp bütün tablonun yenilenmesini engelliyordu — düzeltildi

Eşlenemeyen takım tabloyu durdurur; doğrusu bu, çünkü ad belirsizse yanlış kulübe düşmek sessiz ve en pahalı hata. Ama **Torreense belirsiz değil, yok**: modelin verisindeki 41 Portekiz kulübünün hiçbiri o değil ("Torre" geçen tek kulüp bile yok). İkisini aynı kefeye koymak, tek kulüp yüzünden öbür 107 kulübün tahminlerinin eskimesine yol açıyordu.

`sim_team_mapping.csv` artık elle yazılan `key = "-"` işaretini kabul ediyor: o kulüp tabloya girmez ve `meta.teams_without_model` listesinde adıyla yazılır. İşaret **elle** yazılır — otomatik eşleşemeyen bir ad hâlâ tabloyu durdurur, yani kapı belirsizliğe değil yalnızca bilinen yokluğa açılıyor. Gerekçenin tamamı `src/export_predictions.build_mapping` docstring'inde. Aynı kalıp simülasyon tarafında da var: EA'nın puanlamadığı kulüp `ea_teams.json`'da `null` ve gerekçesi yazılı.

### Eşleştirme denetlendi

Satırlar `(yarışma, sim_name)` ile korunduğu için yarışma değiştiren on bir kulübün satırı yeniden otomatik eşleşti. Eski dosyayla karşılaştırıldı: **hiçbir kulübün anahtarı değişmedi** — otomatik eşleşme, elle doğrulanmış anahtarların aynısını buldu. Birebir olmayan 33 satırın hepsi tek tek okundu. Dokuz satır `unresolved` geldi; sekizine elle anahtar yazıldı (her biri modelin kendi listesinden adı ve ülkesiyle doğrulandı: Olympiacos `tm:683`, Union SG `tm:3948`, Omonoia `tm:829`, H.Be'er Sheva `tm:2976`, Crvena zvezda `tm:159`, Borac B.Luka `tm:3900`, STVV `tm:475`, AGF `tm:678`), dokuzuncusu Torreense.

### Tablo artık turnuvaları da oynatıyor

Simülasyon aynı gün Faz 2'yi de aldı (orada HANDOFF §5.33): tablo yalnızca maç
simülatöründe değil, **üç yarışmanın bütün maçlarında** kullanılıyor. Bu
projeyi iki yerden ilgilendiriyor:

1. **`knockout` aşaması artık kullanılıyor.** 06.12'ye kadar simülasyon
   yalnızca `league` ve `final` okuyordu; eleme turlarının tahminleri
   üretiliyor ama hiç sorulmuyordu. Artık soruluyor, yani o aşamanın
   özellikleri (`is_knockout=1`) canlı sonuçları etkiliyor.
2. **Uzatma tarifi iki projede birden yazılı.** Simülasyon
   `sample_extra_time`'ı birebir uyguluyor (λ×30/90, bağımsız Poisson, `p`
   ölçeklemesi ve ρ yok). `exports/sim_score_sampler.py` değişirse orası da
   değişmek zorunda — tarif değiştirilecekse ÖNCE burası.

Ölçülen kapsama (canlı koşu): Şampiyonlar Ligi 144 maçın 136'sı, Avrupa Ligi
114'ü, Konferans Ligi 108 maçın 69'u modelden. Kalanı eski formülden, çünkü o
kulüplerin tahmini yok (yukarıdaki 12 kulüp) — yani `teams_without_prediction`
listesi artık soyut bir eksiklik değil, bir Konferans Ligi tablosunun üçte
birini öbür motora veren somut bir şey.

**Kapanan iş — commit.** 06.12'nin değişiklikleri commit edildi ve
`origin/main`'e gönderildi: `7ba418b` "Tabloyu 2026-27 kataloğuyla üret,
'modelde yok' işaretini ekle", 6 dosya (yeni tarihli tablo dahil). Simülasyon
tarafındaki karşılığı `19eaf1e`, o da push edildi. Faz 2 simülasyon
deposunda, bu projede kod değişmedi — yalnızca ENTEGRASYON.md ve bu not.

## Bulgu: "baraja uzaklık" özelliği yazıldı ama kapalı tutuluyor (14.12.2026)

Amaç: modelin, takımın gruptaki durumunu (ilk 8 / ilk 24 barajına uzaklığını) bilmesi. Sekiz özellik
tasarlandı, yalnızca ikisi işe yaradı: `home_stage_cut_gap` ve `away_stage_cut_gap` (grup adı `stakes`).
Sıra, kalan maç payı ve ulaşılabilir sıra aralığı modeli kötüleştirdi, koda alınmadı.

Kod hazır: `build_stage_cut_gap` puan tablosunu kendi maç sonuçlarımızdan kurar,
`assert_stakes_no_leakage` her eğitimde sızıntıyı denetler, `predict_many` bu iki kolonu kabul eder.
3.809 UEFA grup/lig maçında dolu (eğitim satırlarında 3.326).

**Neden kapalı.** 1.260 doğrulama maçında (UEFA grup/lig aşaması, 8 tohum, yalnız XGBoost deneme modeli;
üç parçalı toplulukta ölçülmedi):

| Durum | Log-loss | Bugünküne fark (maç bazlı %95 aralık) |
|---|---|---|
| Özellik yok (bugünkü 12 özellik) | 0.91517 | |
| Var, puan durumu gönderiliyor | 0.91294 | −0.00223 [−0.00446, 0.00000] |
| Var, puan durumu gönderilmiyor (NaN) | 0.91595 | +0.00078 [+0.00023, +0.00133] |

Kazanç küçük ve istatistiksel olarak sınırda. Gönderilmezse zarar ediyor, çünkü eğitimde UEFA'da eleme
turu olmayıp değeri boş olan maçlar yalnızca ön elemeler; model grup maçını onlarla karıştırıyor.
Simülasyonun okuduğu JSON tablosunda puan durumu yok, yani özellik modele girse üçüncü satır geçerli
olurdu. Bu yüzden `stakes`, `EXCLUDED_FEATURE_GROUPS` listesine eklendi.

**Açmak için:** simülasyon her maçtan önce modeli canlı çağırıp iki değeri göndermeli
(`predict_many` kolonu ya da `predict(..., overrides=...)`). Ondan sonra `stakes` listeden çıkarılıp model
yeniden eğitilir. Elle eğitirken de `--exclude-groups` listesine `stakes` eklenmeli.

**Yan bulgu: özellik seçimi gürültülü.** Seçim tek bir denemeye bakıyor. Aynı veride yalnızca tohum ve
kolon sırası değişince temel ölçüt 0.96272 ile 0.96325 arasında oynuyor; kabul eşiği ise 0.0003.
`stakes` eğitimde bu yüzden elendi (−0.00008), oysa 8 tohumun ortalaması −0.00044. Eşiğe yakın kararlar
şansa bağlı. Seçimi birkaç tohumun ortalamasına çevirmek çözer; şimdilik yapılmadı.

## Açık işler (öncelik sırasıyla)

1. **Canlı bir veri kaynağı (API-Football ya da benzeri)** — en değerli iş, ve 06.12'deki ölçümden
   sonra gerekçesi iki başlık:
   - **Sakatlık / kesin kadro:** oyuncu özelliklerini geri getirir, ölçülen UEFA kaybını (0.0057)
     ve piyasayla kalan farkı (+0.0176) hedefler. `load_injuries_and_suspensions` yer tutucusu
     hazır (`src/data_collection.py:506`).
   - **Küçük lig maç sonuçları:** 44 kulübün hiç verisi yok, Konferans Ligi'nin üçte biri modelden
     çıkıyor. Bu, doğruluk değil kapsama sorunu ve ölçülmüş olanı.
   Hesabı senin açman gerekiyor, entegrasyonu ben yaparım. **Dikkat:** api-football.com bot
   doğrulamasının arkasında, oradan fiyat/plan bilgisini doğrulayamadım; ücretsiz planın güncel
   sezona erişip erişemediğini kendi tarayıcında kontrol etmek gerekiyor.
2. **Simülasyon entegrasyonu** — ayrı oturumda, simülasyon projesinin klasöründe. Rehber: `ENTEGRASYON.md`. Dikkat: artık modelde oyuncu özelliği olmadığı için README'de anlatılan "simülasyon kendi kadrosundan hat değerlerini `overrides` ile verebilir" yolu **kapalı**. Simülasyonun kendi kadro verisi varsa, oyuncu özellikli modeli geri getirip `overrides` ile taze beslemek UEFA kaybını geri kazandırır; bu, iki modeli birlikte tutmak anlamına gelir ve henüz karar verilmedi.
3. **Görev saati** (isteğe bağlı) — yukarıdaki bulgu. 29.11'de soruldu, şimdilik olduğu gibi
   bırakıldı. Pazartesi 09:00 hâlâ erken; hafta sonu maçlarının eksik gelmesi bekleniyor.

**Kapanan iş — commit.** 29.11'in bütün değişiklikleri commit edildi ve `origin/main`'e gönderildi:
`5a7aada` "Oyuncu verisiz modeli devreye al", 22 dosya. `models/aday_oyuncusuz/` kasten depoya
girmedi — içeriği `models/` altındakinin birebir aynısı (şeması proje kökünde), silinebilir.
`models/arsiv/` ve `logs/` zaten `.gitignore`'da.

## Komutlar

```bash
run_weekly.bat                     # haftalık güncellemeyi elle çalıştır (~2 dk)
run_weekly.bat --force-retrain      # modeli şimdi yeniden eğit (~1 saat)
python -m src.weekly_update --skip-download   # indirmeden, sadece yenile
python -m src.train                 # tam eğitim, elle (çıktılar models/ altına)
python -m src.export_predictions --teams-dir "<simülasyon>/API/data" --date YYYY-MM-DD
```

Oyuncu verisiz model şu komutla eğitildi (haftalık görev artık bunu kendisi yapıyor):

```bash
python -m src.train --refit-all --output-dir models/aday_oyuncusuz \
  --exclude-groups lines,xi_value,squad_value,production,experience,continuity
```

Görev saatini değiştirmek için (örnek: salı 12:00):

```powershell
Set-ScheduledTask -TaskName "futbol-ml-modeli haftalik guncelleme" -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Tuesday -At 12:00)
```

## Nerede ne var

```
src/data_collection.py   veri indirme ve yükleme
src/features.py          takım kimliği, Elo, piyasa Elo'su, form, şut payı, oyuncu gücü
src/train.py             çapraz doğrulama, özellik seçimi, eğitim, feature_schema.md üretimi
                         (--exclude-groups ile bir özellik grubunu modelin dışında bırakabilir)
src/predict.py           MatchPredictor: predict, predict_score, predict_many
src/export_predictions.py simülasyon tablosu
src/weekly_update.py     haftalık otomasyon (EXCLUDED_FEATURE_GROUPS burada)
exports/                 tahmin tabloları + sim_score_sampler.py (simülasyon tarafı kod)
models/                  üretim modeli, metrikler, arşiv, canlı performans
models/aday_oyuncusuz/   29.11'de eğitilen modelin eğitim klasörü (üretime kopyalandı)
reports/                 haftalik_rapor.md (son çalıştırma), guncelleme_gecmisi.csv
logs/                    çalıştırma ve eğitim logları (aday_oyuncusuz_egitim.log dahil)
feature_schema.md        modelin girdi/çıktı sözleşmesi (otomatik üretilir, elle düzenlenmez)
```

Veri klasörü 229 MB, depoya dahil değil; silinirse `python -m src.data_collection` ile yeniden iner.

## Yeni oturuma başlarken

Yeni oturumda şunu yazman yeterli:

> `MyModel` klasöründeki futbol tahmin modeli projesinde çalışıyoruz. `DEVAM.md` dosyasını oku, sonra şunu yapmak istiyorum: ...

Dikkat edilecek iki kural:
- `feature_schema.md` elle düzenlenmez; `src/train.py` üretir. Model ile şema birlikte taşınır, ikisi aynı sözleşme hash'ini taşır.
- Özellik tanımları değişirse model yeniden eğitilmeli; `predict.py` uyumsuzlukta açık hata verir.
