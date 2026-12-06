# Simülasyon entegrasyon rehberi

Bu dosya, modeli simülasyon projesine bağlayacak **ayrı oturum** için hazırlandı. Bu projede simülasyon koduna dokunulmadı. Simülasyondan yalnızca takım listesi dosyaları (`API/data/{ucl,uel,uecl}/*_teams.json`) okundu.

## Teslim edilenler

| Dosya | Ne işe yarar |
|---|---|
| `exports/sim_predictions_latest.json` (~2,4 MB) | **Simülasyonun okuması gereken dosya.** Her pazartesi otomatik yenilenir (bkz. README "Haftalık otomatik güncelleme"). Kataloğun **bütün** ev/deplasman eşleşmeleri × 3 maç türü — yarışmalar arası eşleşmeler dahil (30.11.2026'dan beri; gerekçe: `src/export_predictions.build_fixtures`). Tarihli kopyalar: `sim_predictions_<tarih>.json`. |
| `exports/sim_score_sampler.py` | Tablodan skor matrisi kurup skor örnekleyen referans kod. Yalnızca standart kütüphane kullanır; simülasyona yeni bağımlılık eklemez. |
| `data/sim_team_mapping.csv` | Simülasyon takım adı → model kulübü eşleştirmesi. **06.12.2026: 108 satır / 108 kulüp** — simülasyon 2026-27 kadrolarına geçti, artık hiçbir kulüp iki yarışmada listeli değil. 15'i elle doğrulandı; biri (`uel:Torreense`) `key = "-"` ile "modelin verisinde karşılığı yok" işaretli; kalanlar tek tek gözden geçirildi. Önceki hâli 108 satır / 97 kulüptü. |

Tablo, simülasyonun **kendi takım adlarıyla** anahtarlanır. Simülasyon tarafında ad eşleştirmesi gerekmez.

## Tablo formatı

```json
{
  "meta": {"reference_date": "2026-09-14", "rho": -0.0304, "max_goals": 10, "stages": {...},
           "score_matrix_recipe": [...], "model_trained_at_utc": "...", "contract_hash": "..."},
  "teams": {"ucl": [{"sim_name": "Paris", "key": "tm:583", "model_name": "Paris Saint-Germain", ...}]},
  "predictions": {
    "ucl": {"Galatasaray": {"Bayern München": {
        "league":   {"p": [0.186, 0.200, 0.614], "lambda": [1.10, 2.07]},
        "knockout": {"p": [...], "lambda": [...]},
        "final":    {"p": [...], "lambda": [...]}
    }}}
  }
}
```

- `p`: [ev sahibi kazanır, beraberlik, deplasman kazanır]. Bu, topluluk modelinin nihai olasılığıdır.
- **Yarışma anahtarı** "bu maç o turnuvada oynanır" demez, "ev sahibi o turnuvada listeli" der: deplasman
  tarafı kataloğun tamamıdır. Tahmin yarışmaya bağlı değil (özellikler arasında yarışma kimliği yok,
  yalnızca `is_uefa` / `is_knockout` / `neutral`), bu yüzden iki yarışmada birden listeli bir kulübün
  eşleşmeleri iki anahtar altında da aynı değeri taşır — hangisinden okunduğu fark etmez.
- `lambda`: [ev, deplasman] beklenen gol sayısı (90 dakika).
- **Maç türünü seç:**
  - `league`: lig aşaması maçları.
  - `knockout`: eleme turu maçları (play-off, son 16, çeyrek, yarı; iki ayaklı turlarda her ayak kendi ev sahibiyle). **06.12.2026'dan beri kullanılıyor** — o güne kadar simülasyon yalnızca `league` ve `final` okuyordu.
  - `final`: tek maç, tarafsız saha.

## Skor üretimi

```python
from sim_score_sampler import load_table, get_entry, sample_score, sample_extra_time

TABLE = load_table("sim_predictions_latest.json")          # uygulama açılışında (ya da dosya değişince) bir kez
RHO = TABLE["meta"]["rho"]

entry = get_entry(TABLE, "ucl", home_name, away_name, "league")
home_goals, away_goals = sample_score(entry, RHO)           # 90 dakika
et_home, et_away = sample_extra_time(entry)                 # uzatma (yaklaşık: λ × 30/90)
```

**Uzatma (30 dk):** simülasyon `sample_extra_time`'ın tarifini birebir
uyguluyor (λ×30/90, bağımsız Poisson, `p` ölçeklemesi ve ρ YOK) — gerekçe:
`p` 90 dakikanın G/B/M'si ve uzatmaya giden maç tanımı gereği 90 dakikayı
berabere bitirmiş; ρ da 90 dakikalık maçlarla kalibre edildi. `meta.extra_time_hint`
bunun bir yaklaşıklık olduğunu söylüyor: model uzatma verisiyle eğitilmedi.
Bu tarif iki projede birden yazılı, yani biri değişirse ikisi ayrışır — önce
`exports/sim_score_sampler.py` değişmeli. Penaltı tablodan gelmiyor;
simülasyon kendi mantığını kullanıyor (50/50).

`sample_score`, skor matrisinden örnekler. Bu matrisin ev kazanır / beraberlik / deplasman kazanır toplamları `p` ile birebir aynıdır. Yani çok sayıda simülasyonda sonuç dağılımı model olasılıklarını izler. Doğrulama: 20.000 örnekte %18,5 / %20,2 / %61,3; model %18,6 / %20,0 / %61,4. Penaltılar için simülasyonun mevcut mantığı kullanılabilir.

## İki entegrasyon seçeneği

> **SEÇİLEN: 1 (tamamen değiştirmek) — 06.12.2026.** Simülasyon tarafında hem
> maç simülatörü hem de **üç yarışmanın bütün maçları** tabloyu kullanıyor
> (orada HANDOFF §5.33). Harmanlama yapılmadı: `p` ile tam tutarlılığı
> kaybetmek, modeli bağlamanın sebebini kaybetmek olurdu. Tablonun taşımadığı
> eşleşme simülasyonun eski formülüne düşüyor ve her yanıt hangi maçı hangi
> motorun oynattığını söylüyor. Ölçülen: Şampiyonlar Ligi'nin 144 maçının
> 136'sı, Avrupa Ligi'nin 114'ü, Konferans Ligi'nin 108 maçının 69'u modelden.

1. **Tamamen değiştirmek.** Skor üretim fonksiyonundaki gol hesaplaması, tablodan `sample_score` ile değiştirilir. En tutarlı seçenek budur: sonuç olasılıkları doğrudan geçmiş veriyle kalibre edilmiş modelden gelir.
2. **Harmanlamak (kalibrasyon katmanı).** Mevcut formülün beklenen golleri modelinkilerle karıştırılır. Örneğin `λ = α·λ_model + (1-α)·λ_formül`, ardından mevcut Poisson çekimi yapılır.
   - Mevcut bonuslar (diziliş, kimya, yıldız oyuncu vb.) korunur.
   - Bu yolda `p` ile tam tutarlılık kaybolur. α=1 olduğunda bile Poisson çekimi Dixon-Coles ve `p` ölçeklemesini içermez.
   - α değeri, simülasyonda üretilen sonuç dağılımı tablodaki `p` ile karşılaştırılarak seçilebilir.

## Dikkat edilecekler

- **Tabloda olmayan takımlar:** Aşağıdaki durumlarda `get_entry` `KeyError` verir; mevcut formüle geri dönülmeli.
  - Kullanıcının eklediği özel kulüpler.
  - Takım listesi değişince eklenen takımlar.
  - Son 400 günde veri setinde maçı olmayan, bu yüzden Elo'su hesaplanamayan takımlar. Bunlar `meta.teams_without_prediction` listesinde görünür. 30.11.2026'da yalnızca `ucl:Sabah` vardı (9312 sıralı çiftin 9120'si, %97,9). **06.12.2026'da simülasyon 2026-27 kadrolarına geçti ve liste 12'ye çıktı:** Sabah'ın yanına Torreense, H.Be'er Sheva, Levski Sofia, Ararat-Armenia, Borac B.Luka, Riga FC, Inter Escaldes, CSKA Sofia, Kauno Žalgiris, Iberia 1999, Egnatia eklendi — küçük liglerin kulüpleri. Tablodaki çift SAYISI değişmedi (9120) ama katalog 97'den 108 kulübe çıktığı için **oran %78,9'a indi** (11556 çiftin 9120'si).
  - **Modelin verisinde karşılığı hiç olmayan takımlar** (06.12.2026'dan beri): eşleştirmede elle `key = "-"` yazılır, takım tabloya girmez ve `meta.teams_without_model` listesinde ayrıca görünür. Bugün yalnızca `uel:Torreense`: modelin verisindeki 41 Portekiz kulübünün hiçbiri o değil. Gerekçe ve sınırı `src/export_predictions.build_mapping` docstring'inde — işaret ELLE yazılır, yani *eşlenemeyen* (belirsiz) bir ad hâlâ tabloyu durdurur.
  - **Yarışmalar arası eşleşmeler artık eksik DEĞİL** (30.11.2026). Daha önce tablo yalnızca yarışma içi
    eşleşmeleri taşıyordu ve simülasyonun maç simülatörü iki kulübü katalogdan seçtirdiği için
    eşleşmelerin %61'i formüle düşüyordu.
- **Dosya güncellemesi:** `sim_predictions_latest.json` her hafta atomik olarak (önce geçici dosyaya yazılıp) değiştirilir; yarım yazılmış dosya okunmaz. Simülasyon, dosyanın değiştirilme zamanına bakarak tabloyu yeniden yükleyebilir.
- **Takım listesi değişince:** bu projede tabloyu yeniden üret:
  ```bash
  python -m src.export_predictions --teams-dir "<simülasyon>/API/data" --date YYYY-MM-DD
  ```
  Dosyadaki doğrulanmış eşleştirmeler korunur. Yeni takımlar otomatik eşlenir ve gözden geçirilmelidir. Eşlenemeyen takım olursa tablo yazılmaz — ad belirsizse yanlış kulübe düşmek sessiz ve en pahalı hata. Takımın modelde karşılığı gerçekten yoksa `key = "-"` yazılır (üstteki maddeye bak).

  **Dikkat:** satırlar `(yarışma, sim_name)` ile korunuyor. Kulüp yarışma değiştirince (06.12.2026'da on bir kulüp değiştirdi) satır yeniden otomatik eşleşir; o yüzden değişikliğin ardından eski anahtarla karşılaştırmak gerekir. 06.12'de karşılaştırıldı: **hiçbir kulübün anahtarı değişmedi.**
- **Referans tarih:** tahminler, bu tarihten önceki verilerle hesaplanmış takım durumunu yansıtır. Sezon içinde güncellemek için veriyi indirip tabloyu yeni tarihle yeniden üret.
- **Eksik bilgi:** 99 takımın 40'ında oyuncu verisi, 48'inde şut verisi yok. Bunlar Avusturya, İsviçre, Polonya, Romanya, Çekya, İskandinavya ve küçük ülke kulüpleri. Bu takımların tahminleri ağırlıklı olarak Elo ve piyasa Elo'suna dayanır.
- **Veri güncelliği:** Transfermarkt verisi Temmuz 2026'da durdu; oyuncu değerleri yaz transferlerini içermiyor.
- **Ölçek farkı:** simülasyonun FC27 oyuncu reytingleri, modelin kullandığı Transfermarkt piyasa değerlerinden farklı bir ölçekte. Bu reytingler modele girdi olarak verilemez.
