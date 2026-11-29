# feature_schema.md

> **Bu dosya `src/train.py` tarafından otomatik üretilir — elle düzenlemeyin.**
> `models/mac_modeli.pkl` ile birlikte taşınmalıdır. `predict.py`, en alttaki JSON bloğunu
> okuyup modelin beklediği özelliklerle ve topluluk parametreleriyle birebir karşılaştırır.

- **Eğitim zamanı (UTC):** 2026-11-29 09:26:21
- **Sözleşme hash'i:** `a928508ab9e9470e1dd3974f7e5207f9aa6970e9f7fe22733faba5524390311a`
- **Model girdisi:** tek satırlık `pandas.DataFrame`, kolonlar aşağıdaki sırada, hepsi `float64`
- **Model çıktısı:** `[home_win, draw, away_win]` olasılıkları + (opsiyonel) skor matrisi

## Model yapısı (topluluk)

```text
p_xgb     = components['xgb'].predict_proba(X)                  # XGBoost sınıflandırıcı
p_logreg  = components['logreg'].predict_proba(X)               # Lojistik Regresyon pipeline (imputer+scaler)
λ_ev      = components['poisson_home'].predict(X)               # XGBoost Poisson regresyonu (ev golü)
λ_dep     = components['poisson_away'].predict(X)               # XGBoost Poisson regresyonu (deplasman golü)
M[i,j]    = Poisson(i; λ_ev) * Poisson(j; λ_dep), i,j = 0..10
            Dixon-Coles: M[0,0]*=1-λ_ev*λ_dep*ρ; M[0,1]*=1+λ_ev*ρ; M[1,0]*=1+λ_dep*ρ; M[1,1]*=1-ρ
            negatifler 0'a kırpılır, M toplamı 1'e normalize edilir
p_poisson = [Σ_{i>j} M, Σ_{i=j} M, Σ_{i<j} M]
p         = w_xgb*p_xgb + w_logreg*p_logreg + w_poisson*p_poisson ; p /= Σp
p_final   = softmax(log(max(p, 1e-6)) / T)
skor dağılımı (opsiyonel): M'nin ev/beraberlik/deplasman bölgeleri p_final'a eşit toplamlara ölçeklenir
```

- Ağırlıklar: `{"xgb": 0.15, "logreg": 0.15, "poisson": 0.7}`, Dixon-Coles ρ = `-0.02997`, sıcaklık T = `0.92846`
- Bileşen hiperparametreleri: `{"xgb": {"learning_rate": 0.03, "max_depth": 3, "min_child_weight": 20, "colsample_bytree": 0.8, "reg_lambda": 2.0, "half_life": 8.0, "n_estimators": 334}, "logreg": {"C": 1.0, "half_life": 4.0}, "poisson": {"learning_rate": 0.03, "max_depth": 3, "min_child_weight": 50, "colsample_bytree": 0.8, "reg_lambda": 2.0, "half_life": 8.0, "n_estimators": 650}}`
- Formülün referans uygulaması: `src/predict.py` (`component_outputs`, `combine`, `consistent_score_matrix`).

## Veri kaynakları ve aralık

- football-data.co.uk: 21 Avrupa 1. ligi + 6 adet 2. lig (maç sonuçları, kapanış oranları, şutlar)
- Transfermarkt veri seti (dcaribou/transfermarkt-datasets, CC0): UEFA CL/EL/UECL + ön eleme turları, UKR/CRO/CZE/SRB ligleri, oyuncu maç kadroları, piyasa değerleri, oyuncu mevkileri
- Kaynakların son maç tarihleri: {'football-data': '2026-11-25', 'transfermarkt': '2026-05-24'}
- Elo ısınma dönemi: 2008-07-01 - 2014-07-01
- Eğitim satırları: 1. lig + UEFA maçları (2. lig maçları yalnızca geçmiş özellikleri besler)

| Bölüm | Başlangıç | Bitiş | Maç sayısı | UEFA maçı |
|---|---|---|---|---|
| development | 2014-07-01 | 2025-06-30 | 73281 | 7736 |
| test | 2025-07-01 | 2026-11-24 | 9607 | 927 |

Çapraz doğrulama sezonları: ['2021-07-01 - 2022-07-01', '2022-07-01 - 2023-07-01', '2023-07-01 - 2024-07-01', '2024-07-01 - 2025-07-01']. Kaydedilen model şu veriyle eğitildi: **geliştirme + test (--refit-all; test metrikleri bir önceki fit'e ait)**.

## Özellikler (sıra önemlidir)

| # | Ad | Grup | Tip | Kaynak | Eğitimde NaN oranı |
|---|---|---|---|---|---|
| 1 | `elo_diff` | base | float64 | Kendi ligler arası Elo (football-data + Transfermarkt maç sonuçları) | 0.0% |
| 2 | `is_knockout` | base | float64 | Transfermarkt games.round | 0.0% |
| 3 | `is_uefa` | base | float64 | maç kaynağı (Transfermarkt competition_id) | 0.0% |
| 4 | `home_goals_for` | goals_form | float64 | football-data.co.uk + Transfermarkt maç sonuçları | 3.7% |
| 5 | `away_goals_for` | goals_form | float64 | football-data.co.uk + Transfermarkt maç sonuçları | 3.8% |
| 6 | `home_goals_against` | goals_form | float64 | football-data.co.uk + Transfermarkt maç sonuçları | 3.7% |
| 7 | `away_goals_against` | goals_form | float64 | football-data.co.uk + Transfermarkt maç sonuçları | 3.8% |
| 8 | `mkt_elo_diff` | market | float64 | Piyasa Elo'su (football-data kapanış oranları + tüm maç sonuçları) | 0.0% |
| 9 | `home_sot_share` | shots | float64 | football-data.co.uk şut istatistikleri | 50.4% |
| 10 | `away_sot_share` | shots | float64 | football-data.co.uk şut istatistikleri | 50.4% |
| 11 | `home_shot_share` | shots | float64 | football-data.co.uk şut istatistikleri | 50.4% |
| 12 | `away_shot_share` | shots | float64 | football-data.co.uk şut istatistikleri | 50.4% |

### Hesaplama tanımları

**`elo_diff`**

```text
elo(ev, D) + 55.0 * (1 - neutral) - elo(deplasman, D). elo(kulüp, D): kulübün tarihi D'den KESİN OLARAK önceki son maçından sonraki Elo rating'i (son maç D'den 400 günden eskiyse NaN). Maç kümesi: football-data.co.uk'teki 21 Avrupa 1. ligi + 6 adet 2. lig (['D2', 'E1', 'F2', 'I2', 'SC1', 'SP2']) + Transfermarkt'taki Ukrayna, Hırvatistan, Çekya, Sırbistan ligleri + UEFA Şampiyonlar Ligi / Avrupa Ligi / Konferans Ligi (ön eleme turları dahil). İç kupalar dahil DEĞİL. Elo motoru: veri 2008-07-01'de başlar, maçlar gün gün işlenir (aynı gündeki tüm maçlar gün başındaki ratinglerle hesaplanır, güncellemeler gün sonunda uygulanır). Beklenen skor E = 1 / (1 + 10^(-(R_ev - R_dep + 55.0*(1-neutral)) / 400)); S = 1 / 0.5 / 0. Değişim = K * u * p * G * (S - E); u = uefa_k_mult (UEFA maçıysa) yoksa 1; p = 2.0 (kulübün ilk 10 maçı) yoksa 1 (her kulüp için ayrı); G = 1 (|gol farkı| <= 1), 1.5 (= 2), (11 + |gol farkı|) / 8 (>= 3). K ve uefa_k_mult eğitimde ayarlanır ve şemadaki elo_params altında yazılıdır. Yeni kulüp başlangıcı: aynı ülkedeki mevcut ratinglerin %25 yüzdeliği (ülkesi bilinmeyen kulüpte ülkesi bilinmeyen kulüplerin havuzu); havuzda 6'dan az kulüp varsa 1500.0. Isınma: 2008-07-01 - 2014-07-01 arası maçlar 3 kez oynatılır (her tur bir öncekinin son ratingleriyle başlar), sonra tüm veri son kez işlenir. neutral: tarafsız saha ise 1.
```

**`is_knockout`**

```text
UEFA ana turnuvasında (CL/EL/UECL) grup/lig aşamasından SONRAKİ eleme turundaysa 1.0 (play-off/intermediate stage, son 16, çeyrek final, yarı final, final); grup/lig aşaması, ön eleme turları ve iç lig maçlarında 0.0.
```

**`is_uefa`**

```text
Maç UEFA Şampiyonlar Ligi / Avrupa Ligi / Konferans Ligi maçıysa (ön eleme turları dahil) 1.0, iç lig maçıysa 0.0.
```

**`home_goals_for`**

```text
Takımın tarihi D'den KESİN OLARAK önceki son 10 maçında attığı gol ortalaması (maç kümesi elo_diff ile aynı; shift(1).rolling(10, min_periods=5); pencere sıfırlama ve bayatlık kuralı home_form ile aynı).
```

**`away_goals_for`**

```text
home_goals_for ile aynı hesaplama, deplasman takımı için.
```

**`home_goals_against`**

```text
home_goals_for ile aynı, takımın YEDİĞİ goller için.
```

**`away_goals_against`**

```text
home_goals_against ile aynı hesaplama, deplasman takımı için.
```

**`mkt_elo_diff`**

```text
mkt(ev, D) + 55.0 * (1 - neutral) - mkt(deplasman, D). Piyasa Elo motoru elo_diff ile BİREBİR aynıdır (maç kümesi, gün bazlı güncelleme, ısınma, yeni kulüp, geçici K, bayatlık), tek fark değişim formülüdür: oranı olan maçlarda Değişim = K_m * u * p * [w * (E_piyasa - E) + (1 - w) * G * (S - E)], oranı olmayan maçlarda (UEFA, Transfermarkt ligleri) K_m * u * p * G * (S - E). E_piyasa = p_ev + 0.5 * p_beraberlik; p = (1/oran) / toplam(1/oran) (marj normalize). Oran: ['PSC', 'AvgC', 'B365C', 'Avg', 'BbAv', 'B365', 'PS'] sırasındaki ilk geçerli üçlü (kapanış oranları önce). K_m (mkt_k), w (mkt_w) eğitimde ayarlanır, u = uefa_k_mult (elo_diff ile aynı); şemadaki elo_params. Oranlar yalnızca maçtan SONRA rating güncellemek için kullanılır; özellik D'den önceki ratingdir.
```

**`home_sot_share`**

```text
Takımın tarihi D'den KESİN OLARAK önceki, şut verisi olan son 10 maçında toplam(isabetli şut) / (toplam(isabetli şut) + toplam(rakibin isabetli şutu)). Şut verili maç sayısı 5'ten azsa NaN; pencere sıfırlama ve bayatlık kuralı home_form ile aynı (boşluk ve bayatlık yalnızca şut verili maçlar üzerinden). UEFA maçlarında şut verisi yoktur.
```

**`away_sot_share`**

```text
home_sot_share ile aynı hesaplama, deplasman takımı için.
```

**`home_shot_share`**

```text
home_sot_share ile aynı, tüm şutlar (HS/AS) için.
```

**`away_shot_share`**

```text
home_shot_share ile aynı hesaplama, deplasman takımı için.
```

## Özellik grubu seçimi (kayan çapraz doğrulama)

İleri seçim: `base` grubundan başlanır; her turda CV ölçütünü (0.5 × log-loss tüm maçlar + 0.5 × log-loss UEFA) en çok iyileştiren grup eklenir; iyileşme 0.0003'ten küçükse durulur. Test seti kullanılmaz. Seçilen gruplar: **base, shots, goals_form, market**.

| Tur | Denenen grup | Ölçüt | Log-loss (tüm) | Log-loss (UEFA) | Eklendi |
|---|---|---|---|---|---|
| 0 | base | 0.96686 | 0.98809 | 0.94564 | ✔ |
| 1 | market | 0.96701 | 0.98800 | 0.94602 |  |
| 1 | shots | 0.96408 | 0.98460 | 0.94356 | ✔ |
| 1 | form | 0.96619 | 0.98715 | 0.94523 |  |
| 1 | goals_form | 0.96662 | 0.98662 | 0.94663 |  |
| 1 | rest | 0.96651 | 0.98811 | 0.94490 |  |
| 2 | market | 0.96412 | 0.98469 | 0.94354 |  |
| 2 | form | 0.96411 | 0.98417 | 0.94405 |  |
| 2 | goals_form | 0.96336 | 0.98381 | 0.94291 | ✔ |
| 2 | rest | 0.96427 | 0.98458 | 0.94397 |  |
| 3 | market | 0.96288 | 0.98379 | 0.94197 | ✔ |
| 3 | form | 0.96360 | 0.98370 | 0.94350 |  |
| 3 | rest | 0.96367 | 0.98363 | 0.94371 |  |
| 4 | form | 0.96306 | 0.98359 | 0.94253 |  |
| 4 | rest | 0.96330 | 0.98356 | 0.94303 |  |

## Modelden çıkarılan özellikler

- `home_att_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `away_att_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `home_mid_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `away_mid_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `home_def_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `away_def_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `home_gk_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `away_gk_value`: 'lines' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_value`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_value`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `xi_value_diff`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_star`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_star`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `home_bench_value`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `away_bench_value`: 'xi_value' grubu --exclude-groups ile elle çıkarıldı
- `home_squad_value`: 'squad_value' grubu --exclude-groups ile elle çıkarıldı
- `away_squad_value`: 'squad_value' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_ga90`: 'production' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_ga90`: 'production' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_age`: 'experience' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_age`: 'experience' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_uefa_apps`: 'experience' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_uefa_apps`: 'experience' grubu --exclude-groups ile elle çıkarıldı
- `home_xi_last_match_share`: 'continuity' grubu --exclude-groups ile elle çıkarıldı
- `away_xi_last_match_share`: 'continuity' grubu --exclude-groups ile elle çıkarıldı
- `home_form`: 'form' grubu CV ileri seçiminde modele eklenmedi
- `away_form`: 'form' grubu CV ileri seçiminde modele eklenmedi
- `home_rest_days`: 'rest' grubu CV ileri seçiminde modele eklenmedi
- `away_rest_days`: 'rest' grubu CV ileri seçiminde modele eklenmedi

## Eğitimde ayarlanan Elo parametreleri

Izgara araması yalnızca 2021-07-01 öncesi maçlarla yapıldı (Elo beklenen skorunun ortalama kare hatası; iç lig ve UEFA eşit ağırlıklı). Tam tablo: `models/elo_tuning.csv`.

```json
{
  "k": 10.0,
  "uefa_k_mult": 3.0,
  "mkt_k": 10.0,
  "mkt_w": 0.5
}
```

## Sabit parametreler

```json
{
  "ELO_BASE": 1500.0,
  "HOME_ELO_ADVANTAGE": 55.0,
  "ELO_MAX_STALENESS_DAYS": 400,
  "ELO_PROVISIONAL_MATCHES": 10,
  "ELO_PROVISIONAL_K_MULT": 2.0,
  "ELO_NEWCOMER_PERCENTILE": 25,
  "ELO_NEWCOMER_MIN_POOL": 6,
  "ELO_BURN_IN_PASSES": 3,
  "ELO_BURN_IN_END": "2014-07-01",
  "ELO_DATA_START": "2008-07-01",
  "FORM_WINDOW": 5,
  "FORM_MIN_MATCHES": 3,
  "FORM_MAX_GAP_DAYS": 200,
  "SQUAD_WINDOW_DAYS": 180,
  "SQUAD_TOP_N": 16,
  "SQUAD_MIN_PLAYERS": 11,
  "VALUATION_MAX_AGE_DAYS": 540,
  "SQUAD_REFERENCE_COUNTRIES": [
    "ENG",
    "ESP",
    "GER",
    "ITA",
    "FRA",
    "NED",
    "POR",
    "BEL",
    "TUR",
    "GRE",
    "SCO",
    "RUS",
    "UKR",
    "DEN"
  ],
  "POINTS": {
    "win": 3,
    "draw": 1,
    "loss": 0
  },
  "GOALS_FORM_WINDOW": 10,
  "GOALS_FORM_MIN_MATCHES": 5,
  "PLAYER_WINDOW_MATCHES": 5,
  "XI_SIZE": 11,
  "BENCH_SIZE": 7,
  "XI_MIN_VALUED": 8,
  "BENCH_MIN_VALUED": 3,
  "PLAYER_STATE_MAX_GAP_DAYS": 200,
  "VALUE_INDEX_WINDOW_DAYS": 365,
  "PRODUCTION_WINDOW_DAYS": 365,
  "PRODUCTION_MIN_MINUTES": 900,
  "UEFA_EXPERIENCE_DAYS": 1095,
  "CONTINUITY_MIN_MINUTES": 45,
  "REST_DAYS_CAP": 30,
  "UEFA_MAIN_COMPETITION_IDS": [
    "CL",
    "EL",
    "UCOL"
  ],
  "ODDS_PRIORITY": [
    "PSC",
    "AvgC",
    "B365C",
    "Avg",
    "BbAv",
    "B365",
    "PS"
  ],
  "SHOTS_WINDOW": 10,
  "SHOTS_MIN_MATCHES": 5,
  "SECOND_TIER_LEAGUES": [
    "D2",
    "E1",
    "F2",
    "I2",
    "SC1",
    "SP2"
  ]
}
```

## Eksik değer politikası

- `elo_diff` NaN ise tahmin YAPILMAMALI (eğitimde bu satırlar atıldı).
- Diğer özellikler NaN olabilir: XGBoost bileşenleri NaN'ı kendi içinde işler; Lojistik Regresyon
  pipeline'ı eğitim medyanıyla doldurur. Doldurma işi pkl'ın içindedir, kullanan tarafta ayrıca
  doldurma YAPILMAMALI (NaN olduğu gibi verilmeli).

## Test metrikleri

| Alt küme | Model | n | Accuracy | Log-loss | Brier |
|---|---|---|---|---|---|
| tum_maclar | naive_class_frequencies | 9607 | 0.4407 | 1.0698 | 0.6472 |
| tum_maclar | xgb | 9607 | 0.5171 | 0.9918 | 0.5913 |
| tum_maclar | logreg | 9607 | 0.5165 | 0.9916 | 0.5911 |
| tum_maclar | poisson | 9607 | 0.5181 | 0.9918 | 0.5912 |
| tum_maclar | ensemble | 9607 | 0.5185 | 0.9919 | 0.5913 |
| tum_maclar | market_odds_reference | 7788 | 0.5275 | 0.9780 | 0.5822 |
| tum_maclar | ensemble_on_market_subset | 7788 | 0.5137 | 0.9956 | 0.5941 |
| ic_lig | naive_class_frequencies | 8680 | 0.4358 | 1.0729 | 0.6492 |
| ic_lig | xgb | 8680 | 0.5124 | 0.9956 | 0.5940 |
| ic_lig | logreg | 8680 | 0.5120 | 0.9955 | 0.5940 |
| ic_lig | poisson | 8680 | 0.5142 | 0.9955 | 0.5939 |
| ic_lig | ensemble | 8680 | 0.5145 | 0.9958 | 0.5942 |
| ic_lig | market_odds_reference | 7788 | 0.5275 | 0.9780 | 0.5822 |
| ic_lig | ensemble_on_market_subset | 7788 | 0.5137 | 0.9956 | 0.5941 |
| uefa_tumu | naive_class_frequencies | 927 | 0.4865 | 1.0408 | 0.6279 |
| uefa_tumu | xgb | 927 | 0.5609 | 0.9567 | 0.5657 |
| uefa_tumu | logreg | 927 | 0.5588 | 0.9544 | 0.5645 |
| uefa_tumu | poisson | 927 | 0.5545 | 0.9569 | 0.5655 |
| uefa_tumu | ensemble | 927 | 0.5556 | 0.9551 | 0.5644 |
| uefa_ana_turnuva | naive_class_frequencies | 528 | 0.5000 | 1.0340 | 0.6232 |
| uefa_ana_turnuva | xgb | 528 | 0.5777 | 0.9460 | 0.5579 |
| uefa_ana_turnuva | logreg | 528 | 0.5739 | 0.9413 | 0.5557 |
| uefa_ana_turnuva | poisson | 528 | 0.5663 | 0.9436 | 0.5567 |
| uefa_ana_turnuva | ensemble | 528 | 0.5701 | 0.9406 | 0.5547 |
| uefa_eleme_turu | naive_class_frequencies | 132 | 0.4621 | 1.0418 | 0.6301 |
| uefa_eleme_turu | xgb | 132 | 0.5379 | 1.0094 | 0.6023 |
| uefa_eleme_turu | logreg | 132 | 0.5227 | 1.0075 | 0.6032 |
| uefa_eleme_turu | poisson | 132 | 0.5303 | 0.9966 | 0.5955 |
| uefa_eleme_turu | ensemble | 132 | 0.5379 | 0.9985 | 0.5965 |

`ensemble` = kaydedilen modelin çıktısı. `market_odds_reference`: kapanış oranlarından türetilen olasılıklar (yalnızca iç lig; kıyas ölçütüdür, modelde kullanılmaz).

Kalibrasyon (ensemble, test; ECE = beklenen kalibrasyon hatası, 0 ideal):

- tum_maclar: away_win=0.0090, draw=0.0113, home_win=0.0147, top_label=0.0171
- uefa_tumu: away_win=0.0272, draw=0.0273, home_win=0.0271, top_label=0.0169

## Kütüphane versiyonları

| Paket | Versiyon |
|---|---|
| python | 3.13.5 |
| xgboost | 3.4.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |
| joblib | 1.6.0 |

## Makine tarafından okunan sözleşme

<!-- SCHEMA_JSON_BEGIN -->
```json
{
  "schema_version": 3,
  "contract_hash": "a928508ab9e9470e1dd3974f7e5207f9aa6970e9f7fe22733faba5524390311a",
  "feature_columns": [
    "elo_diff",
    "is_knockout",
    "is_uefa",
    "home_goals_for",
    "away_goals_for",
    "home_goals_against",
    "away_goals_against",
    "mkt_elo_diff",
    "home_sot_share",
    "away_sot_share",
    "home_shot_share",
    "away_shot_share"
  ],
  "features": [
    {
      "name": "elo_diff",
      "dtype": "float64",
      "source": "Kendi ligler arası Elo (football-data + Transfermarkt maç sonuçları)",
      "definition": "elo(ev, D) + 55.0 * (1 - neutral) - elo(deplasman, D). elo(kulüp, D): kulübün tarihi D'den KESİN OLARAK önceki son maçından sonraki Elo rating'i (son maç D'den 400 günden eskiyse NaN). Maç kümesi: football-data.co.uk'teki 21 Avrupa 1. ligi + 6 adet 2. lig (['D2', 'E1', 'F2', 'I2', 'SC1', 'SP2']) + Transfermarkt'taki Ukrayna, Hırvatistan, Çekya, Sırbistan ligleri + UEFA Şampiyonlar Ligi / Avrupa Ligi / Konferans Ligi (ön eleme turları dahil). İç kupalar dahil DEĞİL. Elo motoru: veri 2008-07-01'de başlar, maçlar gün gün işlenir (aynı gündeki tüm maçlar gün başındaki ratinglerle hesaplanır, güncellemeler gün sonunda uygulanır). Beklenen skor E = 1 / (1 + 10^(-(R_ev - R_dep + 55.0*(1-neutral)) / 400)); S = 1 / 0.5 / 0. Değişim = K * u * p * G * (S - E); u = uefa_k_mult (UEFA maçıysa) yoksa 1; p = 2.0 (kulübün ilk 10 maçı) yoksa 1 (her kulüp için ayrı); G = 1 (|gol farkı| <= 1), 1.5 (= 2), (11 + |gol farkı|) / 8 (>= 3). K ve uefa_k_mult eğitimde ayarlanır ve şemadaki elo_params altında yazılıdır. Yeni kulüp başlangıcı: aynı ülkedeki mevcut ratinglerin %25 yüzdeliği (ülkesi bilinmeyen kulüpte ülkesi bilinmeyen kulüplerin havuzu); havuzda 6'dan az kulüp varsa 1500.0. Isınma: 2008-07-01 - 2014-07-01 arası maçlar 3 kez oynatılır (her tur bir öncekinin son ratingleriyle başlar), sonra tüm veri son kez işlenir. neutral: tarafsız saha ise 1.",
      "group": "base"
    },
    {
      "name": "is_knockout",
      "dtype": "float64",
      "source": "Transfermarkt games.round",
      "definition": "UEFA ana turnuvasında (CL/EL/UECL) grup/lig aşamasından SONRAKİ eleme turundaysa 1.0 (play-off/intermediate stage, son 16, çeyrek final, yarı final, final); grup/lig aşaması, ön eleme turları ve iç lig maçlarında 0.0.",
      "group": "base"
    },
    {
      "name": "is_uefa",
      "dtype": "float64",
      "source": "maç kaynağı (Transfermarkt competition_id)",
      "definition": "Maç UEFA Şampiyonlar Ligi / Avrupa Ligi / Konferans Ligi maçıysa (ön eleme turları dahil) 1.0, iç lig maçıysa 0.0.",
      "group": "base"
    },
    {
      "name": "home_goals_for",
      "dtype": "float64",
      "source": "football-data.co.uk + Transfermarkt maç sonuçları",
      "definition": "Takımın tarihi D'den KESİN OLARAK önceki son 10 maçında attığı gol ortalaması (maç kümesi elo_diff ile aynı; shift(1).rolling(10, min_periods=5); pencere sıfırlama ve bayatlık kuralı home_form ile aynı).",
      "group": "goals_form"
    },
    {
      "name": "away_goals_for",
      "dtype": "float64",
      "source": "football-data.co.uk + Transfermarkt maç sonuçları",
      "definition": "home_goals_for ile aynı hesaplama, deplasman takımı için.",
      "group": "goals_form"
    },
    {
      "name": "home_goals_against",
      "dtype": "float64",
      "source": "football-data.co.uk + Transfermarkt maç sonuçları",
      "definition": "home_goals_for ile aynı, takımın YEDİĞİ goller için.",
      "group": "goals_form"
    },
    {
      "name": "away_goals_against",
      "dtype": "float64",
      "source": "football-data.co.uk + Transfermarkt maç sonuçları",
      "definition": "home_goals_against ile aynı hesaplama, deplasman takımı için.",
      "group": "goals_form"
    },
    {
      "name": "mkt_elo_diff",
      "dtype": "float64",
      "source": "Piyasa Elo'su (football-data kapanış oranları + tüm maç sonuçları)",
      "definition": "mkt(ev, D) + 55.0 * (1 - neutral) - mkt(deplasman, D). Piyasa Elo motoru elo_diff ile BİREBİR aynıdır (maç kümesi, gün bazlı güncelleme, ısınma, yeni kulüp, geçici K, bayatlık), tek fark değişim formülüdür: oranı olan maçlarda Değişim = K_m * u * p * [w * (E_piyasa - E) + (1 - w) * G * (S - E)], oranı olmayan maçlarda (UEFA, Transfermarkt ligleri) K_m * u * p * G * (S - E). E_piyasa = p_ev + 0.5 * p_beraberlik; p = (1/oran) / toplam(1/oran) (marj normalize). Oran: ['PSC', 'AvgC', 'B365C', 'Avg', 'BbAv', 'B365', 'PS'] sırasındaki ilk geçerli üçlü (kapanış oranları önce). K_m (mkt_k), w (mkt_w) eğitimde ayarlanır, u = uefa_k_mult (elo_diff ile aynı); şemadaki elo_params. Oranlar yalnızca maçtan SONRA rating güncellemek için kullanılır; özellik D'den önceki ratingdir.",
      "group": "market"
    },
    {
      "name": "home_sot_share",
      "dtype": "float64",
      "source": "football-data.co.uk şut istatistikleri",
      "definition": "Takımın tarihi D'den KESİN OLARAK önceki, şut verisi olan son 10 maçında toplam(isabetli şut) / (toplam(isabetli şut) + toplam(rakibin isabetli şutu)). Şut verili maç sayısı 5'ten azsa NaN; pencere sıfırlama ve bayatlık kuralı home_form ile aynı (boşluk ve bayatlık yalnızca şut verili maçlar üzerinden). UEFA maçlarında şut verisi yoktur.",
      "group": "shots"
    },
    {
      "name": "away_sot_share",
      "dtype": "float64",
      "source": "football-data.co.uk şut istatistikleri",
      "definition": "home_sot_share ile aynı hesaplama, deplasman takımı için.",
      "group": "shots"
    },
    {
      "name": "home_shot_share",
      "dtype": "float64",
      "source": "football-data.co.uk şut istatistikleri",
      "definition": "home_sot_share ile aynı, tüm şutlar (HS/AS) için.",
      "group": "shots"
    },
    {
      "name": "away_shot_share",
      "dtype": "float64",
      "source": "football-data.co.uk şut istatistikleri",
      "definition": "home_shot_share ile aynı hesaplama, deplasman takımı için.",
      "group": "shots"
    }
  ],
  "params": {
    "ELO_BASE": 1500.0,
    "HOME_ELO_ADVANTAGE": 55.0,
    "ELO_MAX_STALENESS_DAYS": 400,
    "ELO_PROVISIONAL_MATCHES": 10,
    "ELO_PROVISIONAL_K_MULT": 2.0,
    "ELO_NEWCOMER_PERCENTILE": 25,
    "ELO_NEWCOMER_MIN_POOL": 6,
    "ELO_BURN_IN_PASSES": 3,
    "ELO_BURN_IN_END": "2014-07-01",
    "ELO_DATA_START": "2008-07-01",
    "FORM_WINDOW": 5,
    "FORM_MIN_MATCHES": 3,
    "FORM_MAX_GAP_DAYS": 200,
    "SQUAD_WINDOW_DAYS": 180,
    "SQUAD_TOP_N": 16,
    "SQUAD_MIN_PLAYERS": 11,
    "VALUATION_MAX_AGE_DAYS": 540,
    "SQUAD_REFERENCE_COUNTRIES": [
      "ENG",
      "ESP",
      "GER",
      "ITA",
      "FRA",
      "NED",
      "POR",
      "BEL",
      "TUR",
      "GRE",
      "SCO",
      "RUS",
      "UKR",
      "DEN"
    ],
    "POINTS": {
      "win": 3,
      "draw": 1,
      "loss": 0
    },
    "GOALS_FORM_WINDOW": 10,
    "GOALS_FORM_MIN_MATCHES": 5,
    "PLAYER_WINDOW_MATCHES": 5,
    "XI_SIZE": 11,
    "BENCH_SIZE": 7,
    "XI_MIN_VALUED": 8,
    "BENCH_MIN_VALUED": 3,
    "PLAYER_STATE_MAX_GAP_DAYS": 200,
    "VALUE_INDEX_WINDOW_DAYS": 365,
    "PRODUCTION_WINDOW_DAYS": 365,
    "PRODUCTION_MIN_MINUTES": 900,
    "UEFA_EXPERIENCE_DAYS": 1095,
    "CONTINUITY_MIN_MINUTES": 45,
    "REST_DAYS_CAP": 30,
    "UEFA_MAIN_COMPETITION_IDS": [
      "CL",
      "EL",
      "UCOL"
    ],
    "ODDS_PRIORITY": [
      "PSC",
      "AvgC",
      "B365C",
      "Avg",
      "BbAv",
      "B365",
      "PS"
    ],
    "SHOTS_WINDOW": 10,
    "SHOTS_MIN_MATCHES": 5,
    "SECOND_TIER_LEAGUES": [
      "D2",
      "E1",
      "F2",
      "I2",
      "SC1",
      "SP2"
    ]
  },
  "elo_params": {
    "k": 10.0,
    "uefa_k_mult": 3.0,
    "mkt_k": 10.0,
    "mkt_w": 0.5
  },
  "ensemble": {
    "weights": {
      "xgb": 0.15,
      "logreg": 0.15,
      "poisson": 0.7
    },
    "rho": -0.02997340327050495,
    "temperature": 0.928460494251485,
    "max_goals": 10
  },
  "class_order": [
    "home_win",
    "draw",
    "away_win"
  ],
  "component_params": {
    "xgb": {
      "learning_rate": 0.03,
      "max_depth": 3,
      "min_child_weight": 20,
      "colsample_bytree": 0.8,
      "reg_lambda": 2.0,
      "half_life": 8.0,
      "n_estimators": 334
    },
    "logreg": {
      "C": 1.0,
      "half_life": 4.0
    },
    "poisson": {
      "learning_rate": 0.03,
      "max_depth": 3,
      "min_child_weight": 50,
      "colsample_bytree": 0.8,
      "reg_lambda": 2.0,
      "half_life": 8.0,
      "n_estimators": 650
    }
  },
  "excluded_features": [
    {
      "name": "home_att_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_att_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_mid_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_mid_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_def_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_def_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_gk_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_gk_value",
      "reason": "'lines' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_value",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_value",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "xi_value_diff",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_star",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_star",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_bench_value",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_bench_value",
      "reason": "'xi_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_squad_value",
      "reason": "'squad_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_squad_value",
      "reason": "'squad_value' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_ga90",
      "reason": "'production' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_ga90",
      "reason": "'production' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_age",
      "reason": "'experience' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_age",
      "reason": "'experience' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_uefa_apps",
      "reason": "'experience' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_uefa_apps",
      "reason": "'experience' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_xi_last_match_share",
      "reason": "'continuity' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "away_xi_last_match_share",
      "reason": "'continuity' grubu --exclude-groups ile elle çıkarıldı"
    },
    {
      "name": "home_form",
      "reason": "'form' grubu CV ileri seçiminde modele eklenmedi"
    },
    {
      "name": "away_form",
      "reason": "'form' grubu CV ileri seçiminde modele eklenmedi"
    },
    {
      "name": "home_rest_days",
      "reason": "'rest' grubu CV ileri seçiminde modele eklenmedi"
    },
    {
      "name": "away_rest_days",
      "reason": "'rest' grubu CV ileri seçiminde modele eklenmedi"
    }
  ],
  "trained_at": "2026-11-29 09:26:21",
  "data_range": {
    "development": {
      "from": "2014-07-01",
      "to": "2025-06-30",
      "n": 73281,
      "n_uefa": 7736
    },
    "test": {
      "from": "2025-07-01",
      "to": "2026-11-24",
      "n": 9607,
      "n_uefa": 927
    }
  },
  "fitted_on": "geliştirme + test (--refit-all; test metrikleri bir önceki fit'e ait)",
  "data_end": "2026-11-24",
  "library_versions": {
    "python": "3.13.5",
    "xgboost": "3.4.1",
    "scikit-learn": "1.9.1",
    "scipy": "1.18.1",
    "pandas": "3.0.5",
    "numpy": "2.5.3",
    "joblib": "1.6.0"
  }
}
```
<!-- SCHEMA_JSON_END -->
