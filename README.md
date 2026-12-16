# ⚽ QuantBet Pro — Value Bet & UEFA Analiz Terminali

**QuantBet Pro**, Avrupa futbol ligleri ve UEFA kupaları için geliştirilmiş, istatistiksel modelleme tabanlı bir **Value Bet (Değerli Oran) analiz ve backtest terminalidir**.

## Mimari ve Modüller

```text
bahis-analiz/
├── quantbet/
│   ├── config.py        # Dinamik sezon üretimi, lig/UEFA yapılandırması, normalize takım eşleştirme
│   ├── math_engine.py   # Vektörleştirilmiş İteratif Güç Motoru, Dixon-Coles (10×10), Pi-Rating, Power Devig, Kelly & Portföy Riski
│   ├── data_loader.py   # Retry/backoff destekli HTTP oturumu, Football-Data & The Odds API istemcileri
│   ├── external_data.py # Ücretsiz dış katmanlar: ClubElo, Understat gerçek NPxG (Top 5), API-Football sakatlık/cezalı
│   ├── line_movement.py # Oran hareketi (Opening vs Latest / Sharp Steam) takipçisi
│   ├── markets.py       # Genişletilmiş piyasalar: Asya Handikap, 1.5/3.5 Alt-Üst, Takım Golleri, İY, Korner & Kart, Skor Isı Haritası
│   ├── context_analytics.py # Canlı Lig Puan Durumu, Motivasyon (Stakes), H2H geçmişi ve "Neden Bu Tahmin?" açıklanabilirliği
│   ├── risk_lab.py      # Kalibrasyon Eğrisi (ECE), Oran Bandı Kârlılığı, Monte Carlo, Kombine EV ve Kişisel Bahis Defteri
│   ├── meta_model.py    # Katı OOS doğrulamalı L2-Regularized Multinomial Logistic Stacking (ML Meta-Model)
│   └── backtest.py      # Gerçek Expanding Walk-Forward simülasyonu, Yield, Max Drawdown, CLV ve Pinnacle Benchmark
├── tests/
│   └── test_quantbet.py # Çekirdek matematik, dış veri, oran hareketi, ML ve backtest birim testleri
├── app.py               # Streamlit arayüzü (Canlı Bülten, Manuel İddaa Hesaplayıcı, Tahmin Karnesi, Güç Endeksi)
├── optimize.py          # Sıfır veri sızıntılı (Strict OOS) haftalık Auto-ML kalibrasyonu
├── model_params.json    # Kalibre edilmiş lig parametreleri ve haftalık geçmiş
└── .github/workflows/   # CI testleri + haftalık otomatik kalibrasyon
```

## Modelleme Yaklaşımı

1. **Vektörleştirilmiş İteratif Hücum/Savunma Motoru (`np.bincount`)**:
   - İsabetli şut, isabetsiz şut ve kornerlerden kalibre edilmiş vekil xG hesabı.
   - İlk yarı 2+ farkla kopan maçlarda **Game-State** ağırlık düzeltmesi.
   - Çöp dakika gollerini yumuşatan **Winsorization** ve kırmızı kartlı maçlar için gürültü filtresi.
   - Gerçek takvim gününe göre üstel zaman bozunumu (*exponential time decay*).
2. **Dixon-Coles 10×10 Bivariate Poisson + Sezon Regresyonlu Pi-Rating**:
   - Düşük skor korelasyonu (`0-0`, `1-0`, `0-1`, `1-1`) için Dixon-Coles $\rho$ düzeltmesi.
   - Ev/deplasman ayrımlı Constantinou & Fenton Pi-Rating ve sezon geçişlerinde %25 mean-reversion.
3. **Piyasa Çıpalama ve Kalibrasyon**:
   - Favorite-longshot bias düzeltmeli **Power Devig**.
   - **Temperature Scaling** ile olasılık kalibrasyonu.
   - **Sıfır Veri Sızıntılı Auto-ML**: Optimizasyon penceresi ile son 60 maçlık doğrulama penceresi tamamen ayrıdır; aktif piyasalara (MS / AU) göre birleşik Log-Loss optimize edilir ve Pinnacle kapanış benchmark'ıyla kıyaslanır.
4. **Risk Yönetimi**:
   - Çeyrek Kelly kriteri + tek maç maksimum %2.5 kasa tavanı + bürolar arası belirsizlik (dispersion) çarpanı.
   - Günlük/bülten toplam maruziyet için oransal **Portföy Risk Tavanı** (varsayılan %12).

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

The Odds API anahtarını yerel ortamda `.streamlit/secrets.toml` içine ekleyebilirsiniz (`.gitignore` ile korunur):

```toml
ODDS_API_KEY = "YOUR_API_KEY"
API_FOOTBALL_KEY = "OPTIONAL_FREE_100_REQ_DAY_KEY"
```

### Testleri ve Manuel Kalibrasyonu Çalıştırma

```bash
python -m unittest discover -s tests -v
python optimize.py
```

## Yasal Uyarı

Bu proje yalnızca istatistiksel spor analitiği ve yazılım geliştirme/eğitim amaçlıdır. Hiçbir matematiksel model gelecekteki spor sonuçlarını garanti edemez; finansal veya bahis tavsiyesi niteliği taşımaz.
