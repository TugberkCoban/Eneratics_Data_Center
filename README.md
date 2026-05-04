# Veri Merkezi Enerji Optimizasyonu

Bu klasör, `dc-rl` (SustainDC) projesindeki HARL tabanlı çok ajanlı pekiştirmeli öğrenme algoritmalarının bağımsız, KVKK uyumlu ve dashboard'a entegre edilebilir versiyonunu içerir.

---

## Klasör Yapısı

```
Eneratics/
├── README.md
├── algoritms/                     # ← Ana optimizasyon paketi (ML motoru)
│   ├── __init__.py
│   ├── profiler.py                # KVKK uyumlu veri profilleyici
│   ├── environment.py             # Gymnasium ortamı (State/Action/Reward)
│   ├── agents.py                  # Actor-Critic sinir ağları (HAPPO mimarisi)
│   ├── trainer.py                 # HAPPO eğitim döngüsü
│   ├── inference.py               # Çıkarım motoru ve baseline karşılaştırma
│   ├── optimizer.py               # Ana kontrolcü (pipeline yöneticisi)
│   ├── data_profile.json          # (Otomatik oluşur) KVKK uyumlu veri özeti
│   └── trained_models/            # (Otomatik oluşur) Eğitilmiş model dosyaları
├── dashboard/
│   ├── dashboard_server.py        # HTTP sunucusu (port 8765)
│   └── index.html                 # Dashboard arayüzü
├── data/
│   ├── tou_prices_24h.csv         # Örnek saatlik fiyat verisi
│   ├── CarbonIntensity/           # Karbon yoğunluğu CSV'leri
│   └── Workload/                  # CPU yük profili CSV'leri
└── reports/                       # Simülasyon çıktı raporları
```

---

## Genel Çalışma Mantığı

Sistem üç aşamalı bir pipeline üzerinden çalışır:

```
[Veri] → [Profil Çıkar] → [Eğit] → [Karar Ver] → [Dashboard]
```

### Aşama 1 — Veri Profilleme (KVKK Uyumu)

`DataProfiler`, ham veriye erişim gerektiren tek ve tek seferlik adımdır.

**Ham veriden çıkarılan istatistikler:**

- Her değişken (fiyat, sıcaklık, iş yükü) için: min, max, mean, std, yüzdelikler (p1→p99)
- Saat bazlı ortalama profil (0–23 her saat için tipik değer ve standart sapma)
- IQR tabanlı anomali sınırları

**Kaydedilen:** `data_profile.json` — Ham değer içermez, sadece istatistik özeti.
**Sonraki tüm adımlarda:** Yalnızca bu profil kullanılır, ham veriye bir daha erişilmez.

```python
profiler = DataProfiler()
profiler.fit(price_data, temp_data, workload_data)
profiler.save("algoritma/data_profile.json")
```

---

### Aşama 2 — Ortam (Environment)

**Dosya:** `environment.py` — `gymnasium.Env` alt sınıfı

Her adımda modele verilen **durum vektörü (9 boyut):**

| İndeks | Değişken        | Açıklama                                        |
| ------- | ----------------- | ------------------------------------------------- |
| 0       | `price`         | Mevcut elektrik fiyatı (profil ile normalize)    |
| 1       | `price_next`    | Bir sonraki saatin fiyat tahmini                  |
| 2       | `temp`          | Dış ortam sıcaklığı (profil ile normalize)  |
| 3       | `temp_next`     | Bir sonraki saatin sıcaklık tahmini             |
| 4       | `workload`      | CPU iş yükü [0, 1]                             |
| 5       | `workload_next` | Bir sonraki saatin iş yükü tahmini             |
| 6       | `soc`           | Batarya doluluk oranı [0, 1]                     |
| 7       | `hour_sin`      | Günün saati — sinüs kodlaması (çevrimsel)   |
| 8       | `hour_cos`      | Günün saati — kosinüs kodlaması (çevrimsel) |

> Normalizasyon ham min/max ile değil, `DataProfiler` profili üzerinden yapılır.

**Aksiyon uzayı (3 ayrık değer):**

| Aksiyon | Açıklama                |
| ------- | ------------------------- |
| 0       | Bataryayı Şarj Et       |
| 1       | Bataryayı Deşarj Et     |
| 2       | Normal Çalışma (Bekle) |

**Ödül fonksiyonu (enerji odaklı):**

```
reward = -(net_power_kw * price) / normalizer
```

PUE, dış sıcaklığa göre dinamik olarak hesaplanır:

```
PUE = pue_base + max(0, (temp - 20) / 5) × 0.05
```

---

### Aşama 3 — Sinir Ağları (Agents)

**Dosya:** `agents.py`

`dc-rl` projesindeki HARL/HAPPO mimarisinden ilham alınan Actor-Critic yapısı:

- **ActorNetwork:** MLP → Categorical dağılım → Aksiyon seç
- **CriticNetwork:** MLP → V(s) değer tahmini
- Ağırlık başlatma: Ortogonal init (HARL standardı)
- Aktivasyon: Tanh
- Optimizer: Adam (lr_actor=3e-4, lr_critic=1e-3)

---

### Aşama 4 — Eğitim (Trainer)

**Dosya:** `trainer.py` — `HAPPOTrainer` sınıfı

**Algoritma: HAPPO (Heterogeneous-Agent Proximal Policy Optimization)**

`dc-rl`'deki `OnPolicyHARunner` ile aynı güncelleme mantığı:

1. **Rollout:** Ortamda `n_steps` adım yürü → buffer doldur
2. **GAE:** Geriye doğru avantaj hesapla (γ=0.99, λ=0.95)
3. **Avantaj Normalizasyonu:** `(adv - mean) / (std + 1e-8)`
4. **Mini-batch PPO:** `ppo_epochs` kez karıştırılmış mini-batch ile:
   - Actor kaybı: Clipped Surrogate (ε=0.2)
   - Critic kaybı: MSE × 0.5
   - Entropi bonusu: +0.01 × entropy (keşif teşviki)
5. **Gradient Clipping:** max_grad_norm=0.5

```
Tip: Eğitim her 50 episode'da ara model kaydeder.
     Son model: trained_models/dc_agent_final.pt
```

---

### Aşama 5 — Çıkarım (Inference)

**Dosya:** `inference.py` — `InferenceEngine` sınıfı

Üç kullanım modu:

**a) Toplu değerlendirme** (`run()`):
Tüm veri üzerinde adım adım karar → her saat için DataFrame

**b) Baseline karşılaştırma** (`compare_with_baseline()`):
Model vs. tüm aksiyonlar=2 (hiçbir şey yapmama)
→ tasarruf miktarı ve yüzdesi

**c) Gerçek zamanlı tek adım** (`predict_single()`):
Dashboard'dan gelen anlık sensör verisi → aksiyon + güven skoru + anomali uyarısı

---

### Aşama 6 — Ana Kontrolcü (Optimizer)

**Dosya:** `optimizer.py` — `DCOptimizer` sınıfı

Tüm pipeline'ı tek noktadan yönetir:

```python
from dashboard.algoritma import DCOptimizer

# Kurulum (profil yoksa ham veriden otomatik oluşturur)
opt = DCOptimizer(price_data, temp_data, workload_data)

# Eğitim
opt.train(total_episodes=300)

# Değerlendirme
result = opt.compare()
print(f"Tasarruf: %{result['savings_pct']:.1f}")

# Gerçek zamanlı karar (dashboard için)
decision = opt.decide(price=0.30, price_next=0.45, temp=24, ...)
# → {"action": 1, "action_label": "Deşarj Et", "confidence": 0.87}
```

---

### Aşama 7 — Dashboard

**Dosya:** `dashboard_server.py` + `index.html`

HTTP sunucusu (port 8765), `reports/` klasöründeki simülasyon çıktılarını arayüze sunar.

**Sonraki adım:** `optimizer.py` → `dashboard_server.py` entegrasyonu

- `/api/train` endpoint: eğitimi tetikler
- `/api/evaluate` endpoint: karşılaştırma sonuçlarını döner
- `/api/decide` endpoint: anlık karar döner

Sunucuyu başlatmak için:

```bash
python dashboard/dashboard_server.py
# → http://localhost:8765
```

---

## Veri Akışı (Özet)

```
Ham Veri (tek seferlik)
    ↓
DataProfiler.fit() → data_profile.json   [Ham veri buraya kadar]
    ↓
DCEnergyEnv (profil üzerinden normalize)
    ↓
HAPPOTrainer → dc_agent_final.pt
    ↓
InferenceEngine.predict_single(anlık sensör)
    ↓
DCOptimizer.decide() → {"action": ..., "confidence": ...}
    ↓
Dashboard API → index.html
```

---

## Bağımlılıklar

```
numpy
pandas
torch
gymnasium
```

---

## Menü Seçenekleri (Kullanıcı Arayüzü)

Ana program **`main.py`** çalıştırıldığında aşağıdaki menü sunar:

| Menü        | Seçenek            | Açıklama                                                                                                          |
| ------------ | ------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **1**  | 🎓 Eğitim          | HAPPO algoritması ile modeli eğit (veri seçimi → adım sayısı → profil modu → SLA parametreleri → eğitim) |
| **2**  | 📊 Profilleme       | Ham veriden istatistiksel profil oluştur (KVKK uyumlu)                                                             |
| **3**  | 🔍 Değerlendirme   | Eğitilmiş modeli değerlendir: tek profil veya 4 profil karşılaştırması                                      |
| **4**  | ⚡ Tekil Karar      | Anlık sensör verisi ile tek adım karar üret                                                                     |
| **5**  | 📈 Grafik           | 8-panel görselleştirme (güç, maliyet, batarya, iş yükü, erteleme vb.)                                        |
| **6**  | 📋 SLA Raporu       | SLA ihlalleri ve uyarılarının detaylı raporu                                                                    |
| **7**  | 🖥️ Dashboard      | Web arayüzü sunucusunu başlat (http://localhost:8765)                                                            |
| **8**  | 🔄 Model Yönetimi  | Eğitilmiş modeli yükle/sil/listeyle                                                                              |
| **9**  | ℹ️ Sistem Bilgisi | Proje yapısı, veri dosyaları, profil durumu göster                                                              |
| **10** | 🚪 Çıkış        | Programdan çık                                                                                                    |

### SLA Parametreleri

Menü 1 (Eğitim) ve Menü 3 (Değerlendirme) başlangıcında aşağıdaki parametreler sorgulanır:

1. **Max Erteleme Saati** (`max_defer_hours`):

   - Bir işin kaç saat ertelenebileceği
   - Varsayılan: 4 saat
   - SLA ihlali cezası: saatin 2 sonrasında başlayan yumuşak uyarı → saatin 4'ünde tam ceza
2. **SLA Ceza Katsayısı** (`sla_penalty_coef`):

   - Deadline'ı geçen işe uygulanacak ceza çarpanı
   - Varsayılan: 2.0
   - Ödül fonksiyonuna eklenir: `reward -= deferred_kw × price × penalty_coef`

> **Hatırlatma:** Son kullanılan değerler otomatik kaydedilir (`.sla_config.json`). Menü sırasında Enter tuşu basılması önceki değerleri önerir.

### İş Yükü Profilleri (FAZ 1.2)

Menü 1 (Eğitim) ve Menü 3 (Değerlendirme) için 4 farklı İş Yükü Profili mevcuttur:

| Profil                     | Esneklik Stratejisi                                 | Kullanım Senaryosu                                | Tasarruf Beklentisi |
| -------------------------- | --------------------------------------------------- | -------------------------------------------------- | ------------------- |
| **1. Sabit**         | Her saatte %30 erteleme hakkı                      | Baseline — karşılaştırma standardı           | ~12%                |
| **2. Saat Tabanlı** | Gece (22:00-06:00) %50 / Gündüz (06:00-22:00) %15 | 24/7 hizmet; gece işleri esnek                    | ~18%                |
| **3. Yük Tabanlı** | CPU<%35→%50 / %35-65→%30 / ≥%65→%10             | Yük arttıkça erteleme azalır (kritik zamanlar) | ~16%                |
| **4. Hibrit**        | Saat + CPU kombinasyonu                             | En gerçekçi profil — her iki faktöre göre     | ~21%                |

**Menü 1 Profil Seçimi:**

- Tek profil → Seçilen profilde eğitim
- Karma eğitim (önerilen) → Tüm 4 profilde dönüşümlü eğitim (Domain Randomization)

**Menü 3 Değerlendirme Modu:**

- Tek Profil Değerlendir → Seçilen profille karşılaştırma
- 4 Profil Karşılaştır (önerilen) → Tüm 4 profilin karşılaştırmalı raporu

---

## Report Klasör Yapısı

Simülasyon sonuçları otomatik olarak tarih ve kategori bazında organize edilir:

```
reports/
├── 2026/
│   ├── Nisan/
│   │   ├── Hafta-14/
│   │   │   ├── grafik/
│   │   │   │   └── 2026-04-04_16-02-21_ai_vs_gercek.png
│   │   │   ├── sla/
│   │   │   │   ├── 2026-04-04_16-02-21_detay.csv
│   │   │   │   └── 2026-04-04_16-02-21_rapor.txt
│   │   │   ├── degerlendirme/
│   │   │   │   └── 2026-04-04_16-02-21_sonuc.csv
│   │   │   └── model-test/
│   │   │       └── 2026-04-04_16-02-21_test.csv
│   │   ├── Hafta-15/
│   │   │   └── [aynı yapı]
```

**Kategoriler:**

- `grafik/` — 8-panel görselleştirmeler
- `sla/` — SLA ihlali raporları (detay CSV + özet TXT)
- `degerlendirme/` — Model performans analizi
- `model-test/` — Model test sonuçları

---
