"""
DC Energy Optimization - Veri Profilleyici
============================================
KVKK uyumlu veri profilleme modülü.

Ham veriye erişmek yerine verinin istatistiksel özetini çıkarır
ve bu özeti (profili) kaydeder. Model bundan sonra ham veri değil,
profil üzerinden normalize edilmiş değerler kullanır.

Saklananlar (profil dosyası):
    - Her değişken için yüzdelikler (p1, p5, p25, p50, p75, p95, p99)
    - Mean, std, min, max
    - Saatlik ortalama profil (0-23 her saat için tipik değer)
    - Değişkene özgü dağılım özeti

Saklanmayanlar (ham veri):
    - Gerçek ölçüm değerleri
    - Zaman damgaları
    - Lokasyon bilgisi
    - Kimliğe bağlanabilecek herhangi bir bilgi

Kullanım:
    # Tek seferlik profil çıkarma (ham veriye erişimin olduğu ilk kurulum)
    profiler = DataProfiler()
    profiler.fit(price_data, temp_data, workload_data)
    profiler.save("data_profile.json")

    # Sonraki kullanımlarda (ham veriye erişim gerekmez)
    profiler = DataProfiler.load("data_profile.json")
    norm_price = profiler.normalize("price", 0.35)
    synthetic  = profiler.generate_synthetic(n_hours=24)
"""

import json
import numpy as np
from pathlib import Path


# Varsayılan profil kayıt yolu
DEFAULT_PROFILE_PATH = Path(__file__).parent / "data_profile.json"


class DataProfiler:
    """
    Veri profili oluşturur, kaydeder ve yükler.
    Ham veriye erişim gerektiren tek adım: fit().
    Sonrasında tüm işlemler profil üzerinden yürür.
    """

    # Profili oluşturmak için kullanılan özellikler
    VARIABLES = ["price", "temp", "workload"]

    def __init__(self):
        self.profiles: dict = {}       # Her değişken için istatistikler
        self.hourly_profiles: dict = {} # Her saat için tipik değerler
        self._fitted = False

    # ──────────────────────────────────────────────────────────
    # 1. PROFİL OLUŞTURMA (Tek seferlik, ham veri gerektirir)
    # ──────────────────────────────────────────────────────────

    def fit(
        self,
        price_data: np.ndarray,
        temp_data: np.ndarray,
        workload_data: np.ndarray,
    ) -> "DataProfiler":
        """
        Ham veriden istatistiksel profil çıkarır.
        Ham veri bu fonksiyon dışına çıkmaz; sadece özetler saklanır.

        Args:
            price_data    : Saatlik elektrik fiyatları.
            temp_data     : Saatlik dış sıcaklık.
            workload_data : Saatlik CPU yükü.
        Returns:
            self (zincirleme kullanım için)
        """
        datasets = {
            "price":    np.array(price_data, dtype=np.float64),
            "temp":     np.array(temp_data, dtype=np.float64),
            "workload": np.array(workload_data, dtype=np.float64),
        }

        for name, data in datasets.items():
            self.profiles[name] = self._compute_stats(data)

        # Saatlik ortalama profiller (0-23 her saat için)
        # Her veri dizisi kendi uzunluğuna göre saat indeksi üretir
        for name, data in datasets.items():
            hours = np.arange(len(data)) % 24
            hourly_means = []
            hourly_stds  = []
            for h in range(24):
                mask = hours == h
                vals = data[mask]
                hourly_means.append(float(vals.mean()) if len(vals) > 0 else 0.0)
                hourly_stds.append(float(vals.std())   if len(vals) > 0 else 0.0)
            self.hourly_profiles[name] = {
                "mean": hourly_means,
                "std":  hourly_stds,
            }

        self._fitted = True
        return self

    def _compute_stats(self, data: np.ndarray) -> dict:
        """
        Bir dizinin istatistiksel özetini çıkarır.
        Ham değerler yerine dağılım bilgisi saklanır.
        """
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        pct_values  = np.percentile(data, percentiles).tolist()

        return {
            "count":       int(len(data)),
            "mean":        float(data.mean()),
            "std":         float(data.std()),
            "min":         float(data.min()),
            "max":         float(data.max()),
            "percentiles": {str(p): v for p, v in zip(percentiles, pct_values)},
            # IQR: olağandışı değerleri yakalamak için
            "iqr_low":  float(np.percentile(data, 25) - 1.5 * (np.percentile(data, 75) - np.percentile(data, 25))),
            "iqr_high": float(np.percentile(data, 75) + 1.5 * (np.percentile(data, 75) - np.percentile(data, 25))),
        }

    # ──────────────────────────────────────────────────────────
    # 2. KAYDET / YÜKLE
    # ──────────────────────────────────────────────────────────

    def save(self, path: str = None) -> str:
        """
        Profili JSON dosyasına kaydeder (ham veri içermez).
        """
        self._check_fitted()
        path = Path(path) if path else DEFAULT_PROFILE_PATH
        payload = {
            "profiles":        self.profiles,
            "hourly_profiles": self.hourly_profiles,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[Profil] Kaydedildi → {path}")
        return str(path)

    @classmethod
    def load(cls, path: str = None) -> "DataProfiler":
        """
        Kaydedilmiş profili yükler.
        """
        path = Path(path) if path else DEFAULT_PROFILE_PATH
        if not path.exists():
            raise FileNotFoundError(f"Profil dosyası bulunamadı: {path}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls()
        obj.profiles        = payload["profiles"]
        obj.hourly_profiles = payload["hourly_profiles"]
        obj._fitted = True
        print(f"[Profil] Yüklendi ← {path}")
        return obj

    # ──────────────────────────────────────────────────────────
    # 3. NORMALİZASYON (Ham veri gerektirmez)
    # ──────────────────────────────────────────────────────────

    def normalize(self, variable: str, value: float, method: str = "minmax") -> float:
        """
        Tek bir değeri profil istatistiklerine göre normalize eder.
        Ham veriye erişim gerekmez.

        Args:
            variable : "price", "temp" veya "workload"
            value    : Normalize edilecek ham değer
            method   : "minmax" veya "zscore"
        Returns:
            float: [0, 1] aralığında normalize değer (minmax)
                   veya z-skoru (zscore)
        """
        self._check_fitted()
        stats = self.profiles[variable]

        if method == "minmax":
            vmin = stats["min"]
            vmax = stats["max"]
            if vmax - vmin < 1e-9:
                return 0.5
            return float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
        elif method == "zscore":
            return float((value - stats["mean"]) / (stats["std"] + 1e-9))
        else:
            raise ValueError(f"Bilinmeyen method: {method}. 'minmax' veya 'zscore' kullanın.")

    def normalize_array(self, variable: str, values: np.ndarray, method: str = "minmax") -> np.ndarray:
        """Bir dizi değeri toplu normalize eder."""
        return np.array([self.normalize(variable, v, method) for v in values], dtype=np.float32)

    def is_anomaly(self, variable: str, value: float) -> bool:
        """
        Gelen değerin profil dışında (anomali) olup olmadığını kontrol eder.
        IQR yöntemi kullanır.
        """
        self._check_fitted()
        stats = self.profiles[variable]
        return value < stats["iqr_low"] or value > stats["iqr_high"]

    # ──────────────────────────────────────────────────────────
    # 4. SENTETİK VERİ ÜRETİMİ (Ham veri gerektirmez)
    # ──────────────────────────────────────────────────────────

    def generate_synthetic(self, n_hours: int = 24, seed: int = None) -> dict:
        """
        Profil dağılımına uygun sentetik veri üretir.
        Ham veriye erişim olmadan model test etmeyi sağlar.

        Args:
            n_hours : Üretilecek saat sayısı.
            seed    : Tekrarlanabilirlik için rastgele tohum.
        Returns:
            dict: price, temp, workload dizileri
        """
        self._check_fitted()
        rng = np.random.default_rng(seed)
        result = {}

        for var in self.VARIABLES:
            stats = self.profiles[var]
            hourly = self.hourly_profiles[var]

            synthetic = []
            for h in range(n_hours):
                hour_idx = h % 24
                mu  = hourly["mean"][hour_idx]
                sig = max(hourly["std"][hour_idx], 1e-6)
                val = rng.normal(mu, sig)
                # Profil sınırları içinde tut
                val = np.clip(val, stats["min"], stats["max"])
                synthetic.append(float(val))

            result[var] = np.array(synthetic, dtype=np.float32)

        return result

    # ──────────────────────────────────────────────────────────
    # 5. ÖZET RAPOR
    # ──────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """
        Profil özetini döndürür. Dashboard'da gösterilebilir.
        """
        self._check_fitted()
        report = {}
        for var in self.VARIABLES:
            s = self.profiles[var]
            report[var] = {
                "min":    round(s["min"], 4),
                "max":    round(s["max"], 4),
                "mean":   round(s["mean"], 4),
                "std":    round(s["std"], 4),
                "median": round(s["percentiles"]["50"], 4),
                "p25":    round(s["percentiles"]["25"], 4),
                "p75":    round(s["percentiles"]["75"], 4),
            }
        return report

    def print_summary(self):
        """Profil özetini konsola yazdırır."""
        self._check_fitted()
        print("\n" + "=" * 50)
        print("  Veri Profili Özeti (Ham Veri İçermez)")
        print("=" * 50)
        for var, stats in self.summary().items():
            print(f"\n  [{var.upper()}]")
            for k, v in stats.items():
                print(f"    {k:<8}: {v}")
        print("=" * 50 + "\n")

    # ──────────────────────────────────────────────────────────
    # Yardımcı
    # ──────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "Profil henüz oluşturulmadı. Önce fit() çağırın veya load() ile yükleyin."
            )

    @property
    def is_fitted(self) -> bool:
        return self._fitted
