"""
DC Energy Optimization - Çıkarım Motoru (Inference)
======================================================
Eğitilmiş HAPPO modelini yükler ve yeni veriler üzerinde 
kararlar üretir. Dashboard entegrasyonu için ana API budur.

Kullanım:
    engine = InferenceEngine("models/dc_agent_final.pt", price_data, temp_data, workload_data)
    result = engine.run()
    # result → DataFrame veya liste (her saat için karar + maliyet analizi)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from .environment import DCEnergyEnv
    from .agents import DCAgent
    from .profiler import DataProfiler
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from algoritma.environment import DCEnergyEnv
    from algoritma.agents import DCAgent
    from algoritma.profiler import DataProfiler

# Sabit boyutlar (environment.py ile senkronize)
OBS_DIM = 11
ACT_DIM = 4
ACTION_LABELS = {0: "Şarj Et", 1: "Deşarj Et", 2: "Normal", 3: "Ertele"}


class InferenceEngine:
    """
    Eğitilmiş modeli yükler ve yeni veriler üzerinde simülasyon yapar.
    """

    def __init__(
        self,
        model_path: str,
        price_data: np.ndarray,
        temp_data: np.ndarray,
        workload_data: np.ndarray,
        dc_capacity_kw: float = 1000.0,
        bat_capacity_kwh: float = 500.0,
        bat_power_kw: float = 200.0,
    ):
        """
        Args:
            model_path    : Eğitilmiş model dosyası (.pt).
            price_data    : Saatlik enerji fiyatları.
            temp_data     : Saatlik dış sıcaklık.
            workload_data : Saatlik CPU yükü [0, 1].
        """
        self.model_path = Path(model_path)

        # Ortam
        self.env = DCEnergyEnv(
            price_data=price_data,
            temp_data=temp_data,
            workload_data=workload_data,
            dc_capacity_kw=dc_capacity_kw,
            bat_capacity_kwh=bat_capacity_kwh,
            bat_power_kw=bat_power_kw,
        )

        # Ajan
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.n
        self.agent = DCAgent(obs_dim=obs_dim, act_dim=act_dim)

        if self.model_path.exists():
            self.agent.load(str(self.model_path))
        else:
            print(f"[UYARI] Model dosyası bulunamadı: {model_path}")
            print("         Eğitim yapmadan rastgele politika kullanılacak.")

    # ──────────────────────────────────────────────────────────
    # Ana Çıkarım Fonksiyonu
    # ──────────────────────────────────────────────────────────

    def run(self, deterministic: bool = True) -> pd.DataFrame:
        """
        Tüm veri seti üzerinde adım adım karar verir.

        Args:
            deterministic: True ise en yüksek olasılıklı aksiyon seçilir.
                           False ise rastgele örnekleme yapılır.
        Returns:
            pd.DataFrame: Her saat için detaylı analiz tablosu.
        """
        obs, _ = self.env.reset()
        records = []
        done = False

        while not done:
            action, log_prob = self.agent.get_action(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            records.append({
                "hour":           info["hour"],
                "price":          info["price"],
                "temp":           info["temp"],
                "workload":       info["workload"],
                "pue":            round(info["pue"], 3),
                "action":         action,
                "action_label":   ACTION_LABELS.get(action, str(action)),
                "soc":            round(info["soc"], 3),
                "net_power_kw":   round(info["net_power_kw"], 2),
                "baseline_kw":    round(info["baseline_kw"], 2),
                "energy_cost":    round(info["energy_cost"], 4),
                "deferred_kwh":   round(info.get("deferred_kwh", 0.0), 2),
                "defer_age":      info.get("defer_age", 0),
                "sla_penalty":    round(info.get("sla_penalty", 0.0), 4),
                "sla_breach_count": info.get("sla_breach_count", 0),
                "total_deferred_hours": info.get("total_deferred_hours", 0),
                "num_violations": info.get("num_violations", 0),
                "reward":         round(reward, 4),
            })

        df = pd.DataFrame(records)
        
        # SLA özeti
        self.sla_summary = {
            "total_sla_breaches": self.env.sla_breach_count,
            "total_deferred_hours": self.env.total_deferred_hours,
            "num_violations": len(self.env.sla_violations),
            "violations_list": self.env.sla_violations,
        }
        
        return df

    # ──────────────────────────────────────────────────────────
    # Baseline (Kural Yok) ile Karşılaştırma
    # ──────────────────────────────────────────────────────────

    def compare_with_baseline(self, deterministic: bool = True) -> dict:
        """
        Model kararları ile hiçbir aksiyon almama (action=2 hep) 
        karşılaştırmasını yapar.

        Returns:
            dict: Özet karşılaştırma metrikleri.
        """
        # Model simülasyonu
        model_df = self.run(deterministic=deterministic)
        model_cost = model_df["energy_cost"].sum()

        # Baseline simülasyonu (tüm aksiyonlar = 2/Normal)
        baseline_env = DCEnergyEnv(
            price_data=self.env.price_data,
            temp_data=self.env.temp_data,
            workload_data=self.env.workload_data,
            dc_capacity_kw=self.env.dc_capacity_kw,
            bat_capacity_kwh=self.env.bat_capacity_kwh,
            bat_power_kw=self.env.bat_power_kw,
        )
        obs, _ = baseline_env.reset()
        baseline_cost = 0.0
        baseline_records = []
        done = False

        while not done:
            obs, reward, terminated, truncated, info = baseline_env.step(2)
            done = terminated or truncated
            baseline_cost += info["energy_cost"]
            baseline_records.append({
                "hour": info["hour"],
                "energy_cost": info["energy_cost"],
                "baseline_kw": info["baseline_kw"],
            })

        baseline_df = pd.DataFrame(baseline_records)

        # Tasarruf hesapla
        savings = baseline_cost - model_cost
        savings_pct = (savings / baseline_cost * 100) if baseline_cost > 0 else 0.0

        # Aksiyon dağılımı
        action_counts = model_df["action_label"].value_counts().to_dict()

        return {
            "model_cost":    round(model_cost, 4),
            "baseline_cost": round(baseline_cost, 4),
            "savings":       round(savings, 4),
            "savings_pct":   round(savings_pct, 2),
            "action_counts": action_counts,
            "model_df":      model_df,
            "baseline_df":   baseline_df,
        }

    # ──────────────────────────────────────────────────────────
    # Tek Adım Karar (Gerçek Zamanlı Dashboard İçin)
    # ──────────────────────────────────────────────────────────

    def predict_single(
        self,
        price: float,
        price_next: float,
        temp: float,
        temp_next: float,
        workload: float,
        workload_next: float,
        soc: float,
        hour: int,
    ) -> dict:
        """
        Dashboard'dan gelen anlık veri için tek adımlık karar üretir.
        Normalizasyon profil üzerinden yapılır; ham değerlere model dokunmaz.

        Returns:
            dict: action, action_label, güven skoru
        """
        import torch

        profiler = self.env.profiler

        # Anomali kontrolü: profil dışındaki değerler için uyarı
        warnings = []
        for var, val in [("price", price), ("temp", temp), ("workload", workload)]:
            if profiler.is_anomaly(var, val):
                warnings.append(f"{var}={val:.3f} profil dışında")

        hour_sin = (np.sin(2 * np.pi * hour / 24) + 1.0) / 2.0
        hour_cos = (np.cos(2 * np.pi * hour / 24) + 1.0) / 2.0

        obs = np.array([
            profiler.normalize("price",    price),
            profiler.normalize("price",    price_next),
            profiler.normalize("temp",     temp),
            profiler.normalize("temp",     temp_next),
            profiler.normalize("workload", workload),
            profiler.normalize("workload", workload_next),
            float(np.clip(soc, 0, 1)),
            float(hour_sin),
            float(hour_cos),
            0.0,   # deferred_queue_norm = 0 (tek adım, kuyruk bilgisi yok)
            0.0,   # sla_urgency = 0
        ], dtype=np.float32)

        # Model tahmini
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.agent.device)
        with torch.no_grad():
            dist = self.agent.actor(obs_t)
            probs = dist.probs.squeeze(0).cpu().numpy()
            action = int(probs.argmax())

        return {
            "action":       action,
            "action_label": ACTION_LABELS.get(action, str(action)),
            "confidence":   round(float(probs[action]), 3),
            "probs": {
                "charge":    round(float(probs[0]), 3),
                "discharge": round(float(probs[1]), 3),
                "idle":      round(float(probs[2]), 3),
                "defer":     round(float(probs[3]), 3),
            },
            "anomaly_warnings": warnings,
        }
