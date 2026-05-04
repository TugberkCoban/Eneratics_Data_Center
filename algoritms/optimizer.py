"""
DC Energy Optimization - Ana Kontrolcü (Pipeline)
===================================================
Eğitim, çıkarım ve dashboard bağlantısını tek noktadan yönetir.

Kullanım:
    # 1. Eğitim
    optimizer = DCOptimizer(price_data, temp_data, workload_data)
    optimizer.train(total_episodes=300)

    # 2. Çıkarım (Dashboard'a veri gönder)
    result = optimizer.evaluate()
    comparison = optimizer.compare()

    # 3. Gerçek zamanlı tek adım karar
    decision = optimizer.decide(price=0.25, price_next=0.30, temp=22, ...)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from .environment import DCEnergyEnv
    from .agents import DCAgent
    from .trainer import HAPPOTrainer
    from .inference import InferenceEngine
    from .profiler import DataProfiler
    from .workload_profiles import WorkloadProfile, FixedProfile
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from algoritma.environment import DCEnergyEnv
    from algoritma.agents import DCAgent
    from algoritma.trainer import HAPPOTrainer
    from algoritma.inference import InferenceEngine
    from algoritma.profiler import DataProfiler
    from algoritma.workload_profiles import WorkloadProfile, FixedProfile

# Varsayılan model kayıt dizini (algoritma/ klasörü altında)
DEFAULT_MODEL_DIR = Path(__file__).parent / "trained_models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "dc_agent_final.pt"

# Sabit boyutlar
OBS_DIM = 11
ACT_DIM = 4

# Varsayılan profil yolu
DEFAULT_PROFILE_PATH = Path(__file__).parent / "data_profile.json"


class DCOptimizer:
    """
    HAPPO tabanlı veri merkezi enerji optimizasyon pipeline'ı.
    Eğitim, değerlendirme ve gerçek zamanlı karar verme işlevlerini
    tek sınıfta toplar.
    """

    def __init__(
        self,
        price_data: np.ndarray,
        temp_data: np.ndarray,
        workload_data: np.ndarray,
        dc_capacity_kw: float = 1000.0,
        bat_capacity_kwh: float = 500.0,
        bat_power_kw: float = 200.0,
        max_defer_hours: int = 4,
        sla_penalty_coef: float = 2.0,
        model_dir: str = None,
        model_path: str = None,
        workload_profile: "WorkloadProfile" = None,
    ):
        """
        Args:
            price_data    : Saatlik elektrik fiyatları ($/kWh).
            temp_data     : Saatlik dış sıcaklık (°C).
            workload_data : Saatlik CPU yükü [0, 1].
            dc_capacity_kw: IT kapasitesi (kW).
            bat_capacity_kwh: Batarya kapasitesi (kWh).
            bat_power_kw  : Anlık maks. şarj/deşarj gücü (kW).
            max_defer_hours: Maksimum erteleme süresi (saat). Aşılırsa SLA cezası.
            sla_penalty_coef: Zorla çalıştırmada ceza katsayısı.
            model_dir     : Model kayıt klasörü (varsayılan: trained_models/).
        """
        self.price_data    = np.array(price_data, dtype=np.float32)
        self.temp_data     = np.array(temp_data, dtype=np.float32)
        self.workload_data = np.array(workload_data, dtype=np.float32)

        self.dc_capacity_kw  = dc_capacity_kw
        self.bat_capacity_kwh = bat_capacity_kwh
        self.bat_power_kw    = bat_power_kw
        self.workload_profile = workload_profile if workload_profile is not None else FixedProfile()

        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # model_path verilmişse onu kullan, yoksa varsayılan son modeli
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = self.model_dir / "dc_agent_final.pt"

        # Profil: varsa diskten yükle, yoksa ham veriden oluştur
        profile_path = DEFAULT_PROFILE_PATH
        if profile_path.exists():
            self.profiler = DataProfiler.load(str(profile_path))
        else:
            self.profiler = DataProfiler().fit(price_data, temp_data, workload_data)
            self.profiler.save(str(profile_path))

        # Ortam (profil + SLA parametreleri)
        self.env = DCEnergyEnv(
            price_data=self.price_data,
            temp_data=self.temp_data,
            workload_data=self.workload_data,
            dc_capacity_kw=dc_capacity_kw,
            bat_capacity_kwh=bat_capacity_kwh,
            bat_power_kw=bat_power_kw,
            max_defer_hours=int(max_defer_hours),
            sla_penalty_coef=float(sla_penalty_coef),
            profiler=self.profiler,
            workload_profile=self.workload_profile,
        )

        # Ajan (HAPPO Actor-Critic) — boyutlar env'den alınır
        self.agent = DCAgent(
            obs_dim=self.env.observation_space.shape[0],
            act_dim=self.env.action_space.n,
        )

        # Eğer model zaten varsa yükle (boyut uyumsuzluğunda sessizce geç)
        if self.model_path.exists():
            try:
                self.agent.load(str(self.model_path))
            except RuntimeError:
                print(f"[UYARI] Model boyutu uyumsuz, yeni eğitim gerekiyor: {self.model_path.name}")
                self.model_path.unlink(missing_ok=True)  # eski modeli sil

        self.training_log = []

    # ──────────────────────────────────────────────────────────
    # 1. EĞİTİM
    # ──────────────────────────────────────────────────────────

    def train(
        self,
        total_episodes: int = 300,
        n_steps: int = 2048,
        ppo_epochs: int = 10,
        clip_param: float = 0.2,
        entropy_coef: float = 0.01,
        save_every: int = 50,
        profile_pool: list = None,
    ) -> list:
        """
        HAPPO algoritması ile modeli eğitir.

        Args:
            total_episodes: Toplam eğitim episode sayısı.
            n_steps       : Her episode'da toplanacak adım sayısı.
            ppo_epochs    : PPO güncellemesinde mini-batch döngüsü.
            clip_param    : PPO kırpma parametresi (ε).
            entropy_coef  : Entropi bonusu katsayısı (keşif teşviki).
            save_every    : Kaç episode'da bir ara model kaydedilsin.
            profile_pool  : WorkloadProfile listesi. Verilirse her episode başında
                            listeden rastgele profil seçilir (domain randomization).
                            None → mevcut tek profil sabit kalır.

        Returns:
            list: Eğitim log kayıtları.
        """
        trainer = HAPPOTrainer(
            env=self.env,
            agent=self.agent,
            n_steps=n_steps,
            ppo_epochs=ppo_epochs,
            clip_param=clip_param,
            entropy_coef=entropy_coef,
            total_episodes=total_episodes,
            save_dir=str(self.model_dir),
            save_every=save_every,
            profile_pool=profile_pool,
        )
        self.training_log = trainer.train()

        # Güncel ağırlıkları yeniden yükle (trainer içinde kaydedildi)
        self.agent.load(str(self.model_path))
        return self.training_log

    # ──────────────────────────────────────────────────────────
    # 2. DEĞERLENDİRME
    # ──────────────────────────────────────────────────────────

    def evaluate(self, deterministic: bool = True) -> pd.DataFrame:
        """
        Eğitilmiş modeli tüm veri üzerinde çalıştırır.
        Her saat için aksiyon, maliyet ve SoC bilgisi döner.

        Returns:
            pd.DataFrame: Saatlik karar ve maliyet tablosu.
        """
        engine = InferenceEngine(
            model_path=str(self.model_path),
            price_data=self.price_data,
            temp_data=self.temp_data,
            workload_data=self.workload_data,
            dc_capacity_kw=self.dc_capacity_kw,
            bat_capacity_kwh=self.bat_capacity_kwh,
            bat_power_kw=self.bat_power_kw,
        )
        return engine.run(deterministic=deterministic)


    def generate_sla_report(self, output_dir: str = "reports", deterministic: bool = True) -> dict:
        """
        SLA ihlal raporunu oluşturur ve CSV'ye kaydeder.
        
        Args:
            output_dir: Rapor çıktı dizini
            deterministic: Deterministik aksiyon seçimi
            
        Returns:
            dict: SLA özetçesi
        """
        import os
        from datetime import datetime
        
        # Çıktı dizini oluştur
        os.makedirs(output_dir, exist_ok=True)
        
        # Inference çalıştır
        engine = InferenceEngine(
            model_path=str(self.model_path),
            price_data=self.price_data,
            temp_data=self.temp_data,
            workload_data=self.workload_data,
            dc_capacity_kw=self.dc_capacity_kw,
            bat_capacity_kwh=self.bat_capacity_kwh,
            bat_power_kw=self.bat_power_kw,
        )
        df = engine.run(deterministic=deterministic)
        
        # SLA summary
        summary = engine.sla_summary
        
        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # Detaylı CSV - Tüm saatlik veriler
        detail_csv = os.path.join(output_dir, f"{timestamp}_sla_detail.csv")
        df.to_csv(detail_csv, index=False)
        
        # SLA özet raporu
        summary_text = f"""
╔════════════════════════════════════════════════════════════╗
║              SLA İHLAL RAPORU
║              {timestamp}
╚════════════════════════════════════════════════════════════╝

📊 ÖZET İSTATİSTİKLER:
──────────────────────────────────────────────────────────────
  • Toplam SLA İhlali:         {summary['total_sla_breaches']} kez
  • Toplam Erteleme Saati:     {summary['total_deferred_hours']} saat
  • İhlal Sayısı:              {summary['num_violations']} olay

🔴 İHLAL AYRINTI:
──────────────────────────────────────────────────────────────
"""
        
        if summary['num_violations'] == 0:
            summary_text += "  ✅ SLA ihlaline rastlanmamıştır!"
        else:
            for i, violation in enumerate(summary['violations_list'], 1):
                summary_text += f"""
  [{i}] Step: {violation['step']}, Hour: {violation['hour']:02d}:00
      • Bekleyen İş: {violation['deferred_kwh']:.2f} kWh
      • Erteleme Yaşı: {violation['defer_age']} saat
      • Uygulanan Ceza: ${violation['penalty']:.4f}
"""
        
        summary_text += f"""
📈 ENERJI VE MALİYET:
──────────────────────────────────────────────────────────────
  • Toplam Enerji Maliyeti:    ${df['energy_cost'].sum():.2f}
  • Toplam SLA Cezası:         ${df['sla_penalty'].sum():.4f}
  • Ortalama Erteleme:         {df['deferred_kwh'].mean():.2f} kWh/saat
  • Maks Erteleme:             {df['deferred_kwh'].max():.2f} kWh

📋 ÇIKTI DOSYALARI:
──────────────────────────────────────────────────────────────
  ✓ Detaylı Rapor: {detail_csv}

"""
        
        # Raporu dosyaya kaydet
        summary_csv = os.path.join(output_dir, f"{timestamp}_sla_summary.txt")
        with open(summary_csv, 'w', encoding='utf-8') as f:
            f.write(summary_text)
        
        print(summary_text)
        
        return {
            "summary": summary,
            "dataframe": df,
            "detail_csv": detail_csv,
            "summary_txt": summary_csv,
        }

    def compare(self, deterministic: bool = True) -> dict:
        """
        Model ile baseline (hiçbir şey yapma) arasındaki tasarrufu karşılaştırır.

        Returns:
            dict:
                model_cost    : Model ile toplam maliyet ($)
                baseline_cost : Baseline toplam maliyet ($)
                savings       : Tasarruf miktarı ($)
                savings_pct   : Tasarruf yüzdesi (%)
                action_counts : Aksiyon türü sayıları
                model_df      : Saatlik model verisi
                baseline_df   : Saatlik baseline verisi
        """
        engine = InferenceEngine(
            model_path=str(self.model_path),
            price_data=self.price_data,
            temp_data=self.temp_data,
            workload_data=self.workload_data,
            dc_capacity_kw=self.dc_capacity_kw,
            bat_capacity_kwh=self.bat_capacity_kwh,
            bat_power_kw=self.bat_power_kw,
        )
        return engine.compare_with_baseline(deterministic=deterministic)

    # ──────────────────────────────────────────────────────────
    # 3. GERÇEK ZAMANLI TEK ADIM KARAR (Dashboard İçin)
    # ──────────────────────────────────────────────────────────

    def decide(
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
        Dashboard'dan gelen anlık sensör verileri için karar üretir.

        Returns:
            dict:
                action       : 0=Şarj, 1=Deşarj, 2=Normal
                action_label : Türkçe açıklama
                confidence   : Modelin kararına olan güveni [0, 1]
                probs        : Tüm aksiyonların olasılık dağılımı
        """
        engine = InferenceEngine(
            model_path=str(self.model_path),
            price_data=self.price_data,
            temp_data=self.temp_data,
            workload_data=self.workload_data,
        )
        return engine.predict_single(
            price=price,
            price_next=price_next,
            temp=temp,
            temp_next=temp_next,
            workload=workload,
            workload_next=workload_next,
            soc=soc,
            hour=hour,
        )

    # ──────────────────────────────────────────────────────────
    # 4. FINE-TUNING (İnce Ayar)
    # ──────────────────────────────────────────────────────────

    def fine_tune(
        self,
        base_model_path: str,
        profile,                        # WorkloadProfile nesnesi
        total_episodes: int = 100,
        n_steps: int = 168,
        lr_factor: float = 0.1,         # Orijinal LR'a çarpan (varsayılan: 10x düşük)
        ppo_epochs: int = 5,
        clip_param: float = 0.1,        # Fine-tune'da daha dar kırpma
        entropy_coef: float = 0.005,    # Daha az keşif (bilgi sabitleniyor)
        save_every: int = 25,
        output_suffix: str = None,      # None → profil ismi kullanılır
    ) -> list:
        """
        Mevcut bir modeli belirli bir profile özel ince ayarla.

        Akış:
            1. base_model_path'ten ağırlıkları yükle
            2. Optimizer LR'ını küçült (lr_factor ile)
            3. Sadece verilen profil ile kısa eğitim yap
            4. Fine-tuned modeli dc_agent_{suffix}_finetuned.pt olarak kaydet

        Args:
            base_model_path  : Başlangıç modeli (.pt dosyası).
            profile          : İnce ayar yapılacak WorkloadProfile nesnesi.
            total_episodes   : Fine-tune episode sayısı (genellikle 50-150).
            n_steps          : Her episode adım sayısı.
            lr_factor        : LR çarpanı. 0.1 → orijinalin 1/10'u.
            ppo_epochs       : PPO güncelleme epoch sayısı.
            clip_param       : PPO kırpma parametresi (daha dar → daha temkinli).
            entropy_coef     : Entropi katsayısı (düşük → mevcut davranışı koru).
            save_every       : Ara snapshot sıklığı.
            output_suffix    : Çıkış dosya adı son eki. None → profil ismi.

        Returns:
            list: Eğitim log kayıtları.
        """
        # 1. Baz modeli yükle (eval modunu train moduna çevir)
        self.agent.load(base_model_path)
        self.agent.actor.train()
        self.agent.critic.train()

        # 2. Öğrenme oranını düşür
        # Mevcut LR'ları optimizer'dan oku, factor ile çarp
        current_actor_lr  = self.agent.actor_optimizer.param_groups[0]["lr"]
        current_critic_lr = self.agent.critic_optimizer.param_groups[0]["lr"]
        ft_actor_lr  = current_actor_lr  * lr_factor
        ft_critic_lr = current_critic_lr * lr_factor
        self.agent.set_learning_rate(lr_actor=ft_actor_lr, lr_critic=ft_critic_lr)
        print(f"\n[Fine-Tune] Profil: {profile.name}")
        print(f"[Fine-Tune] LR: actor {current_actor_lr:.2e} → {ft_actor_lr:.2e}  |  critic {current_critic_lr:.2e} → {ft_critic_lr:.2e}")

        # 3. Ortam profilini güncelle
        self.env.workload_profile = profile

        # 4. Fine-tune'a özel save klasörü
        suffix = output_suffix or profile.name
        ft_save_dir = self.model_dir / "finetuned"
        ft_save_dir.mkdir(parents=True, exist_ok=True)

        # 5. Trainer ile eğit (tek profil, profile_pool=None)
        trainer = HAPPOTrainer(
            env=self.env,
            agent=self.agent,
            n_steps=n_steps,
            ppo_epochs=ppo_epochs,
            clip_param=clip_param,
            entropy_coef=entropy_coef,
            total_episodes=total_episodes,
            save_dir=str(ft_save_dir),
            save_every=save_every,
            profile_pool=None,          # sabit tek profil
        )
        ft_log = trainer.train()

        # 6. Fine-tuned modeli kaydet
        ft_model_path = ft_save_dir / f"dc_agent_{suffix}_finetuned.pt"
        self.agent.save(str(ft_model_path))
        print(f"\n[Fine-Tune] Tamamlandı → {ft_model_path}")

        # 7. LR'ı orijinaline döndür (nesne tekrar kullanılacaksa)
        self.agent.set_learning_rate(lr_actor=current_actor_lr, lr_critic=current_critic_lr)

        return ft_log

