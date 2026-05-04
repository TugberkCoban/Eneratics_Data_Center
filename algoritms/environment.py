"""
DC Energy Optimization - Gymnasium Ortamı
==========================================
SustainDC projesindeki ortam mantığına göre tasarlanmış,
bağımsız çalışan bir Gym ortamı.

State (Gözlem Vektörü) - her step'te modele verilen bilgiler:
    [0] price            : Normalize edilmiş elektrik fiyatı
    [1] price_next       : Bir sonraki saatin normalize fiyatı (look-ahead)
    [2] temp             : Normalize dış sıcaklık
    [3] temp_next        : Bir sonraki saatin sıcaklığı
    [4] workload         : CPU iş yükü [0, 1]
    [5] workload_next    : Bir sonraki saatin iş yükü tahmini
    [6] soc              : Batarya doluluk oranı [0, 1]
    [7] hour_sin         : Saatin sinüs kodlaması (çevrimsel)
    [8] hour_cos         : Saatin kosinüs kodlaması (çevrimsel)

Actions (Aksiyonlar):
    0 → Bataryayı Şarj Et
    1 → Bataryayı Deşarj Et
    2 → Normal Çalışma (Hiçbir Şey Yapma)

Reward (Ödül):
    Saatlik enerji maliyetini minimize etmek.
    reward = -(it_power * pue * price) / normalizer
    Batarya deşarjında fiyat etkisi düşürülür (tasarruf sağlanır).
"""

import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path

try:
    from .profiler import DataProfiler
    from .workload_profiles import WorkloadProfile, FixedProfile
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from algoritma.profiler import DataProfiler
    from algoritma.workload_profiles import WorkloadProfile, FixedProfile


class DCEnergyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        price_data: np.ndarray,
        temp_data: np.ndarray,
        workload_data: np.ndarray,
        dc_capacity_kw: float = 1000.0,
        bat_capacity_kwh: float = 500.0,
        bat_power_kw: float = 200.0,
        pue_base: float = 1.45,
        workload_profile: "WorkloadProfile" = None,
        max_defer_hours: int = 4,
        sla_penalty_coef: float = 2.0,
        profiler: "DataProfiler" = None,
    ):
        """
        Args:
            price_data       : 1-D dizi, saatlik elektrik fiyatları ($/kWh).
            temp_data        : 1-D dizi, saatlik dış sıcaklık (°C).
            workload_data    : 1-D dizi, saatlik CPU yükü [0, 1].
            dc_capacity_kw   : Veri merkezi IT kapasitesi (kW).
            bat_capacity_kwh : Maksimum batarya kapasitesi (kWh).
            bat_power_kw     : Maksimum anlık şarj/deşarj gücü (kW).
            pue_base         : Temel PUE değeri (soğutma + IT).
            workload_profile : WorkloadProfile nesnesi. Varsayılan: FixedProfile(%30).
            max_defer_hours  : Maksimum erteleme süresi (saat). Aşılırsa SLA cezası.
            sla_penalty_coef : Zorla çalıştırmada ceza katsayısı.
            profiler         : DataProfiler nesnesi. Verilmezse otomatik oluşturulur.
        """
        super().__init__()

        # Verileri sakla
        self.price_data = np.array(price_data, dtype=np.float32)
        self.temp_data = np.array(temp_data, dtype=np.float32)
        self.workload_data = np.array(workload_data, dtype=np.float32)
        self.n_steps = len(price_data)

        # Veri merkezi parametreleri
        self.dc_capacity_kw = dc_capacity_kw
        self.bat_capacity_kwh = bat_capacity_kwh
        self.bat_power_kw = bat_power_kw
        self.pue_base = pue_base
        self.workload_profile = workload_profile if workload_profile is not None else FixedProfile()
        self.max_defer_hours = int(max_defer_hours)
        self.sla_penalty_coef = float(sla_penalty_coef)

        # Profil: dışarıdan verilmezse ham veriden otomatik oluştur (ilk kurulum)
        if profiler is not None and profiler.is_fitted:
            self.profiler = profiler
        else:
            self.profiler = DataProfiler().fit(price_data, temp_data, workload_data)

        # Profil üzerinden min/max (ham veri değil)
        self.price_min = self.profiler.profiles["price"]["min"]
        self.price_max = self.profiler.profiles["price"]["max"]
        self.temp_min  = self.profiler.profiles["temp"]["min"]
        self.temp_max  = self.profiler.profiles["temp"]["max"]

        # Gözlem uzayı: 11 boyutlu kutu [0, 1]
        # [0-8]: fiyat, fiyat_next, sıcaklık, sıcaklık_next, yük, yük_next, soc, hour_sin, hour_cos
        # [9]  : deferred_queue_norm  — bekleyen esnek iş yükü oranı
        # [10] : sla_urgency          — SLA baskısı (0=yok, 1=kritik)
        self.observation_space = spaces.Box(
            low=np.zeros(11, dtype=np.float32),
            high=np.ones(11, dtype=np.float32),
            dtype=np.float32,
        )

        # Aksiyon uzayı: 4 ayrık değer
        # 0=şarj, 1=deşarj, 2=bekle, 3=esnek iş ertele
        self.action_space = spaces.Discrete(4)

        # Baseline referans değeri (ödülü normalize etmek için)
        avg_it_power = self.workload_data.mean() * self.dc_capacity_kw
        avg_total_power = avg_it_power * self.pue_base
        avg_price = self.price_data.mean()
        self._reward_normalizer = float(avg_total_power * avg_price) + 1e-6

        # Normalizasyon için profildeki maksimum oran (deferred_queue_norm hesabında)
        self._max_flex_ratio = self.workload_profile.max_flexible_ratio

        # Durum değişkenleri
        self.current_step = 0
        self.soc = 0.5          # Batarya doluluk oranı
        self.deferred_kwh = 0.0  # Bekleyen ertelenmiş iş (kWh)
        self.defer_age = 0       # Kaç saattir erteleniyor
        # SLA tracking
        self.sla_violations = []      # Liste: {'step', 'hour', 'deferred_kwh', 'defer_age', 'penalty'}
        self.sla_breach_count = 0     # Kaç kez SLA aşıldı
        self.total_deferred_hours = 0 # Toplam erteleme saati

    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        t = self.current_step
        t_next = min(t + 1, self.n_steps - 1)

        price = self.price_data[t]
        price_next = self.price_data[t_next]
        temp = self.temp_data[t]
        temp_next = self.temp_data[t_next]
        workload = self.workload_data[t]
        workload_next = self.workload_data[t_next]
        hour = t % 24

        # Normalizasyon: ham değer değil, profil istatistikleri kullanılır
        # deferred_queue_norm: maksimum biriken yük = maks_esnek_oran × kapasite × max_saat
        max_deferred = self.dc_capacity_kw * self._max_flex_ratio * self.max_defer_hours + 1e-6
        obs = np.array([
            self.profiler.normalize("price",    price),
            self.profiler.normalize("price",    price_next),
            self.profiler.normalize("temp",     temp),
            self.profiler.normalize("temp",     temp_next),
            self.profiler.normalize("workload", workload),
            self.profiler.normalize("workload", workload_next),
            float(self.soc),
            float((np.sin(2 * np.pi * hour / 24) + 1.0) / 2.0),
            float((np.cos(2 * np.pi * hour / 24) + 1.0) / 2.0),
            float(np.clip(self.deferred_kwh / max_deferred, 0.0, 1.0)),
            float(np.clip(self.defer_age / self.max_defer_hours, 0.0, 1.0)),
        ], dtype=np.float32)

        return obs

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.soc = 0.5
        self.deferred_kwh = 0.0
        self.defer_age = 0
        self.sla_violations = []
        self.sla_breach_count = 0
        self.total_deferred_hours = 0
        return self._get_obs(), {}

    def step(self, action: int):
        t = self.current_step
        price = float(self.price_data[t])
        temp = float(self.temp_data[t])
        workload = float(self.workload_data[t])

        # PUE sıcaklığa bağlı: her +5°C için +0.05 artır
        temp_factor = max(0.0, (temp - 20) / 5) * 0.05
        pue = self.pue_base + temp_factor

        # Baseline (referans): hiç erteleme yok, tam yük çalışıyor
        baseline_total_kw = workload * self.dc_capacity_kw * pue

        # ── 1. SLA zorunlu çalıştırma kontrolü ─────────────────────────────
        sla_penalty = 0.0
        # Soft SLA: deadline öncesi kademeli baskı (son 2 saatte artar)
        soft_warning_start = max(1, self.max_defer_hours - 2)
        if self.defer_age >= soft_warning_start and self.deferred_kwh > 0 and self.defer_age < self.max_defer_hours:
            urgency_ratio = (self.defer_age - soft_warning_start + 1) / (self.max_defer_hours - soft_warning_start + 1)
            sla_penalty = (self.deferred_kwh * price * self.sla_penalty_coef * urgency_ratio * 0.3
                           / self._reward_normalizer)
        if self.defer_age >= self.max_defer_hours and self.deferred_kwh > 0:
            # SLA aşıldı: kuyruk zorla boşaltılır + ceza
            sla_penalty = (self.deferred_kwh * price * self.sla_penalty_coef
                           / self._reward_normalizer)
            # SLA ihlali kaydı
            self.sla_violations.append({
                'step': t,
                'hour': t % 24,
                'deferred_kwh': self.deferred_kwh,
                'defer_age': self.defer_age,
                'penalty': sla_penalty
            })
            self.sla_breach_count += 1
            # Zorla çalıştır: bu saat erteleme yapamaz
            action = min(action, 2)  # action 3 artık geçersiz

        # ── 2. Esnek iş ertele vs çalıştır ──────────────────────────────
        if action == 3:  # Ertele
            # Dinamik oran: profile'dan saat + yük'e göre hesapla
            hour_now = int(t % 24)
            flex_ratio = self.workload_profile.get_flexible_ratio(hour_now, workload)
            flexible_kwh = workload * self.dc_capacity_kw * flex_ratio
            self.deferred_kwh += flexible_kwh
            self.defer_age += 1
            self.total_deferred_hours += 1
            active_it_kw = workload * self.dc_capacity_kw * (1.0 - flex_ratio)
            bat_action = 2  # erteleme sırasında batarya bekler
        else:             # Normal çalıştırma: kuyruk boşalır
            deferred_to_run = self.deferred_kwh
            self.deferred_kwh = 0.0
            self.defer_age = 0
            active_it_kw = workload * self.dc_capacity_kw + deferred_to_run
            bat_action = action

        # ── 3. Batarya aksiyonu ────────────────────────────────────────
        bat_delta_kwh = 0.0
        infeasible_penalty = 0.0
        if bat_action == 0:   # Şarj et
            if self.soc >= 1.0 - 1e-4:   # Tam dolu → imkansız
                infeasible_penalty = 0.25
                bat_action = 2
            else:
                charge = min(self.bat_power_kw, (1.0 - self.soc) * self.bat_capacity_kwh)
                bat_delta_kwh = charge
                self.soc = min(1.0, self.soc + charge / self.bat_capacity_kwh)
        elif bat_action == 1:  # Deşarj et
            if self.soc <= 1e-4:          # Tamamen boş → imkansız
                infeasible_penalty = 0.25
                bat_action = 2
            else:
                discharge = min(self.bat_power_kw, self.soc * self.bat_capacity_kwh)
                bat_delta_kwh = -discharge
                self.soc = max(0.0, self.soc - discharge / self.bat_capacity_kwh)
        # bat_action == 2: Bekle

        # ── 4. Net güç ve maliyet ──────────────────────────────────────
        pue_it_kw  = active_it_kw * pue
        net_power_kw = max(0.0, pue_it_kw + bat_delta_kwh)
        cost = net_power_kw * price  # 1 saatlik adım

        # Ödül: maliyet minimize + SLA cezası + imkansız aksiyon cezası
        reward = -(cost / self._reward_normalizer) - sla_penalty - infeasible_penalty

        # Bir sonraki adıma geç
        self.current_step += 1
        terminated = self.current_step >= self.n_steps
        truncated = False

        obs = self._get_obs() if not terminated else np.zeros(11, dtype=np.float32)

        info = {
            "step":              t,
            "hour":              t % 24,
            "price":             price,
            "temp":              temp,
            "workload":          workload,
            "pue":               pue,
            "action":            action,
            "soc":               self.soc,
            "net_power_kw":      net_power_kw,
            "baseline_kw":       baseline_total_kw,
            "energy_cost":       cost,
            "deferred_kwh":      self.deferred_kwh,
            "defer_age":         self.defer_age,
            "sla_penalty":       sla_penalty,
            "infeasible_penalty": infeasible_penalty,
            "sla_breach_count":  self.sla_breach_count,
            "total_deferred_hours": self.total_deferred_hours,
            "num_violations":    len(self.sla_violations),
        }

        return obs, reward, terminated, truncated, info
