"""
DC Energy Optimization - İş Yükü Esneklik Profilleri
======================================================
Her profil, mevcut saate ve CPU yüküne göre ertelenebilir
iş yükü oranını (flexible_ratio) dinamik olarak belirler.

Profiller:
    1. Sabit          – her zaman aynı oran (baseline)
    2. Saat Tabanlı   – gece/gündüz penceresi
    3. Yük Tabanlı    – CPU yoğunluğuna göre
    4. Hibrit         – saat + yük birlikte

Kullanım:
    from algoritma.workload_profiles import get_profile, list_profiles

    profile = get_profile("hibrit")
    ratio = profile.get_flexible_ratio(hour=3, workload=0.25)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Type


# ─────────────────────────────────────────────────────────────
# Temel sınıf
# ─────────────────────────────────────────────────────────────

class WorkloadProfile:
    """
    Tüm profillerin türediği temel sınıf.
    Sadece `get_flexible_ratio` metodunu ezin (override).
    """

    #: Kısa tanımlayıcı isim (menüde gösterilir)
    name: str = "temel"
    #: Açıklama
    description: str = ""
    #: Normalizasyon için profildeki maksimum mümkün oran
    max_flexible_ratio: float = 0.30

    def get_flexible_ratio(self, hour: int, workload: float) -> float:
        """
        Dinamik esneklik oranını hesaplar.

        Args:
            hour     : Günün saati (0-23).
            workload : CPU yük oranı [0, 1].

        Returns:
            float: Ertelenebilir yük oranı [0, 1].
        """
        return self.max_flexible_ratio

    def __repr__(self) -> str:
        return f"<WorkloadProfile '{self.name}'>"


# ─────────────────────────────────────────────────────────────
# Profil 1 — Sabit
# ─────────────────────────────────────────────────────────────

class FixedProfile(WorkloadProfile):
    """
    Tüm saatler ve tüm yükler için sabit esneklik oranı.
    Baseline karşılaştırma profili.

    flexible_ratio = fixed_ratio  (her zaman)
    """

    name = "sabit"
    description = "Her saatte sabit %30 esnek yük — baseline profil"
    max_flexible_ratio = 0.30

    def __init__(self, fixed_ratio: float = 0.30):
        self.fixed_ratio = float(fixed_ratio)
        self.max_flexible_ratio = self.fixed_ratio

    def get_flexible_ratio(self, hour: int, workload: float) -> float:
        return self.fixed_ratio


# ─────────────────────────────────────────────────────────────
# Profil 2 — Saat Tabanlı
# ─────────────────────────────────────────────────────────────

class TimeBasedProfile(WorkloadProfile):
    """
    Gece/gündüz penceresine göre esneklik oranı belirlenir.
    Gece saatlerinde (22:00–06:00) batch işler yoğun → daha esnek.
    Gündüz (06:00–22:00) interactive trafik yoğun → daha kritik.

    flexible_ratio:
        22:00–06:00  →  0.50  (gece batch penceresi)
        06:00–22:00  →  0.15  (gündüz, SLA kritik)
    """

    name = "saat_tabanli"
    description = "Gece %50 / Gündüz %15 esnek yük — saat dilimine göre"
    max_flexible_ratio = 0.50

    def __init__(
        self,
        night_ratio: float = 0.50,
        day_ratio: float = 0.15,
        night_start: int = 22,
        night_end: int = 6,
    ):
        self.night_ratio = float(night_ratio)
        self.day_ratio   = float(day_ratio)
        self.night_start = int(night_start)
        self.night_end   = int(night_end)
        self.max_flexible_ratio = max(self.night_ratio, self.day_ratio)

    def get_flexible_ratio(self, hour: int, workload: float) -> float:
        h = int(hour) % 24
        is_night = (h >= self.night_start) or (h < self.night_end)
        return self.night_ratio if is_night else self.day_ratio


# ─────────────────────────────────────────────────────────────
# Profil 3 — Yük Tabanlı
# ─────────────────────────────────────────────────────────────

class LoadBasedProfile(WorkloadProfile):
    """
    CPU yüküne göre esneklik oranı belirlenir.
    Düşük yük → büyük çoğunluğu batch → yüksek esneklik.
    Yüksek yük → ağırlıklı interactive → düşük esneklik.

    flexible_ratio:
        workload < 0.35  →  0.50  (düşük yük → ağırlıklı batch)
        workload < 0.65  →  0.30  (orta yük → karışık)
        workload ≥ 0.65  →  0.10  (yüksek yük → ağırlıklı kritik)
    """

    name = "yuk_tabanli"
    description = "CPU<%35→%50 / CPU<%65→%30 / CPU≥%65→%10 esnek yük"
    max_flexible_ratio = 0.50

    def __init__(
        self,
        thresholds: tuple = (0.35, 0.65),
        ratios: tuple = (0.50, 0.30, 0.10),
    ):
        self.thresholds = thresholds
        self.ratios = ratios
        self.max_flexible_ratio = max(ratios)

    def get_flexible_ratio(self, hour: int, workload: float) -> float:
        w = float(workload)
        if w < self.thresholds[0]:
            return self.ratios[0]
        elif w < self.thresholds[1]:
            return self.ratios[1]
        else:
            return self.ratios[2]


# ─────────────────────────────────────────────────────────────
# Profil 4 — Hibrit (Saat + Yük)
# ─────────────────────────────────────────────────────────────

class HybridProfile(WorkloadProfile):
    """
    Saat dilimi VE CPU yükü birlikte değerlendirilir.
    En gerçekçi profil; hem operasyonel patern hem yük yoğunluğu dikkate alınır.

    flexible_ratio:
        Gece  + düşük yük  (< 0.50) →  0.55
        Gece  + yüksek yük (≥ 0.50) →  0.35
        Gündüz + düşük yük  (< 0.40) →  0.25
        Gündüz + yüksek yük (≥ 0.40) →  0.05
    """

    name = "hibrit"
    description = "Saat + CPU yüküne göre hibrit esneklik — en gerçekçi profil"
    max_flexible_ratio = 0.55

    def __init__(
        self,
        night_start: int = 22,
        night_end: int = 6,
        night_low_threshold: float = 0.50,
        day_low_threshold: float = 0.40,
        night_low_ratio: float = 0.55,
        night_high_ratio: float = 0.35,
        day_low_ratio: float = 0.25,
        day_high_ratio: float = 0.05,
    ):
        self.night_start        = int(night_start)
        self.night_end          = int(night_end)
        self.night_low_thr      = float(night_low_threshold)
        self.day_low_thr        = float(day_low_threshold)
        self.night_low_ratio    = float(night_low_ratio)
        self.night_high_ratio   = float(night_high_ratio)
        self.day_low_ratio      = float(day_low_ratio)
        self.day_high_ratio     = float(day_high_ratio)
        self.max_flexible_ratio = max(
            night_low_ratio, night_high_ratio,
            day_low_ratio,   day_high_ratio,
        )

    def get_flexible_ratio(self, hour: int, workload: float) -> float:
        h = int(hour) % 24
        w = float(workload)
        is_night = (h >= self.night_start) or (h < self.night_end)
        if is_night:
            return self.night_low_ratio if w < self.night_low_thr else self.night_high_ratio
        else:
            return self.day_low_ratio if w < self.day_low_thr else self.day_high_ratio


# ─────────────────────────────────────────────────────────────
# Profil Kaydı
# ─────────────────────────────────────────────────────────────

_PROFILE_REGISTRY: Dict[str, WorkloadProfile] = {
    "1": FixedProfile(),
    "2": TimeBasedProfile(),
    "3": LoadBasedProfile(),
    "4": HybridProfile(),
}


def list_profiles() -> list:
    """Mevcut profillerin kısa özet listesini döndürür."""
    return [
        {"key": k, "name": p.name, "description": p.description, "max_ratio": p.max_flexible_ratio}
        for k, p in _PROFILE_REGISTRY.items()
    ]


def get_profile(key: str) -> WorkloadProfile:
    """
    Anahtar ile profil döndürür.

    Args:
        key: "1" / "2" / "3" / "4" ya da isim ("sabit", "hibrit" vb.)

    Returns:
        WorkloadProfile nesnesi. Bulunamazsa FixedProfile() döner.
    """
    if key in _PROFILE_REGISTRY:
        return _PROFILE_REGISTRY[key]
    # İsimle de arama yap
    for p in _PROFILE_REGISTRY.values():
        if p.name == key:
            return p
    return FixedProfile()


def select_profile_interactive() -> WorkloadProfile:
    """
    Kullanıcıdan etkileşimli profil seçimi yapar.
    main.py menülerinde çağrılır.
    """
    profiles = list_profiles()
    print("\n  ── İş Yükü Esneklik Profili ─────────────────────────")
    for p in profiles:
        print(f"    {p['key']}. {p['name']:<18} — {p['description']}")
    print(f"  Seçiminiz [Enter = 1 (sabit)]: ", end="", flush=True)
    choice = input().strip()
    profile = get_profile(choice if choice else "1")
    print(f"  → Seçildi: {profile.name}  (maks esneklik: %{profile.max_flexible_ratio*100:.0f})")
    return profile
