"""
Ana Çalıştırma Scripti
Eneratics - Veri Merkezi Enerji Optimizasyon Sistemi
"""
import os
import sys
from pathlib import Path

# Proje kökünü path'e ekle
sys.path.insert(0, str(Path(__file__).parent))

# Varsayılan veri yolları
DATA_DIR        = Path(__file__).parent / "data"
PRICES_DIR      = DATA_DIR / "prices"
WORKLOAD_DIR    = DATA_DIR / "workload"
WEATHER_DIR     = DATA_DIR / "weather"
MODEL_PATH      = Path(__file__).parent / "algoritma" / "trained_models" / "dc_agent_final.pt"
PROFILE_PATH    = Path(__file__).parent / "algoritma" / "data_profile.json"
REPORTS_DIR     = Path(__file__).parent / "reports"
SLA_CONFIG_FILE = Path(__file__).parent / ".sla_config.json"

AYLAR_TR = {
    1: "Ocak", 2: "Subat", 3: "Mart", 4: "Nisan", 5: "Mayis", 6: "Haziran",
    7: "Temmuz", 8: "Agustos", 9: "Eylul", 10: "Ekim", 11: "Kasim", 12: "Aralik"
}

def load_last_sla_config() -> dict:
    """Son kullanılan SLA parametrelerini ve profil tipini yükle. Yoksa varsayılanları döndür."""
    import json
    default = {"max_defer_hours": 4, "sla_penalty_coef": 2.0, "workload_profile_type": "sabit"}
    if not SLA_CONFIG_FILE.exists():
        return default
    try:
        with open(SLA_CONFIG_FILE, "r") as f:
            cfg = json.load(f)
            return {
                "max_defer_hours": cfg.get("max_defer_hours", 4),
                "sla_penalty_coef": cfg.get("sla_penalty_coef", 2.0),
                "workload_profile_type": cfg.get("workload_profile_type", "sabit")
            }
    except Exception:
        return default

def save_sla_config(max_defer_hours: int, sla_penalty_coef: float, workload_profile_type: str = "sabit"):
    """Kullanılan SLA parametrelerini ve profil tipini kaydet."""
    import json
    try:
        with open(SLA_CONFIG_FILE, "w") as f:
            json.dump({
                "max_defer_hours": max_defer_hours, 
                "sla_penalty_coef": sla_penalty_coef,
                "workload_profile_type": workload_profile_type
            }, f)
    except Exception:
        pass  # sessiz geç

def reports_subdir(kategori: str = "") -> Path:
    """Yil/Ay-Adı/Hafta-N altklasoru olusturur ve döndürür.
    Örn: reports/2026/Nisan/Hafta-18/  veya  reports/2026/Nisan/Hafta-18/charts/
    """
    import datetime
    now = datetime.datetime.now()
    hafta = now.isocalendar()[1]
    ay_ad = AYLAR_TR[now.month]
    sub = REPORTS_DIR / str(now.year) / ay_ad / f"Hafta-{hafta}"
    if kategori:
        sub = sub / kategori
    sub.mkdir(parents=True, exist_ok=True)
    return sub


def print_banner():
    print("\n" + "=" * 70)
    print(" " * 10 + "⚡ Eneratics - DC Enerji Optimizasyon Sistemi ⚡")
    print("=" * 70)
    print("HAPPO (Heterogeneous-Agent PPO) tabanlı pekiştirmeli öğrenme ile")
    print("veri merkezi enerji maliyetini ve karbon ayak izini azaltır.")
    print()
    print("Özellikler:")
    print("  • HAPPO RL algoritması ile batarya optimizasyonu")
    print("  • KVKK uyumlu istatistiksel veri profilleme")
    print("  • Gerçek zamanlı anomali tespiti")
    print("  • Baseline (idle) ile maliyet karşılaştırması")
    print("=" * 70 + "\n")


def check_directories():
    for d in [DATA_DIR, PRICES_DIR, WORKLOAD_DIR, WEATHER_DIR, MODEL_PATH.parent, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print("✓ Dizinler hazır\n")


def check_data():
    """Veri klasörlerini ve mevcut dosyaları kontrol et."""
    price_files    = list(PRICES_DIR.glob("*.csv"))   if PRICES_DIR.exists()   else []
    workload_files = list(WORKLOAD_DIR.glob("*.csv")) if WORKLOAD_DIR.exists() else []
    weather_files  = list(WEATHER_DIR.glob("*.csv"))  if WEATHER_DIR.exists()  else []

    print("Veri Klasörleri:")
    print(f"  prices/   → {len(price_files):>2} dosya  ({', '.join(f.name for f in price_files) or 'boş — sentetik kullanılacak'})")
    print(f"  workload/ → {len(workload_files):>2} dosya  ({', '.join(f.name for f in workload_files) or 'boş — sentetik kullanılacak'})")
    print(f"  weather/  → {len(weather_files):>2} dosya  ({', '.join(f.name for f in weather_files) or 'boş — sentetik kullanılacak'})")
    print()
    return True


def _list_csv(folder: Path) -> list:
    """Klasördeki CSV dosyalarını isime göre sıralı listele."""
    if not folder.exists():
        return []
    return sorted(folder.glob("*.csv"))


def select_data_sources() -> dict:
    """
    Kullanıcıdan her veri kategorisi için dosya seçimi ister.
    Returns: {"price": Path|None, "workload": Path|None, "weather": Path|None}
             None → sentetik veri kullan.
    """
    print("\n  ── Veri Kaynağı Seçimi ──────────────────────────────")
    selections = {}

    for category, folder, label in [
        ("price",    PRICES_DIR,   "Fiyat"),
        ("workload", WORKLOAD_DIR, "İş Yükü"),
        ("weather",  WEATHER_DIR,  "Hava/Sıcaklık"),
    ]:
        files = _list_csv(folder)
        print(f"\n  [{label}]  ({folder.name}/)")
        if not files:
            print("    Klasörde CSV bulunamadı → Sentetik veri kullanılacak.")
            selections[category] = None
            continue

        print("    0. Sentetik veri (rassal üret)")
        for i, f in enumerate(files, 1):
            size_kb = f.stat().st_size // 1024
            print(f"    {i}. {f.name:<45} [{size_kb} KB]")

        sec = input(f"  Seçiminiz (0-{len(files)}) [1]: ").strip() or "1"
        if sec.isdigit() and 1 <= int(sec) <= len(files):
            selections[category] = files[int(sec) - 1]
            print(f"  → Seçildi: {files[int(sec)-1].name}")
        else:
            selections[category] = None
            print("  → Sentetik veri kullanılacak.")

    print("  ─────────────────────────────────────────────────────\n")
    return selections


def load_data(price_file=None, workload_file=None, weather_file=None, n=168):
    """Seçilen dosyalardan veri yükle; None olanlar için sentetik veri üret."""
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n = max(1, int(n))  # en az 1 adım
    sources = {}

    # ── Fiyat ──────────────────────────────────────────────
    pf = Path(price_file) if price_file else None
    if pf and pf.exists():
        df_p = pd.read_csv(pf)
        price_col = [c for c in df_p.columns if "price" in c.lower() or "cost" in c.lower()]
        raw = df_p[price_col[0]].values if price_col else df_p.iloc[:, 1].values
        price = np.tile(raw, (n // len(raw)) + 1)[:n].astype(np.float32)
        sources["fiyat"] = f"{pf.name} ({len(raw)} satır → {n} saate tile'dı)"
    else:
        defaults = _list_csv(PRICES_DIR)
        if defaults:
            df_p = pd.read_csv(defaults[0])
            price_col = [c for c in df_p.columns if "price" in c.lower() or "cost" in c.lower()]
            raw = df_p[price_col[0]].values if price_col else df_p.iloc[:, 1].values
            price = np.tile(raw, (n // len(raw)) + 1)[:n].astype(np.float32)
            sources["fiyat"] = f"{defaults[0].name} (otomatik seçildi)"
        else:
            price = np.random.uniform(0.10, 0.45, n).astype(np.float32)
            sources["fiyat"] = "Sentetik (rassal üniform [0.10, 0.45])"

    # ── Sıcaklık ───────────────────────────────────────────
    wf = Path(weather_file) if weather_file else None
    if wf and wf.exists():
        df_t = pd.read_csv(wf)
        temp_col = [c for c in df_t.columns if "temp" in c.lower()]
        raw_t = df_t[temp_col[0]].values if temp_col else df_t.iloc[:, 1].values
        temp = np.tile(raw_t, (n // len(raw_t)) + 1)[:n].astype(np.float32)
        sources["sıcaklık"] = f"{wf.name} ({len(raw_t)} satır → {n} saate tile'dı)"
    else:
        temp = np.random.uniform(15, 35, n).astype(np.float32)
        sources["sıcaklık"] = "Sentetik (rassal üniform [15, 35]°C)"

    # ── İş Yükü ────────────────────────────────────────────
    wlf = Path(workload_file) if workload_file else None
    if wlf and wlf.exists():
        df_w = pd.read_csv(wlf)
        cpu_col = [c for c in df_w.columns if "cpu" in c.lower() or "util" in c.lower()]
        if cpu_col:
            raw_w = df_w[cpu_col[0]].values
        else:
            raw_w = df_w.iloc[:, 1].values
        if raw_w.max() > 1.5:          # 0-100 ölçeğini 0-1'e çevir
            raw_w = raw_w / 100.0
        workload = np.tile(raw_w, (n // len(raw_w)) + 1)[:n].astype(np.float32)
        sources["iş yükü"] = f"{wlf.name} ({len(raw_w)} satır → {n} saate tile'dı)"
    else:
        workload = np.random.uniform(0.2, 0.9, n).astype(np.float32)
        sources["iş yükü"] = "Sentetik (rassal üniform [0.2, 0.9])"

    return price[:n], temp[:n], workload[:n], sources


# ─────────────────────────────────────────────
# Menü aksiyonları
# ─────────────────────────────────────────────

def run_profiling(_sel=None):
    print("\n" + "📊 " * 23)
    print("Veri Profilleme (KVKK Uyumlu)")
    print("📊 " * 23 + "\n")
    try:
        from algoritma import DataProfiler
        sel = _sel if _sel is not None else select_data_sources()
        price, temp, workload, _ = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
        )
        profiler = DataProfiler()
        profiler.fit(price, temp, workload)
        profiler.save(str(PROFILE_PATH))
        print(f"\n✅ Profil kaydedildi → {PROFILE_PATH}")
        print("   (Ham veri saklanmadı — yalnızca istatistiksel özet)")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


def run_training(_sel=None):
    print("\n" + "🎓 " * 23)
    print("HAPPO Model Eğitimi")
    print("🎓 " * 23 + "\n")

    if not PROFILE_PATH.exists():
        print("⚠️  Profil bulunamadı. Önce profilleme yapılıyor...\n")
        run_profiling(_sel=_sel)

    try:
        sel = _sel if _sel is not None else select_data_sources()
        ep_str = input("Kaç episode eğitim? [varsayılan: 300]: ").strip()
        total_episodes = int(ep_str) if ep_str.isdigit() else 300

        # ── Adım sayısı seçimi ─────────────────────────────
        import pandas as _pd_step

        def _csv_len(path):
            try:
                return len(_pd_step.read_csv(path))
            except Exception:
                return None

        lengths = []
        for key in ("price", "workload", "weather"):
            if sel.get(key):
                l = _csv_len(sel[key])
                if l:
                    lengths.append(l)

        min_len = min(lengths) if lengths else 168
        max_len = max(lengths) if lengths else 168

        print("\n  ── Adım Sayısı (Episode Uzunluğu) ─────────────")
        print(f"    1. En kısa veri boyutu  →  {min_len} adım")
        print(f"    2. En uzun veri boyutu  →  {max_len} adım")
        print(f"    3. Kendim yazacağım")
        print(f"  Seçiminiz [Enter = 168]: ", end="", flush=True)
        step_choice = input().strip()

        if step_choice == "1":
            n_steps = min_len
        elif step_choice == "2":
            n_steps = max_len
        elif step_choice == "3":
            ns_str = input("  Adım sayısını girin: ").strip()
            n_steps = int(ns_str) if ns_str.isdigit() and int(ns_str) > 0 else 168
        else:
            n_steps = 168

        print(f"  → {n_steps} adım/episode seçildi")
        # ──────────────────────────────────────────────────

        # ── İş yükü profil seçimi ─────────────────────────
        from algoritma.workload_profiles import (
            select_profile_interactive, list_profiles,
            FixedProfile, TimeBasedProfile, LoadBasedProfile, HybridProfile,
        )

        print("\n  ── Eğitim Modu ───────────────────────────────────────")
        print("    1. Tek profil          — seçtiğin profilde eğit")
        print("    2. Karma eğitim (önerilen) — tüm 4 profilde dönüşümlü eğit")
        print("       Her episode başında profil rastgele seçilir (domain randomization).")
        print("       Model tüm profillerde iyi çalışan genel politika öğrenir.")
        print("  Seçiminiz [Enter = 2]: ", end="", flush=True)
        mode_choice = input().strip()

        if mode_choice == "1":
            profile = select_profile_interactive()
            profile_pool = None   # tek profil, sabit
        else:
            # Karma: 4 profil havuzu
            profile_pool = [FixedProfile(), TimeBasedProfile(), LoadBasedProfile(), HybridProfile()]
            profile = profile_pool[0]  # env başlangıç profili (trainer üzerine yazar)
            print("  → Karma eğitim: [sabit, saat_tabanli, yuk_tabanli, hibrit]")
        # ──────────────────────────────────────────────────

        # ── SLA Parametreleri ───────────────────────────
        last_sla = load_last_sla_config()
        print("\n  ── SLA Parametreleri ─────────────────")
        print(f"    (Eski: {last_sla['max_defer_hours']}h, ceza ×{last_sla['sla_penalty_coef']})")
        defer_str = input("    Max erteleme saati [1-24] [Enter = eski]: ").strip()
        max_defer_hours = int(defer_str) if defer_str.isdigit() else last_sla["max_defer_hours"]
        penalty_str = input("    SLA ceza katsayisi [1.0-10.0] [Enter = eski]: ").strip()
        try:
            sla_penalty_coef = float(penalty_str) if penalty_str else last_sla["sla_penalty_coef"]
        except ValueError:
            sla_penalty_coef = last_sla["sla_penalty_coef"]
        save_sla_config(max_defer_hours, sla_penalty_coef)
        print(f"  → Max {max_defer_hours}h, ceza ×{sla_penalty_coef}")

        from algoritma import DCOptimizer
        price, temp, workload, _ = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
            n=n_steps,
        )
        opt = DCOptimizer(price, temp, workload, workload_profile=profile,
                         max_defer_hours=max_defer_hours, sla_penalty_coef=sla_penalty_coef)
        print(f"\nEğitim başlıyor: {total_episodes} episode × {n_steps} adım\n")
        log = opt.train(total_episodes=total_episodes, n_steps=n_steps, profile_pool=profile_pool)
        print(f"\n✅ Eğitim tamamlandı! {len(log)} episode loglandı.")
        print(f"   Model → {MODEL_PATH}")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


def run_evaluation(_sel=None):
    print("\n" + "🔍 " * 23)
    print("Model Değerlendirme & Baseline Karşılaştırma")
    print("🔍 " * 23 + "\n")

    if not MODEL_PATH.exists():
        print("❌ Eğitilmiş model bulunamadı!")
        print("   Önce 'Model Eğitimi' (Menü 2) çalıştırılmalı.\n")
        input("Devam etmek için Enter'a basın...")
        return

    try:
        from algoritma import DCOptimizer
        sel = _sel if _sel is not None else select_data_sources()
        price, temp, workload, _ = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
        )
        
        # ── Model Seçimi ─────────────────────────────────
        print("  ── Model Seçimi ───────────────────────────")
        print("    1. Best (En iyi model)")
        print("    2. Final (Son eğitilen)")
        print("    3. Episode seç (ep50, ep100, ... ep9950)")
        model_choice = input("  Seçiminiz [Enter = 1]: ").strip()
        
        if model_choice == "3":
            print("    Available: ep50, ep100, ep150, ep200, ep250, ep300, ... ep9950")
            ep_input = input("    Episode (örn: 1000): ").strip()
            model_name = f"dc_agent_ep{ep_input}.pt" if ep_input.isdigit() else "dc_agent_best.pt"
        elif model_choice == "2":
            model_name = "dc_agent_final.pt"
        else:
            model_name = "dc_agent_best.pt"
        
        print(f"  → Model: {model_name}")
        
        # ── SLA Parametreleri ───────────────────────────
        last_sla = load_last_sla_config()
        print("\n  ── SLA Parametreleri ─────────────────")
        print(f"    (Eski: {last_sla['max_defer_hours']}h, ceza ×{last_sla['sla_penalty_coef']})")
        defer_str = input("    Max erteleme saati [1-24] [Enter = eski]: ").strip()
        max_defer_hours = int(defer_str) if defer_str.isdigit() else last_sla["max_defer_hours"]
        penalty_str = input("    SLA ceza katsayisi [1.0-10.0] [Enter = eski]: ").strip()
        try:
            sla_penalty_coef = float(penalty_str) if penalty_str else last_sla["sla_penalty_coef"]
        except ValueError:
            sla_penalty_coef = last_sla["sla_penalty_coef"]
        print(f"  → Max {max_defer_hours}h, ceza ×{sla_penalty_coef}")
        
        # ── Değerlendirme Modu ──────────────────────────
        print("\n  ── Değerlendirme Modu ──────────────────")
        print("    1. Tek Profil Değerlendir")
        print("    2. 4 Profil Karşılaştır (Önerilen)")
        mode_choice = input("  Seçiminiz [Enter = 2]: ").strip()
        
        eval_mode = 2 if mode_choice in ["2", ""] else 1
        
        if eval_mode == 1:
            # ─────── TEK PROFİL MOD ───────────
            from algoritma.workload_profiles import select_profile_interactive
            print("\n  ── İş Yükü Profili ─────────────────────")
            profile = select_profile_interactive()
            profile_type = getattr(profile, '__class__').__name__.replace('Profile', '').lower()
            if profile_type == 'fixed': profile_type = 'sabit'
            elif profile_type == 'timebased': profile_type = 'saat_tabanli'
            elif profile_type == 'loadbased': profile_type = 'yuk_tabanli'
            elif profile_type == 'hybrid': profile_type = 'hibrit'
            
            opt = DCOptimizer(price, temp, workload, 
                             max_defer_hours=max_defer_hours, 
                             sla_penalty_coef=sla_penalty_coef,
                             workload_profile=profile)
            
            df = opt.evaluate()
            result = opt.compare()
            
            print(f"\n{'Saat':>5}  {'Aksiyon':<14}  {'Maliyet($)':>12}")
            print("-" * 38)
            for _, row in df.head(24).iterrows():
                print(f"{int(row['hour']):>5}  {row['action_label']:<14}  {row['energy_cost']:>12.4f}")
            
            print("\n" + "=" * 38)
            print(f"  Model maliyeti  : ${result['model_cost']:.2f}")
            print(f"  Baseline maliyeti: ${result['baseline_cost']:.2f}")
            print(f"  Tasarruf         : %{result['savings_pct']:.1f}")
            print("=" * 38)
            
            # Raporu kaydet
            import datetime, pandas as pd
            ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            report_path = reports_subdir("degerlendirme") / f"{ts}_{profile_type}_sonuc.csv"
            df.to_csv(report_path, index=False)
            print(f"\n✅ Rapor kaydedildi → {report_path}")
            
            # Config'i kaydet
            save_sla_config(max_defer_hours, sla_penalty_coef, profile_type)
            
        else:
            # ─────── 4 PROFİL KARŞILAŞTIRMA MOD ───────────
            print("\n  🔄 4 Profil Değerlendiriliyor...")
            from algoritma.workload_profiles import FixedProfile, TimeBasedProfile, LoadBasedProfile, HybridProfile
            import datetime, pandas as pd
            
            profiles = [
                ("sabit", FixedProfile()),
                ("saat_tabanli", TimeBasedProfile()),
                ("yuk_tabanli", LoadBasedProfile()),
                ("hibrit", HybridProfile())
            ]
            
            results_list = []
            for prof_name, prof_obj in profiles:
                print(f"    → {prof_name.upper()}...", end=" ", flush=True)
                opt = DCOptimizer(price, temp, workload, 
                                 max_defer_hours=max_defer_hours, 
                                 sla_penalty_coef=sla_penalty_coef,
                                 workload_profile=prof_obj)
                result = opt.compare()
                
                # SLA ihlal sayısını al (evaluate'ten)
                df_eval = opt.evaluate()
                sla_violations = df_eval[df_eval['sla_breach_count'] > 0].shape[0]
                
                results_list.append({
                    'Profil': prof_name.replace('_', ' ').title(),
                    'Tasarruf (%)': result['savings_pct'],
                    'SLA İhlal': sla_violations,
                    'Model Maliyet ($)': result['model_cost'],
                    'Baseline Maliyet ($)': result['baseline_cost']
                })
                print("✓")
            
            # Karşılaştırma tablosu
            comp_df = pd.DataFrame(results_list)
            print("\n" + "╔" + "═" * 80 + "╗")
            print("║" + " " * 20 + "4 PROFİL DEĞERLENDİRME RAPORU" + " " * 31 + "║")
            print("║" + f" SLA: {max_defer_hours}h erteleme, {sla_penalty_coef}x ceza katsayısı" + " " * 42 + "║")
            print("╠" + "═" * 80 + "╣")
            print(comp_df.to_string(index=False))
            print("╚" + "═" * 80 + "╝")
            
            # En iyi profili öner
            best_idx = comp_df['Tasarruf (%)'].idxmax()
            best_profile = comp_df.iloc[best_idx]['Profil']
            print(f"\n💡 Önerilen: {best_profile} (Tasarruf: %{comp_df.iloc[best_idx]['Tasarruf (%)']:.1f})")
            
            # Raporları kaydet
            ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            
            # CSV raporu
            csv_path = reports_subdir("degerlendirme") / f"{ts}_profil_karsilastirma.csv"
            comp_df.to_csv(csv_path, index=False)
            print(f"\n✅ CSV raporu kaydedildi → {csv_path}")
            
            # Grafik oluştur
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                fig.suptitle(f'4 Profil Karşılaştırma - SLA: {max_defer_hours}h, {sla_penalty_coef}x ceza', 
                             fontsize=14, fontweight='bold')
                
                profiles_short = ['Sabit', 'Saat Tab.', 'Yük Tab.', 'Hibrit']
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
                
                # 1. Tasarruf %
                axes[0, 0].bar(profiles_short, comp_df['Tasarruf (%)'], color=colors, alpha=0.7, edgecolor='black')
                axes[0, 0].set_title('Tasarruf (%)', fontweight='bold')
                axes[0, 0].set_ylabel('Yüzde (%)')
                for i, v in enumerate(comp_df['Tasarruf (%)']):
                    axes[0, 0].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')
                
                # 2. SLA İhlal Sayısı
                axes[0, 1].bar(profiles_short, comp_df['SLA İhlal'], color=colors, alpha=0.7, edgecolor='black')
                axes[0, 1].set_title('SLA İhlal Sayısı', fontweight='bold')
                axes[0, 1].set_ylabel('Saat')
                for i, v in enumerate(comp_df['SLA İhlal']):
                    axes[0, 1].text(i, v + 0.2, f'{int(v)}', ha='center', fontweight='bold')
                
                # 3. Model Maliyet
                axes[1, 0].bar(profiles_short, comp_df['Model Maliyet ($)'], color=colors, alpha=0.7, edgecolor='black')
                axes[1, 0].set_title('Model Maliyet ($)', fontweight='bold')
                axes[1, 0].set_ylabel('Maliyet ($)')
                for i, v in enumerate(comp_df['Model Maliyet ($)']):
                    axes[1, 0].text(i, v + 0.5, f'${v:.2f}', ha='center', fontweight='bold', fontsize=9)
                
                # 4. Tasarruf Oranı (Model vs Baseline)
                x = range(len(profiles_short))
                width = 0.35
                axes[1, 1].bar([i - width/2 for i in x], comp_df['Model Maliyet ($)'], width, 
                              label='Model', color='#45B7D1', alpha=0.7, edgecolor='black')
                axes[1, 1].bar([i + width/2 for i in x], comp_df['Baseline Maliyet ($)'], width, 
                              label='Baseline', color='#FF6B6B', alpha=0.7, edgecolor='black')
                axes[1, 1].set_title('Maliyet Karşılaştırması', fontweight='bold')
                axes[1, 1].set_ylabel('Maliyet ($)')
                axes[1, 1].set_xticks(x)
                axes[1, 1].set_xticklabels(profiles_short)
                axes[1, 1].legend()
                
                plt.tight_layout()
                
                # PNG kaydedilir
                graph_path = reports_subdir("degerlendirme") / f"{ts}_profil_karsilastirma.png"
                plt.savefig(graph_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"✅ Grafik kaydedildi → {graph_path}")
            except Exception as e:
                print(f"⚠️  Grafik oluşturmada hata (devam ediliyor): {e}")
            
            
            # Son profil olarak "hibrit" config'e kaydet
            save_sla_config(max_defer_hours, sla_penalty_coef, "hibrit")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


def run_single_decision():
    print("\n" + "⚡ " * 23)
    print("Tekil Karar Üret")
    print("⚡ " * 23 + "\n")

    if not MODEL_PATH.exists():
        print("❌ Eğitilmiş model bulunamadı! Önce eğitim yapın.\n")
        input("Devam etmek için Enter'a basın...")
        return

    try:
        from algoritma import DCOptimizer
        price, temp, workload, _ = load_data()
        opt = DCOptimizer(price, temp, workload)

        print("Değerleri girin (Enter = varsayılan - örnek: SLA: 4h erteleme, 2.0x ceza):")
        price_now  = float(input("  Şu anki fiyat ($/kWh) [0.10-0.45] [0.25]: ").strip() or "0.25")
        price_next = float(input("  Sonraki saat fiyatı    [0.10-0.45] [0.30]: ").strip() or "0.30")
        temp_now   = float(input("  Dış sıcaklık (°C)     [10-35] [25.0]: ").strip() or "25.0")
        temp_next  = float(input("  Sonraki saat sıcaklık  [10-35] [26.0]: ").strip() or "26.0")
        wl_now     = float(input("  İş yükü (0-1)          [0.20-0.90] [0.60]: ").strip() or "0.60")
        wl_next    = float(input("  Sonraki iş yükü        [0.20-0.90] [0.65]: ").strip() or "0.65")
        soc        = float(input("  Batarya doluluk (0-1)  [0.10-0.90] [0.50]: ").strip() or "0.50")
        hour       = int(input(  "  Saat (0-23)            [12]: ").strip() or "12")

        result = opt.decide(price_now, price_next, temp_now, temp_next,
                            wl_now, wl_next, soc, hour)

        print(f"\n{'='*40}")
        print(f"  Karar     : {result['action_label']}")
        print(f"  Güven     : %{result['confidence']*100:.1f}")
        p = result['probs']
        print(f"  Olasılıklar: Şarj={p['charge']:.2f}  "
              f"Deşarj={p['discharge']:.2f}  "
              f"Normal={p['idle']:.2f}")
        if result.get("anomaly_warnings"):
            print(f"  ⚠️  Anomali: {', '.join(result['anomaly_warnings'])}")
        print("=" * 40)
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


def run_full_pipeline():
    print("\n" + "🚀 " * 23)
    print("Tam Pipeline: Profil → Eğitim → Değerlendirme")
    print("🚀 " * 23 + "\n")

    print("Tüm adımlar için veri kaynağı seçin (bir kez sorulur):")
    sel = select_data_sources()

    print("Adım 1/3: Veri Profilleme")
    run_profiling(_sel=sel)

    print("\n" + "=" * 70 + "\n")
    print("Adım 2/3: Model Eğitimi")
    run_training(_sel=sel)

    print("\n" + "=" * 70 + "\n")
    print("Adım 3/3: Değerlendirme")
    run_evaluation(_sel=sel)

    print("\n" + "🎉 " * 23)
    print("Tüm Adımlar Tamamlandı!")
    print("🎉 " * 23 + "\n")
    input("Ana menüye dönmek için Enter'a basın...")


def run_dashboard():
    print("\n" + "🌐 " * 23)
    print("Dashboard Başlatılıyor (port 8765)")
    print("🌐 " * 23 + "\n")
    print("Tarayıcında aç: http://localhost:8765")
    print("Durdurmak için Ctrl+C\n")
    try:
        dashboard_path = Path(__file__).parent / "dashboard" / "dashboard_server.py"
        os.system(f'/opt/anaconda3/envs/datacenter/bin/python "{dashboard_path}"')
    except KeyboardInterrupt:
        print("\n⏹  Dashboard durduruldu.")
    input("\nDevam etmek için Enter'a basın...")


def run_fine_tune():
    print("\n" + "=" * 60)
    print("  İnce Ayar (Fine-Tune) — Profile Özel Uzmanlaştırma")
    print("=" * 60 + "\n")
    print("  Karma eğitilmiş genel modeli seç, bir profile özel ince")
    print("  ayar yap. Sonuç: models/finetuned/ klasörüne kaydedilir.\n")

    # 1. Baz model seçimi
    model_dir = MODEL_PATH.parent
    finetuned_dir = model_dir / "finetuned"

    candidates = []
    for d in [model_dir, finetuned_dir]:
        if d.exists():
            candidates += sorted(d.glob("*.pt"))

    if not candidates:
        print("  ❌ Hiç kayıtlı model bulunamadı.")
        print("     Önce 'Model Eğitimi' (Menü 2) ile bir model eğitin.\n")
        input("Devam için Enter'a basın...")
        return

    print("  Baz Model Seçin:")
    for i, m in enumerate(candidates, 1):
        size_kb = m.stat().st_size // 1024
        rel = m.relative_to(model_dir) if model_dir in m.parents else m.name
        print(f"    {i}. {rel}  ({size_kb} KB)")
    print(f"  Seçiminiz [Enter = 1]: ", end="", flush=True)
    mc = input().strip()
    idx = (int(mc) - 1) if mc.isdigit() and 1 <= int(mc) <= len(candidates) else 0
    base_model = candidates[idx]
    print(f"  → Baz model: {base_model.name}")

    # 2. Profile seçimi (tek profil, karma değil)
    from algoritma.workload_profiles import select_profile_interactive
    print("\n  Hangi profile özel uzmanlaşsın?")
    profile = select_profile_interactive()

    # 3. Episode sayısı
    print("\n  ── Fine-Tune Episode Sayısı ──────────────────────────")
    print("    1.  50 episode  (hafif — overfit riski düşük, önerilen)")
    print("       Az sayıda episode: model çok değişmez, baz modelin genelliğini korur.")
    print("    2. 100 episode  (orta)")
    print("       Dengeli. Profil yeterince görülür ama overfit riski başlar.")
    print("    3. 200 episode  (kapsamlı)")
    print("       Uzun süre tek profil görür → o profile özel harika, diğerlerinde zayıf.")
    print("    4. Kendim yazacağım")
    print("  Seçiminiz [Enter = 1]: ", end="", flush=True)
    ec = input().strip()
    ft_episodes = {"1": 50, "2": 100, "3": 200}.get(ec, None)
    if ft_episodes is None:
        if ec == "4":
            ev = input("  Episode sayısını girin: ").strip()
            ft_episodes = int(ev) if ev.isdigit() and int(ev) > 0 else 50
        else:
            ft_episodes = 50
    print(f"  → {ft_episodes} episode fine-tune yapılacak")

    # 4. Öğrenme oranı çarpanı (lr_factor)
    print("\n  ── Öğrenme Oranı Çarpanı (lr_factor) ────────────────")
    print("    Baz modelin öğrenme hızını bu çarpanla küçültürüz.")
    print("    Küçük → daha temkinli güncelleme, eski bilgi korunur, overfit azalır.")
    print("    Büyük → daha hızlı adaptasyon ama genel model bozulabilir.")
    print("    1. 0.05  — çok temkinli (önerilen, overfit sorunu yaşıyorsan)")
    print("       LR = orijinalin %5'i. Model neredeyse değişmez, hafif ayar.")
    print("    2. 0.10  — dengeli (varsayılan)")
    print("       LR = orijinalin %10'u. İyi bir başlangıç noktası.")
    print("    3. 0.20  — daha hızlı adaptasyon")
    print("       LR = orijinalin %20'si. Profile hızlı alışır, risk yüksek.")
    print("    4. Kendim yazacağım")
    print("  Seçiminiz [Enter = 1]: ", end="", flush=True)
    lc = input().strip()
    lr_map = {"1": 0.05, "2": 0.10, "3": 0.20}
    lr_factor = lr_map.get(lc, None)
    if lr_factor is None:
        if lc == "4":
            lv = input("  lr_factor girin (örn: 0.03): ").strip()
            try:
                lr_factor = float(lv)
                if not (0 < lr_factor <= 1):
                    lr_factor = 0.05
            except ValueError:
                lr_factor = 0.05
        else:
            lr_factor = 0.05
    print(f"  → lr_factor = {lr_factor}  (orijinal LR × {lr_factor})")

    # 5. Veri seçimi
    sel = select_data_sources()
    price, temp, workload, _ = load_data(
        price_file=sel["price"],
        workload_file=sel["workload"],
        weather_file=sel["weather"],
        n=168,
    )

    try:
        from algoritma import DCOptimizer
        opt = DCOptimizer(price, temp, workload, workload_profile=profile)

        print(f"\n  Fine-Tune başlıyor: {ft_episodes} ep × lr×{lr_factor} × profil={profile.name}\n")
        ft_log = opt.fine_tune(
            base_model_path=str(base_model),
            profile=profile,
            total_episodes=ft_episodes,
            lr_factor=lr_factor,
        )
        print(f"\n  ✅ Fine-Tune tamamlandı! ({len(ft_log)} episode)")
        print(f"  Model → models/finetuned/dc_agent_{profile.name}_finetuned.pt")
    except Exception as e:
        print(f"\n  ❌ Hata: {e}")
        import traceback; traceback.print_exc()

    input("\nDevam etmek için Enter'a basın...")


def run_model_test():
    print("\n" + "🧪 " * 23)
    print("Model Test Et — Kayıtlı Modeli Seç & Değerlendir")
    print("🧪 " * 23 + "\n")

    model_dir = MODEL_PATH.parent
    finetuned_dir = model_dir / "finetuned"

    # Ana models/ + models/finetuned/ altındaki tüm .pt dosyaları
    all_models = sorted(model_dir.glob("*.pt"))
    ft_models  = sorted(finetuned_dir.glob("*.pt")) if finetuned_dir.exists() else []

    models = all_models + ft_models

    if not models:
        print("❌ Eğitilmiş model bulunamadı!")
        print("   Önce 'Model Eğitimi' (Menü 2) çalıştırılmalı.\n")
        input("Devam etmek için Enter'a basın...")
        return

    print("Mevcut modeller:")
    for i, m in enumerate(models, 1):
        size_kb = m.stat().st_size // 1024
        tag = "  [fine-tuned]" if m.parent.name == "finetuned" else ""
        print(f"  {i}. {m.name:<45} [{size_kb} KB]{tag}")

    print()
    sec = input(f"Hangi modeli test etmek istiyorsunuz? (1-{len(models)}): ").strip()
    if not sec.isdigit() or not (1 <= int(sec) <= len(models)):
        print("\n❌ Geçersiz seçim.")
        input("\nDevam etmek için Enter'a basın...")
        return

    selected_model = models[int(sec) - 1]
    print(f"\n→ Seçilen model: {selected_model.name}")

    try:
        import datetime
        from algoritma import DCOptimizer

        sel = select_data_sources()

        # ── Adım sayısı seçimi ─────────────────────────────
        import pandas as _pd_step2

        def _csv_len2(path):
            try:
                return len(_pd_step2.read_csv(path))
            except Exception:
                return None

        lengths = []
        for key in ("price", "workload", "weather"):
            if sel.get(key):
                l = _csv_len2(sel[key])
                if l:
                    lengths.append(l)

        min_len = min(lengths) if lengths else 168
        max_len = max(lengths) if lengths else 168

        print("\n  ── Adım Sayısı (Test Penceresi) ─────────────────")
        print(f"    1. En kısa veri boyutu  →  {min_len} adım")
        print(f"    2. En uzun veri boyutu  →  {max_len} adım")
        print(f"    3. Kendim yazacağım")
        print(f"  Seçiminiz [Enter = 168]: ", end="", flush=True)
        step_choice = input().strip()

        if step_choice == "1":
            n_steps = min_len
        elif step_choice == "2":
            n_steps = max_len
        elif step_choice == "3":
            ns_str = input("  Adım sayısını girin: ").strip()
            n_steps = int(ns_str) if ns_str.isdigit() and int(ns_str) > 0 else 168
        else:
            n_steps = 168

        print(f"  → {n_steps} adım seçildi")
        # ──────────────────────────────────────────────────

        # ── İş yükü profil seçimi ─────────────────────────
        from algoritma.workload_profiles import select_profile_interactive
        profile = select_profile_interactive()
        # ──────────────────────────────────────────────────

        price, temp, workload, sources = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
            n=n_steps,
        )
        opt = DCOptimizer(price, temp, workload, model_path=str(selected_model), workload_profile=profile)

        print("\nDeğerlendirme çalışıyor...\n")
        df   = opt.evaluate()
        result = opt.compare()

        # Aksiyon dağılımı
        counts = result["action_counts"]
        total  = sum(counts.values())

        print("─" * 50)
        print(f"  Model            : {selected_model.name}")
        print(f"  Test verisi      : {len(df)} saat")
        print(f"  Fiyat verisi     : {sources['fiyat']}")
        print(f"  Sıcaklık verisi  : {sources['sıcaklık']}")
        print(f"  İş yükü verisi   : {sources['iş yükü']}")
        print("─" * 50)
        print(f"  Model maliyeti   : ${result['model_cost']:>10.2f}")
        print(f"  Baseline maliyeti: ${result['baseline_cost']:>10.2f}")
        print(f"  Tasarruf         : ${result['savings']:>10.2f}  (%{result['savings_pct']:.1f})")
        print("─" * 50)
        print("  Aksiyon Dağılımı:")
        for label, cnt in counts.items():
            bar = "█" * int(cnt / total * 30)
            print(f"    {label:<12}: {bar:<30} {cnt:>4} saat (%{cnt/total*100:.0f})")
        print("─" * 50)

        # İlk 24 saatin kararları
        print("\n  İlk 24 Saat Kararları:")
        print(f"  {'Saat':>4}  {'Aksiyon':<14}  {'Fiyat':>7}  {'SoC':>5}  {'Maliyet':>10}")
        print("  " + "-" * 50)
        for _, row in df.head(24).iterrows():
            print(f"  {int(row['hour']):>4}  {row['action_label']:<14}  "
                  f"{row['price']:>7.4f}  {row['soc']:>5.2f}  {row['energy_cost']:>10.4f}")

        # Raporu kaydet
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = reports_subdir("model-test") / f"{ts}_{selected_model.stem}_test.csv"
        df.to_csv(report_path, index=False)
        print(f"\n✅ Rapor kaydedildi → {report_path}")

    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


# ─────────────────────────────────────────────
# SLA Raporu
# ─────────────────────────────────────────────

def run_sla_report():
    print("\n" + "🛡️  " * 20)
    print("SLA İhlal Raporu")
    print("🛡️  " * 20 + "\n")

    if not MODEL_PATH.exists():
        print("❌ Eğitilmiş model bulunamadı! Önce eğitim yapın.\n")
        input("Devam etmek için Enter'a basın...")
        return

    try:
        from algoritma import DCOptimizer
        sel = select_data_sources()
        price, temp, workload, _ = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
        )
        opt = DCOptimizer(price, temp, workload)
        result = opt.generate_sla_report(output_dir=str(REPORTS_DIR))
        print(f"✅ Detaylı CSV → {result['detail_csv']}")
        print(f"✅ Özet TXT   → {result['summary_txt']}")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


# ─────────────────────────────────────────────
# Grafik: AI Tahmini vs Gerçek Veri
# ─────────────────────────────────────────────

def run_chart():
    print("\n" + "📊 " * 23)
    print("Grafik — Yapay Zeka Tahmini vs Gerçek Veri")
    print("📊 " * 23 + "\n")

    if not MODEL_PATH.exists():
        print("❌ Eğitilmiş model bulunamadı! Önce eğitim yapın.\n")
        input("Devam etmek için Enter'a basın...")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")  # sunucu ortamı için headless
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import datetime
        from algoritma import DCOptimizer

        # ── Grafik zaman penceresi seçimi ───────────────────
        print("  ── Grafik Zaman Penceresi ───────────────────────────")
        print("    1.  24 saat  (1 günlük — temiz ve okunaklı)")
        print("    2. 168 saat  (7 günlük — haftalık trend)")
        print("    3. Kendim yazacağım")
        print("  Seçiminiz [Enter = 1]: ", end="", flush=True)
        n_choice = input().strip()
        if n_choice == "2":
            n_hours = 168
        elif n_choice == "3":
            nv = input("  Saat sayısını girin (örn: 48): ").strip()
            n_hours = int(nv) if nv.isdigit() and int(nv) > 0 else 24
        else:
            n_hours = 24
        print(f"  → {n_hours} saatlik grafik oluşturulacak\n")
        # ─────────────────────────────────────────────────────

        sel = select_data_sources()
        price, temp, workload, _ = load_data(
            price_file=sel["price"],
            workload_file=sel["workload"],
            weather_file=sel["weather"],
            n=n_hours,
        )

        print("\nModel çalıştırılıyor...")
        opt = DCOptimizer(price, temp, workload)
        df = opt.evaluate()
        result = opt.compare()

        # x ekseni: her zaman 0,1,2,...,N şeklinde sıralı saat indeksi
        n_pts  = len(df)
        hours  = list(range(n_pts))

        # ── Renk paletleri ───────────────────────────
        COLOR_REAL     = "#2196F3"   # mavi — gerçek veri
        COLOR_MODEL    = "#4CAF50"   # yeşil — model (AI)
        COLOR_BASELINE = "#F44336"   # kırmızı — baseline
        COLOR_SLA      = "#FF9800"   # turuncu — SLA cezası
        COLOR_SOC      = "#9C27B0"   # mor — batarya

        # ── Veri sayısına göre dinamik parametreler ─────────────
        lw_main   = max(0.5, 1.5 - (n_pts - 24) / 200)      # çizgi kalınlığı
        lw_sub    = max(0.4, 1.4 - (n_pts - 24) / 200)
        bar_w     = max(0.12, 0.75 / max(n_pts / 24, 1))     # bar genişliği
        bar_off   = bar_w / 2                                  # bar offset
        fig_w     = min(36, 16 + n_pts // 24)                 # fig genişliği
        # ────────────────────────────────────────────

        fig = plt.figure(figsize=(fig_w, 18), facecolor="#1a1a2e")
        fig.suptitle(
            "Eneratics — Yapay Zeka Tahmini vs Gerçek Veri",
            fontsize=15, color="white", fontweight="bold", y=0.98
        )

        gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.45, wspace=0.35)

        def styled_ax(ax, title):
            ax.set_facecolor("#16213e")
            ax.set_title(title, color="#e0e0e0", fontsize=10, pad=8)
            ax.tick_params(colors="#aaa", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")
            ax.grid(True, color="#2d2d4e", linewidth=0.5, alpha=0.7)
            return ax

        # ── 1. Enerji Maliyeti: Model vs Baseline ───
        ax1 = styled_ax(fig.add_subplot(gs[0, :]), "Enerji Gücu (kW)  |  Model (AI) vs Baseline")
        ax1.plot(hours, df["baseline_kw"], color=COLOR_BASELINE, linewidth=lw_main,
                 label="Baseline (optimizasyon yok)", alpha=0.8)
        ax1.plot(hours, df["net_power_kw"], color=COLOR_MODEL, linewidth=lw_main,
                 label="Model (AI kararları)", alpha=0.9)
        ax1.fill_between(hours, df["baseline_kw"], df["net_power_kw"],
                         where=[b > m for b, m in zip(df["baseline_kw"], df["net_power_kw"])],
                         alpha=0.15, color=COLOR_MODEL, label=f"Tasarruf alanı (%{result['savings_pct']:.1f})")
        ax1.set_ylabel("Güç (kW)", color="#aaa", fontsize=9)
        ax1.legend(loc="upper right", fontsize=8, framealpha=0.3,
                   labelcolor="white", facecolor="#1a1a2e")

        # ── 2. Saatlik Maliyet: Model vs Baseline (tam genişlik) ─────
        baseline_cost_hourly = [
            row["baseline_kw"] * row["price"]
            for _, row in df.iterrows()
        ]
        ax2 = styled_ax(fig.add_subplot(gs[1, :]), "Saatlik Maliyet ($/saat)  |  AI Kararı vs Baseline")
        ax2.plot(hours, baseline_cost_hourly, color=COLOR_BASELINE, linewidth=lw_main,
                 label="Baseline (optimizasyon yok)", alpha=0.8)
        ax2.plot(hours, df["energy_cost"], color=COLOR_MODEL, linewidth=lw_main,
                 label="Model (AI kararları)", alpha=0.9)
        ax2.fill_between(hours, baseline_cost_hourly, df["energy_cost"],
                         where=[b > m for b, m in zip(baseline_cost_hourly, df["energy_cost"])],
                         alpha=0.2, color=COLOR_MODEL, label="Tasarruf alanı")
        ax2.fill_between(hours, baseline_cost_hourly, df["energy_cost"],
                         where=[b < m for b, m in zip(baseline_cost_hourly, df["energy_cost"])],
                         alpha=0.15, color=COLOR_BASELINE, label="Ek maliyet (şarj saatleri)")
        ax2.set_ylabel("Maliyet ($/saat)", color="#aaa", fontsize=9)
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.3,
                   labelcolor="white", facecolor="#1a1a2e")

        # ── 3. Gerçek Fiyat Verisi ───────────────────
        ax2_price = styled_ax(fig.add_subplot(gs[2, 0]), "Gerçek Fiyat Verisi ($/kWh)")
        ax2_price.plot(hours, df["price"], color=COLOR_REAL, linewidth=lw_sub, label="Fiyat (gerçek)")
        ax2_price.fill_between(hours, df["price"], alpha=0.15, color=COLOR_REAL)
        ax2_price.set_ylabel("$/kWh", color="#aaa", fontsize=9)

        # ── 4. Gerçek CPU İş Yükü ───────────────────
        ax3 = styled_ax(fig.add_subplot(gs[2, 1]), "CPU İş Yükü (Gerçek Veri)")
        ax3.plot(hours, df["workload"], color="#FFC107", linewidth=lw_sub, label="CPU yükü (gerçek)")
        ax3.fill_between(hours, df["workload"], alpha=0.15, color="#FFC107")
        ax3.set_ylabel("Yük [0-1]", color="#aaa", fontsize=9)
        ax3.set_ylim(0, 1.1)

        # ── 5. Batarya SoC ──────────────────────────
        ax4 = styled_ax(fig.add_subplot(gs[3, 0]), "Batarya Doluluk Oranı (SoC)")
        ax4.plot(hours, df["soc"], color=COLOR_SOC, linewidth=lw_sub)
        ax4.fill_between(hours, df["soc"], alpha=0.2, color=COLOR_SOC)
        ax4.axhline(y=0.2, color="#F44336", linestyle="--", linewidth=0.8, alpha=0.6, label="Min SoC (%20)")
        ax4.axhline(y=0.9, color="#4CAF50", linestyle="--", linewidth=0.8, alpha=0.6, label="Max SoC (%90)")
        ax4.set_ylabel("SoC [0-1]", color="#aaa", fontsize=9)
        ax4.set_ylim(0, 1.1)
        ax4.legend(loc="lower right", fontsize=7, framealpha=0.3,
                   labelcolor="white", facecolor="#1a1a2e")

        # ── 6. Ertelenen İş (kWh) + SLA Ceza ───────
        ax5 = styled_ax(fig.add_subplot(gs[3, 1]), "Ertelenen İş (kWh) & SLA Cezası")
        ax5_twin = ax5.twinx()
        ax5.bar(hours, df["deferred_kwh"], color="#FF9800", alpha=0.6, label="Ertelenen (kWh)", width=bar_w)
        ax5_twin.plot(hours, df["sla_penalty"], color="#F44336", linewidth=1.2,
                      linestyle="--", label="SLA cezası")
        ax5.set_ylabel("Ertelenen (kWh)", color="#aaa", fontsize=9)
        ax5_twin.set_ylabel("SLA Ceza", color="#F44336", fontsize=9)
        ax5_twin.tick_params(colors="#F44336", labelsize=8)
        ax5.legend(loc="upper left", fontsize=7, framealpha=0.3,
                   labelcolor="white", facecolor="#1a1a2e")

        # ── 7. Aksiyon Dağılımı (pasta) ─────────────
        ax6 = fig.add_subplot(gs[4, 0])
        ax6.set_facecolor("#16213e")
        ax6.set_title("AI Aksiyon Dağılımı", color="#e0e0e0", fontsize=10, pad=8)
        action_counts = df["action_label"].value_counts()
        pie_colors = ["#4CAF50", "#F44336", "#2196F3", "#FF9800"]
        wedges, texts, autotexts = ax6.pie(
            action_counts.values,
            labels=action_counts.index,
            autopct="%1.1f%%",
            colors=pie_colors[:len(action_counts)],
            startangle=90,
            textprops={"color": "white", "fontsize": 8}
        )
        for at in autotexts:
            at.set_color("white")
            at.set_fontsize(8)

        # ── 8. Saat Bazında Maliyet Bar Karşılaştırma ──
        ax7 = styled_ax(fig.add_subplot(gs[4, 1]), "Saatlik Maliyet ($): Model vs Baseline")
        ax7.bar([h - bar_off for h in hours], df["energy_cost"], width=bar_w,
                color=COLOR_MODEL, alpha=0.7, label="Model")
        ax7.bar([h + bar_off for h in hours], baseline_cost_hourly, width=bar_w,
                color=COLOR_BASELINE, alpha=0.7, label="Baseline")
        ax7.set_ylabel("Maliyet ($)", color="#aaa", fontsize=9)
        ax7.legend(loc="upper right", fontsize=7, framealpha=0.3,
                   labelcolor="white", facecolor="#1a1a2e")

        # ── Özet kutusu ──────────────────────────────
        summary = (
            f"Model Maliyet: ${result['model_cost']:.2f}  |  "
            f"Baseline: ${result['baseline_cost']:.2f}  |  "
            f"Tasarruf: %{result['savings_pct']:.1f}  |  "
            f"SLA İhlal: {df['num_violations'].iloc[-1] if 'num_violations' in df.columns else 0}"
        )
        fig.text(0.5, 0.005, summary, ha="center", fontsize=9,
                 color="#e0e0e0", style="italic",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#16213e", edgecolor="#444"))

        # ── Kaydet ──────────────────────────────────
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        chart_dir = reports_subdir("grafik")
        chart_path = chart_dir / f"{ts}_ai_vs_gercek.png"
        plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()

        print(f"\n✅ Grafik kaydedildi → {chart_path}")
        print(f"   Model Maliyet  : ${result['model_cost']:.2f}")
        print(f"   Baseline       : ${result['baseline_cost']:.2f}")
        print(f"   Tasarruf       : %{result['savings_pct']:.1f}")

        # macOS'ta otomatik aç
        import subprocess, platform
        if platform.system() == "Darwin":
            subprocess.Popen(["open", str(chart_path)])
            print("   → Grafik otomatik açıldı.")

    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback; traceback.print_exc()
    input("\nDevam etmek için Enter'a basın...")


# ─────────────────────────────────────────────
# Ana menü
# ─────────────────────────────────────────────

def main_menu():
    while True:
        print("\n" + "=" * 70)
        print("Ana Menü")
        print("=" * 70)
        print("1. Veri Profilleme      (KVKK uyumlu istatistiksel özet oluştur)")
        print("2. Model Eğitimi        (HAPPO ile batarya ajanını eğit)")
        print("3. Değerlendirme        (Son model vs baseline)")
        print("4. Model Test Et        (Kayıtlı modeli seç & karşılaştır)")
        print("5. Tekil Karar          (Anlık değerlerle karar üret)")
        print("6. Tam Pipeline         (1 → 2 → 3 sırasıyla çalıştır)")
        print("7. Dashboard            (Web arayüzünü başlat)")
        print("8. İnce Ayar (Fine-Tune)(Genel modeli bir profile özel uzmanlaştır)")
        print("9. SLA Raporu           (İhlal sayısı, ceza ve erteleme detayları)")
        print("10. Grafik              (Yapay Zeka tahmini vs gerçek veri karşılaştır)")
        print("11. Çıkış")
        print("=" * 70)

        choice = input("\nSeçiminiz (1-11): ").strip()

        if   choice == "1": run_profiling()
        elif choice == "2": run_training()
        elif choice == "3": run_evaluation()
        elif choice == "4": run_model_test()
        elif choice == "5": run_single_decision()
        elif choice == "6": run_full_pipeline()
        elif choice == "7": run_dashboard()
        elif choice == "8": run_fine_tune()
        elif choice == "9": run_sla_report()
        elif choice == "10": run_chart()
        elif choice == "11":
            print("\n👋 Görüşmek üzere!\n")
            sys.exit(0)
        else:
            print("\n❌ Geçersiz seçim! Lütfen 1-11 arası bir sayı girin.")


def main():
    print_banner()
    check_directories()
    check_data()
    main_menu()


if __name__ == "__main__":
    main()
