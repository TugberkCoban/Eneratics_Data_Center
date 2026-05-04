"""
Eneratics Dashboard Sunucusu
==============================
Basit HTTP sunucusu: dashboard HTML'ini ve rapor API'sini sunar.

Kullanım:
    python dashboard_server.py
    → http://localhost:8765 adresini tarayıcıda aç
"""

import csv as csv_mod
import http.server
import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Optional

PORT = 8765
BASE_DIR   = Path(__file__).parent          # Data-Demo/dashboard/
REPORTS_DIR = BASE_DIR.parent / "reports"   # Data-Demo/reports/
CHARTS_DIR = REPORTS_DIR / "charts"
DATA_DIR = BASE_DIR.parent / "data"
PRICES_DIR = DATA_DIR / "prices"
WORKLOAD_DIR = DATA_DIR / "workload"
WEATHER_DIR = DATA_DIR / "weather"

# Proje kökünü import path'e ekle
sys.path.insert(0, str(BASE_DIR.parent))


class DashboardHandler(http.server.SimpleHTTPRequestHandler):

    def do_OPTIONS(self):
        """CORS preflight isteklerini karşıla."""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/chart/generate":
            self._generate_chart_from_request()
        elif path == "/api/report/generate":
            self._generate_report_from_request()
        else:
            self.send_response(404)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path   = parsed.path

        # ── API: rapor listesi ──────────────────────────────
        if path == "/api/reports":
            self._json(self._list_reports())

        # ── API: tek rapor içeriği ──────────────────────────
        elif path.startswith("/api/report/"):
            filename = urllib.parse.unquote(path[len("/api/report/"):])
            self._serve_report(filename)

        # ── API: son RL sonucu (JSON) ────────────────────────
        elif path == "/api/rl/latest":
            self._json(self._rl_latest())

        # ── API: veri seçenekleri (fiyat / workload / weather) ─────
        elif path == "/api/data/options":
            self._json(self._data_options())

        # ── API: üretilmiş grafik resmi ──────────────────────
        elif path.startswith("/api/chart/image/"):
            filename = urllib.parse.unquote(path[len("/api/chart/image/"):])
            self._serve_chart_image(filename)

        # ── Statik dosyalar ─────────────────────────────────
        else:
            # Kök isteği → index.html'e yönlendir
            if path == "/":
                self.path = "/index.html"
            super().do_GET()

    # ── Yardımcılar ─────────────────────────────────────────

    def _data_options(self):
        return {
            "prices": self._csv_names(PRICES_DIR),
            "workloads": self._csv_names(WORKLOAD_DIR),
            "weathers": self._csv_names(WEATHER_DIR),
        }

    @staticmethod
    def _csv_names(folder: Path):
        if not folder.exists():
            return []
        return sorted([p.name for p in folder.glob("*.csv")])

    def _resolve_data_file(self, folder: Path, filename: Optional[str]):
        if not filename:
            return None
        safe = Path(filename).name
        candidate = folder / safe
        return candidate if candidate.exists() else None

    def _list_reports(self):
        """reports/ altındaki TXT/CSV raporları ve grafik PNG çıktıları recursive listeler."""
        if not REPORTS_DIR.exists():
            return []

        import datetime

        txt_files = sorted(
            REPORTS_DIR.rglob("*.txt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        result = []
        for txt in txt_files:
            rel_txt = txt.relative_to(REPORTS_DIR).as_posix()
            slug = txt.stem.replace("_rapor", "")
            csv_name = slug + "_detay.csv"
            csv_path = txt.parent / csv_name
            dt = datetime.datetime.fromtimestamp(txt.stat().st_mtime)

            result.append({
                "slug": slug,
                "kind": "sla",
                "txt": rel_txt,
                "csv": csv_path.relative_to(REPORTS_DIR).as_posix() if csv_path.exists() else None,
                "size_kb":  round(txt.stat().st_size / 1024, 1),
                "date": dt.strftime("%Y-%m-%d"),
                "time": dt.strftime("%H:%M:%S"),
            })

        # Main menü 10 (run_chart) ve dashboard grafik çıktıları
        chart_files = sorted(
            list(REPORTS_DIR.rglob("*_ai_vs_gercek.png"))
            + list(REPORTS_DIR.rglob("*_dashboard_ai_vs_real.png")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for png in chart_files:
            rel_png = png.relative_to(REPORTS_DIR).as_posix()
            dt = datetime.datetime.fromtimestamp(png.stat().st_mtime)
            result.append({
                "slug": png.stem,
                "kind": "chart",
                "png": rel_png,
                "txt": None,
                "csv": None,
                "size_kb": round(png.stat().st_size / 1024, 1),
                "date": dt.strftime("%Y-%m-%d"),
                "time": dt.strftime("%H:%M:%S"),
            })

        result.sort(key=lambda r: f"{r['date']} {r['time']}", reverse=True)
        return result

    def _rl_latest(self) -> dict:
        """Son RL CSV raporunu okur ve JSON özeti döndürür."""
        if not REPORTS_DIR.exists():
            return {"error": "Rapor klasörü bulunamadı"}

        # Yeni format öncelikli, sonra eski format
        candidates = (
            list(REPORTS_DIR.rglob("*_test.csv"))
            + list(REPORTS_DIR.rglob("*_sonuc.csv"))
            + list(REPORTS_DIR.rglob("*_detay.csv"))
        )
        if not candidates:
            return {"error": "Henüz rapor yok. Önce Model Testi veya Değerlendirme çalıştırın."}

        latest = max(candidates, key=lambda p: p.stat().st_mtime)

        rows = []
        with open(latest, encoding="utf-8", newline="") as f:
            reader = csv_mod.DictReader(f)
            for row in reader:
                rows.append(row)

        if not rows:
            return {"error": "Rapor dosyası boş"}

        headers = list(rows[0].keys())
        is_new = "action_label" in headers  # yeni format?

        if is_new:
            model_cost    = sum(float(r.get("energy_cost", 0))  for r in rows)
            baseline_cost = sum(
                float(r.get("baseline_kw", 0)) * float(r.get("price", 0))
                for r in rows
            )
            savings     = baseline_cost - model_cost
            savings_pct = round(savings / baseline_cost * 100, 2) if baseline_cost > 0 else 0.0

            action_counts: dict = {}
            for r in rows:
                lbl = r.get("action_label", "?")
                action_counts[lbl] = action_counts.get(lbl, 0) + 1

            deferred_total = sum(float(r.get("deferred_kwh", 0)) for r in rows)
            sla_total      = sum(float(r.get("sla_penalty",  0)) for r in rows)

            summary = {
                "model_cost":         round(model_cost, 2),
                "baseline_cost":      round(baseline_cost, 2),
                "savings":            round(savings, 2),
                "savings_pct":        savings_pct,
                "deferred_total_kwh": round(deferred_total, 2),
                "sla_penalty_total":  round(sla_total, 4),
                "action_counts":      action_counts,
                "hours":              len(rows),
            }
        else:
            # Eski format: baseline_cost / smart_cost sütunları
            baseline_cost = sum(float(r.get("baseline_cost", 0)) for r in rows)
            model_cost    = sum(float(r.get("smart_cost", 0))    for r in rows)
            savings       = baseline_cost - model_cost
            savings_pct   = round(savings / baseline_cost * 100, 2) if baseline_cost > 0 else 0.0

            summary = {
                "model_cost":         round(model_cost, 2),
                "baseline_cost":      round(baseline_cost, 2),
                "savings":            round(savings, 2),
                "savings_pct":        savings_pct,
                "deferred_total_kwh": 0.0,
                "sla_penalty_total":  0.0,
                "action_counts":      {},
                "hours":              len(rows),
            }

        return {
            "filename": latest.relative_to(REPORTS_DIR).as_posix(),
            "format":   "new" if is_new else "old",
            "summary":  summary,
            "hourly":   rows,
        }

    def _safe_report_path(self, filename: str) -> Optional[Path]:
        """reports/ altında güvenli göreli path çözer."""
        rel = Path(filename)
        if rel.is_absolute():
            return None
        try:
            resolved = (REPORTS_DIR / rel).resolve()
        except Exception:
            return None

        root = REPORTS_DIR.resolve()
        if root == resolved or root in resolved.parents:
            return resolved
        return None

    def _serve_report(self, filename):
        """Belirtilen rapor dosyasının içeriğini döndürür."""
        fpath = self._safe_report_path(filename)

        if not fpath or not fpath.exists():
            self.send_response(404)
            self.end_headers()
            return

        content = fpath.read_bytes()
        if fpath.name.endswith(".csv"):
            ctype = "text/csv; charset=utf-8"
        elif fpath.name.endswith(".png"):
            ctype = "image/png"
        else:
            ctype = "text/plain; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(content)

    def _generate_report_from_request(self):
        """Dashboard formundan SLA raporu üretir ve çıktıları döndürür."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            n_hours = int(payload.get("hours", 168))
            n_hours = max(1, min(n_hours, 720))

            price_file = self._resolve_data_file(PRICES_DIR, payload.get("price_file"))
            workload_file = self._resolve_data_file(WORKLOAD_DIR, payload.get("workload_file"))
            weather_file = self._resolve_data_file(WEATHER_DIR, payload.get("weather_file"))

            from algoritma import DCOptimizer
            from main import load_data

            price, temp, workload, sources = load_data(
                price_file=price_file,
                workload_file=workload_file,
                weather_file=weather_file,
                n=n_hours,
            )

            opt = DCOptimizer(price, temp, workload)
            result = opt.generate_sla_report(output_dir=str(REPORTS_DIR))

            detail_csv = Path(result.get("detail_csv", ""))
            summary_txt = Path(result.get("summary_txt", ""))

            self._json(
                {
                    "ok": True,
                    "hours": n_hours,
                    "sources": sources,
                    "detail_csv": detail_csv.relative_to(REPORTS_DIR).as_posix() if detail_csv.exists() else None,
                    "summary_txt": summary_txt.relative_to(REPORTS_DIR).as_posix() if summary_txt.exists() else None,
                }
            )
        except Exception as e:
            self.send_response(500)
            body = json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

    def _serve_chart_image(self, filename):
        """Belirtilen grafik PNG dosyasını döndürür."""
        safe = Path(filename).name
        fpath = CHARTS_DIR / safe

        if not fpath.exists() or not safe.lower().endswith(".png"):
            self.send_response(404)
            self.end_headers()
            return

        content = fpath.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(content)

    def _generate_chart_from_request(self):
        """Dashboard'dan gelen parametrelerle grafiği üretir ve kaydeder."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            n_hours = int(payload.get("hours", 24))
            n_hours = max(1, min(n_hours, 720))

            price_file = self._resolve_data_file(PRICES_DIR, payload.get("price_file"))
            workload_file = self._resolve_data_file(WORKLOAD_DIR, payload.get("workload_file"))
            weather_file = self._resolve_data_file(WEATHER_DIR, payload.get("weather_file"))

            import datetime
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.gridspec as gridspec
            import matplotlib.pyplot as plt
            from algoritma import DCOptimizer
            from main import load_data

            price, temp, workload, sources = load_data(
                price_file=price_file,
                workload_file=workload_file,
                weather_file=weather_file,
                n=n_hours,
            )

            opt = DCOptimizer(price, temp, workload)
            df = opt.evaluate()
            result = opt.compare()

            n_pts = len(df)
            hours = list(range(n_pts))

            COLOR_REAL = "#2196F3"
            COLOR_MODEL = "#4CAF50"
            COLOR_BASELINE = "#F44336"
            COLOR_SOC = "#9C27B0"

            lw_main = max(0.5, 1.5 - (n_pts - 24) / 200)
            lw_sub = max(0.4, 1.4 - (n_pts - 24) / 200)
            bar_w = max(0.12, 0.75 / max(n_pts / 24, 1))
            bar_off = bar_w / 2
            fig_w = min(36, 16 + n_pts // 24)

            fig = plt.figure(figsize=(fig_w, 18), facecolor="#1a1a2e")
            fig.suptitle(
                "Eneratics — Yapay Zeka Karari vs Baseline",
                fontsize=15, color="white", fontweight="bold", y=0.98,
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

            ax1 = styled_ax(fig.add_subplot(gs[0, :]), "Enerji Gucu (kW) | AI Karari vs Baseline")
            ax1.plot(hours, df["baseline_kw"], color=COLOR_BASELINE, linewidth=lw_main, alpha=0.8, label="Baseline")
            ax1.plot(hours, df["net_power_kw"], color=COLOR_MODEL, linewidth=lw_main, alpha=0.9, label="AI")
            ax1.fill_between(
                hours,
                df["baseline_kw"],
                df["net_power_kw"],
                where=[b > m for b, m in zip(df["baseline_kw"], df["net_power_kw"])],
                alpha=0.15,
                color=COLOR_MODEL,
                label=f"Tasarruf (%{result['savings_pct']:.1f})",
            )
            ax1.set_ylabel("Guc (kW)", color="#aaa", fontsize=9)
            ax1.legend(loc="upper right", fontsize=8, framealpha=0.3, labelcolor="white", facecolor="#1a1a2e")

            baseline_cost_hourly = [row["baseline_kw"] * row["price"] for _, row in df.iterrows()]
            ax2 = styled_ax(fig.add_subplot(gs[1, :]), "Saatlik Maliyet ($/saat) | AI Karari vs Baseline")
            ax2.plot(hours, baseline_cost_hourly, color=COLOR_BASELINE, linewidth=lw_main, alpha=0.8, label="Baseline")
            ax2.plot(hours, df["energy_cost"], color=COLOR_MODEL, linewidth=lw_main, alpha=0.9, label="AI")
            ax2.fill_between(
                hours,
                baseline_cost_hourly,
                df["energy_cost"],
                where=[b > m for b, m in zip(baseline_cost_hourly, df["energy_cost"])],
                alpha=0.2,
                color=COLOR_MODEL,
                label="Tasarruf",
            )
            ax2.set_ylabel("Maliyet ($/saat)", color="#aaa", fontsize=9)
            ax2.legend(loc="upper right", fontsize=8, framealpha=0.3, labelcolor="white", facecolor="#1a1a2e")

            axp = styled_ax(fig.add_subplot(gs[2, 0]), "Gercek Fiyat Verisi ($/kWh)")
            axp.plot(hours, df["price"], color=COLOR_REAL, linewidth=lw_sub)
            axp.fill_between(hours, df["price"], alpha=0.15, color=COLOR_REAL)

            axw = styled_ax(fig.add_subplot(gs[2, 1]), "CPU Is Yuku (Gercek Veri)")
            axw.plot(hours, df["workload"], color="#FFC107", linewidth=lw_sub)
            axw.fill_between(hours, df["workload"], alpha=0.15, color="#FFC107")
            axw.set_ylim(0, 1.1)

            axs = styled_ax(fig.add_subplot(gs[3, 0]), "Batarya Doluluk Orani (SoC)")
            axs.plot(hours, df["soc"], color=COLOR_SOC, linewidth=lw_sub)
            axs.fill_between(hours, df["soc"], alpha=0.2, color=COLOR_SOC)
            axs.set_ylim(0, 1.1)

            axd = styled_ax(fig.add_subplot(gs[3, 1]), "Ertelenen Is (kWh) ve SLA Cezasi")
            axd_t = axd.twinx()
            axd.bar(hours, df["deferred_kwh"], color="#FF9800", alpha=0.6, width=bar_w, label="Ertelenen")
            axd_t.plot(hours, df["sla_penalty"], color="#F44336", linewidth=lw_sub, linestyle="--", label="SLA")
            axd_t.tick_params(colors="#F44336", labelsize=8)

            ax6 = fig.add_subplot(gs[4, 0])
            ax6.set_facecolor("#16213e")
            ax6.set_title("AI Aksiyon Dagilimi", color="#e0e0e0", fontsize=10, pad=8)
            action_counts = df["action_label"].value_counts()
            pie_colors = ["#4CAF50", "#F44336", "#2196F3", "#FF9800"]
            _, _, autotexts = ax6.pie(
                action_counts.values,
                labels=action_counts.index,
                autopct="%1.1f%%",
                colors=pie_colors[:len(action_counts)],
                startangle=90,
                textprops={"color": "white", "fontsize": 8},
            )
            for at in autotexts:
                at.set_color("white")
                at.set_fontsize(8)

            ax7 = styled_ax(fig.add_subplot(gs[4, 1]), "Saatlik Maliyet ($): AI vs Baseline")
            ax7.bar([h - bar_off for h in hours], df["energy_cost"], width=bar_w, color=COLOR_MODEL, alpha=0.7, label="AI")
            ax7.bar([h + bar_off for h in hours], baseline_cost_hourly, width=bar_w, color=COLOR_BASELINE, alpha=0.7, label="Baseline")
            ax7.legend(loc="upper right", fontsize=7, framealpha=0.3, labelcolor="white", facecolor="#1a1a2e")

            summary = (
                f"AI: ${result['model_cost']:.2f} | Baseline: ${result['baseline_cost']:.2f} "
                f"| Tasarruf: %{result['savings_pct']:.1f}"
            )
            fig.text(
                0.5,
                0.005,
                summary,
                ha="center",
                fontsize=9,
                color="#e0e0e0",
                style="italic",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#16213e", edgecolor="#444"),
            )

            CHARTS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            fname = f"{ts}_dashboard_ai_vs_real.png"
            out_path = CHARTS_DIR / fname

            plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)

            self._json(
                {
                    "ok": True,
                    "hours": n_pts,
                    "summary": {
                        "model_cost": round(float(result.get("model_cost", 0.0)), 2),
                        "baseline_cost": round(float(result.get("baseline_cost", 0.0)), 2),
                        "savings_pct": round(float(result.get("savings_pct", 0.0)), 2),
                    },
                    "sources": sources,
                    "image_file": fname,
                    "image_url": f"/api/chart/image/{urllib.parse.quote(fname)}",
                }
            )
        except Exception as e:
            self.send_response(500)
            body = json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

    def _json(self, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type",   "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # Yalnızca API çağrılarını logla
        if "/api/" in args[0] if args else False:
            super().log_message(fmt, *args)


if __name__ == "__main__":
    os.chdir(BASE_DIR)          # statik dosyalar için çalışma dizini
    with http.server.HTTPServer(("localhost", PORT), DashboardHandler) as srv:
        print(f"[✓] Eneratics Dashboard çalışıyor")
        print(f"    → http://localhost:{PORT}")
        print(f"    Durdurmak için Ctrl+C\n")
        srv.serve_forever()
