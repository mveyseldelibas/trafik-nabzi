"""İstanbul trafik olayları ve canlı indeks için görüntüleyici dosyaları.

Girdi 1: İBB Ulaşım Yönetim Merkezi Trafik Duyuruları Verisi (İBB Açık Veri Lisansı, atıf şart), 2013'ten bu yana kaza,
        arıza, yol çalışması ve kapama duyuruları, konumlu. D:/indir-ibb/uym/uym_duyurular_*.csv (en yenisi okunur).
Girdi 2: İBB Trafik İndeks Değeri web servisi, saatlik şehir geneli indeks (0-100), yaklaşık son 400 gün.
Çıktılar (../tr-3b-sehir-glb/gorunum/trafik/):
  34_Istanbul_olay.json    son 30 günün olayları (nokta) + 2024'ten bu yana kaza kara noktaları (geohash-7 ≈ 150 m)
  34_Istanbul_indeks.json  gün türü × saat tipik indeks (medyan); 'şimdi' kipinde canlı değer buna bölünür
  veri/ibb_trafik_indeks_saatlik.csv  indeks geçmişi (ham)
Kara nokta bir 'sayım'dır, risk oranı değil: trafiği yoğun yolda daha çok kaza bildirilir."""
import json, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

K = Path(__file__).resolve().parents[1]
G = K.parent / "tr-3b-sehir-glb" / "gorunum" / "trafik"
UA = {"User-Agent": "Mozilla/5.0 (compatible; acik-veri-istemci)", "Accept": "application/json"}
CSV = sorted(Path("D:/indir-ibb/uym").glob("uym_duyurular_*.csv"))[-1]

TUR = {"Kaza Bildirimi": 0, "Araç Yangını": 0, "Araç Arızası": 1,
       "Bakım-Onarım Çalışması": 2, "Yol Yapım Çalışması": 2, "Alt Yapı Çalışması": 2, "Çevre Düzenlemesi": 2, "İmalat Çalışması": 2,
       "Yolun Trafiğe Kapanması": 3, "Kontrollü Kapama (Protokol)": 3, "Etkinlik (Geçit, koşu, miting vb.)": 3,
       "Yoğun Trafik": 4, "Yolu Etkileyen Hava Koşulu": 4}
TUR_AD = ["kaza", "araç arızası", "yol çalışması", "yol kapama / etkinlik", "yoğunluk / hava"]
ALT = {"trafik kazası (hasarlı)": 1, "trafik kazası (yaralanmalı)": 2, "trafik kazası (zincirleme)": 3, "trafik kazası (can kaybı)": 4}
ALT_AD = ["", "hasarlı", "yaralanmalı", "zincirleme", "can kaybı", "araç yangını"]

d = pd.read_csv(CSV, encoding="utf-8-sig")
d["t0"] = pd.to_datetime(d.announcement_starting_datetime, errors="coerce")
d["t1"] = pd.to_datetime(d.announcement_ending_datetime, errors="coerce")
d = d[d.announcement_type_desc.isin(TUR) & d.t0.notna() & d.latitude.between(40.5, 41.7) & d.longitude.between(27.9, 30.0)].copy()
d["tur"] = d.announcement_type_desc.map(TUR).astype(int)
d["alt"] = d.accident_type.map(ALT).fillna(0).astype(int)
d.loc[d.announcement_type_desc == "Araç Yangını", "alt"] = 5
son = d.t0.max().normalize()
print(CSV.name, len(d), "olay,", d.t0.min().date(), "→", d.t0.max())

# ---- son 30 gün: noktalar
r = d[d.t0 >= son - pd.Timedelta(days=30)].sort_values("t0")
sure = ((r.t1 - r.t0).dt.total_seconds() / 60).clip(0, 24 * 60 * 14).fillna(-1).round().astype(int)
baslik = r.announcement_title.fillna("").str.strip().str.replace(r"\s+", " ", regex=True).str.slice(0, 160)
nokta = {"lon": r.longitude.round(5).tolist(), "lat": r.latitude.round(5).tolist(), "tur": r.tur.tolist(), "alt": r.alt.tolist(),
         "zaman": r.t0.dt.strftime("%Y-%m-%d %H:%M").tolist(), "sure_dk": sure.tolist(),
         "serit": r.closed_lane.fillna(-9).astype(int).tolist(), "baslik": baslik.tolist()}
print("son 30 gün", len(r), r.tur.value_counts().sort_index().to_dict())

# ---- kara noktalar: 2024-01-01'den bu yana kazalar, geohash-7
B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash(la, lo, n=7):
    la0, la1, lo0, lo1 = np.full_like(la, -90.0), np.full_like(la, 90.0), np.full_like(lo, -180.0), np.full_like(lo, 180.0)
    kod = np.zeros((len(la), n), dtype=np.int64); cift = True
    for i in range(n * 5):
        if cift:
            m = (lo0 + lo1) / 2; b = lo >= m; lo0 = np.where(b, m, lo0); lo1 = np.where(b, lo1, m)
        else:
            m = (la0 + la1) / 2; b = la >= m; la0 = np.where(b, m, la0); la1 = np.where(b, la1, m)
        kod[:, i // 5] = kod[:, i // 5] * 2 + b; cift = not cift
    return np.array(["".join(B32[c] for c in s) for s in kod])


k = d[(d.tur == 0) & (d.t0 >= "2024-01-01")].copy()
k["gh"] = geohash(k.latitude.to_numpy(np.float64), k.longitude.to_numpy(np.float64))
k["saat"] = k.t0.dt.hour
g = k.groupby("gh").agg(n=("tur", "size"), lat=("latitude", "mean"), lon=("longitude", "mean"),
                        yarali=("alt", lambda s: int((s == 2).sum())), olum=("alt", lambda s: int((s == 4).sum())),
                        zincir=("alt", lambda s: int((s == 3).sum())), saat=("saat", lambda s: int(s.mode().iloc[0])))
ESIK = 8
g = g[g.n >= ESIK].sort_values("n", ascending=False)
ad = k.groupby("gh").announcement_title.agg(lambda s: s.str.split(",").str[0].str.strip().mode().iloc[0][:70])
kara = {"lon": g.lon.round(5).tolist(), "lat": g.lat.round(5).tolist(), "n": g.n.astype(int).tolist(), "yarali": g.yarali.tolist(),
        "olum": g.olum.tolist(), "zincir": g.zincir.tolist(), "en_sik_saat": g.saat.tolist(), "yer": ad.reindex(g.index).fillna("").tolist()}
print("kara nokta", len(g), "| en çok:", g.n.iloc[0], ad[g.index[0]], "| toplam kaza", len(k))

G.mkdir(exist_ok=True)
(G / "34_Istanbul_olay.json").write_text(json.dumps({
    "kaynak": "İBB Açık Veri Portalı, Ulaşım Yönetim Merkezi Trafik Duyuruları Verisi (İBB Açık Veri Lisansı)",
    "dosya": CSV.name, "veri_sonu": str(d.t0.max())[:16], "nokta_donem": [str((son - pd.Timedelta(days=30)).date()), str(d.t0.max())[:16]],
    "kara_donem": ["2024-01-01", str(d.t0.max())[:10]], "kara_esik": ESIK, "kara_hucre": "geohash-7 (≈150 m)",
    "tur_ad": TUR_AD, "alt_ad": ALT_AD, "nokta": nokta, "kara": kara}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

# ---- canlı indeks: geçmiş → tipik (gün türü × saat)
try:
    with urllib.request.urlopen(urllib.request.Request("https://api.ibb.gov.tr/tkmservices/api/TrafficData/v1/TrafficIndexHistory/400/H", headers=UA), timeout=90) as f:
        h = pd.DataFrame(json.loads(f.read()))
except Exception as e:
    sys.exit(f"indeks geçmişi alınamadı: {e}")
h["t"] = pd.to_datetime(h.TrafficIndexDate); h = h.sort_values("t")
(K / "veri").mkdir(exist_ok=True); h[["t", "TrafficIndex"]].to_csv(K / "veri" / "ibb_trafik_indeks_saatlik.csv", index=False)
gw = h.t.dt.dayofweek; h["gt"] = np.where(gw < 5, 0, np.where(gw == 5, 1, 2)); h["sa"] = h.t.dt.hour
tip = h.groupby(["gt", "sa"]).TrafficIndex.median().unstack().reindex(index=[0, 1, 2], columns=range(24))
(G / "34_Istanbul_indeks.json").write_text(json.dumps({
    "kaynak": "İBB Trafik İndeks Değeri web servisi (İBB Açık Veri Lisansı)", "donem": [str(h.t.min())[:16], str(h.t.max())[:16]],
    "saat_sayisi": len(h), "tipik": [[round(float(x), 1) for x in tip.loc[i]] for i in range(3)]}, ensure_ascii=False), encoding="utf-8")
print("indeks", len(h), "saat,", h.t.min(), "→", h.t.max())
for i, a in enumerate(["hafta içi", "cumartesi", "pazar"]):
    print(" ", a, "tipik 08:", tip.loc[i, 8], "18:", tip.loc[i, 18], "03:", tip.loc[i, 3])
for f in ("34_Istanbul_olay.json", "34_Istanbul_indeks.json"):
    print(f, round((G / f).stat().st_size / 1024), "KB")
