"""İBB Saatlik Trafik Yoğunluk Veri Seti (İBB Açık Veri Lisansı, atıf şart) → gün türü × saat özeti ve görüntüleyici katmanı.

Girdi: D:/indir-ibb/traffic_density_2024{10,11}.csv, 202501.csv (geohash-6 hücre ≈ 1,2 × 0,6 km, saatlik ortalama hız ve araç sayısı).
Bayram/tatil günleri (29.10.2024, 01.01.2025) çıkarılır. Gün türü: 0 hafta içi, 1 cumartesi, 2 pazar.
Serbest akış hızı: hücrenin bütün (gün türü, saat) medyanlarının 90. yüzdeliği. Yoğunluk = 1 − hız / serbest hız (0–1).
Çıktılar:
  veri/ibb_trafik_saatlik.parquet  (hücre × gün türü × saat; HF veri seti)
  ../tr-3b-sehir-glb/gorunum/trafik/34_Istanbul.{bin,json}  (ana yol kenarları → hücre; hücre × 72 dilim yoğunluk ve hız)
Yollar: OSM (ODbL) navigasyon ağı gorunum/ag/34_Istanbul. Hücredeki bütün ana yollar aynı değeri alır (veri çözünürlüğü)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

K = Path(__file__).resolve().parents[1]
G = K.parent / "tr-3b-sehir-glb" / "gorunum"
CSV = [Path(f"D:/indir-ibb/traffic_density_{a}.csv") for a in ("202410", "202411", "202501")]
TATIL = {"2024-10-29", "2025-01-01"}
(K / "veri").mkdir(parents=True, exist_ok=True)

parca = []
for f in CSV:
    d = pd.read_csv(f, usecols=["DATE_TIME", "LATITUDE", "LONGITUDE", "GEOHASH", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"],
                    dtype={"GEOHASH": "category", "LATITUDE": "float32", "LONGITUDE": "float32", "AVERAGE_SPEED": "float32", "NUMBER_OF_VEHICLES": "float32"})
    t = pd.to_datetime(d.pop("DATE_TIME"))
    d = d[~t.dt.strftime("%Y-%m-%d").isin(TATIL)]; t = t[d.index]
    gw = t.dt.dayofweek.to_numpy()
    d["gun_turu"] = np.where(gw < 5, 0, np.where(gw == 5, 1, 2)).astype("uint8")
    d["saat"] = t.dt.hour.astype("uint8"); d["gun"] = t.dt.strftime("%Y%m%d").astype("int32")
    d["GEOHASH"] = d["GEOHASH"].astype(str)
    parca.append(d); print(f.name, len(d), "satır")
D = pd.concat(parca, ignore_index=True); del parca
print("toplam", len(D), "satır,", D.GEOHASH.nunique(), "hücre")

g = D.groupby(["GEOHASH", "gun_turu", "saat"]).agg(hiz_medyan=("AVERAGE_SPEED", "median"), arac_ort=("NUMBER_OF_VEHICLES", "mean"),
                                                   gun_sayisi=("gun", "nunique"), lat=("LATITUDE", "first"), lon=("LONGITUDE", "first")).reset_index()
g = g[g.gun_sayisi >= 3]
serbest = g.groupby("GEOHASH").hiz_medyan.quantile(0.9).rename("serbest_hiz")
yeter = g.groupby("GEOHASH").size(); serbest = serbest[yeter[yeter >= 24].index]
g = g.merge(serbest, left_on="GEOHASH", right_index=True)
g["yogunluk"] = (1 - g.hiz_medyan / g.serbest_hiz).clip(0, 1).astype("float32")
g = g.rename(columns={"GEOHASH": "geohash"})[["geohash", "lat", "lon", "gun_turu", "saat", "hiz_medyan", "arac_ort", "gun_sayisi", "serbest_hiz", "yogunluk"]]
g.to_parquet(K / "veri" / "ibb_trafik_saatlik.parquet", index=False)
print("özet", len(g), "satır,", g.geohash.nunique(), "hücre")
for gt, ad in enumerate(["hafta içi", "cumartesi", "pazar"]):
    s = g[g.gun_turu == gt].groupby("saat").yogunluk.mean()
    print(ad, "en yoğun saat", int(s.idxmax()), round(float(s.max()), 2), "| en sakin", int(s.idxmin()), round(float(s.min()), 2))

# ---- ana yol kenarları → hücre
M = json.loads((G / "ag" / "34_Istanbul.json").read_text(encoding="utf-8"))
buf = (G / "ag" / "34_Istanbul.bin").read_bytes()
A = {d["ad"]: np.frombuffer(buf, dtype={"int32": np.int32, "float32": np.float32, "uint8": np.uint8, "uint16": np.uint16}[d["tip"]], count=d["n"], offset=d["ofset"]) for d in M["diziler"]}
ANA = {M["sinif"].index(s) for s in ("motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link")}
secili = np.where(np.isin(A["cls"], list(ANA)))[0]
gxy = A["geo_xy"].reshape(-1, 2)
# geo_xy yalnız ARA noktaları tutar (gn = uçlar dahil nokta sayısı); ara nokta yoksa iki düğümün ortası
dxy = A["dugum_xy"].reshape(-1, 2).astype(np.float64)
gn = A["gn"][secili].astype(np.int64); ic = gn > 2
orta_xy = (dxy[A["u"][secili]] + dxy[A["v"][secili]]) / 2
orta_xy[ic] = gxy[A["g0"][secili][ic] + (gn[ic] - 2) // 2]
lon = M["base_lonlat"][0] + orta_xy[:, 0] / M["olcek"]; lat = M["base_lonlat"][1] + orta_xy[:, 1] / M["olcek"]

B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash(la, lo, n=6):
    la0, la1, lo0, lo1 = np.full_like(la, -90.0), np.full_like(la, 90.0), np.full_like(lo, -180.0), np.full_like(lo, 180.0)
    kod = np.zeros((len(la), n), dtype=np.int64); bit = 0; cift = True
    for i in range(n * 5):
        if cift:
            m = (lo0 + lo1) / 2; b = lo >= m; lo0 = np.where(b, m, lo0); lo1 = np.where(b, lo1, m)
        else:
            m = (la0 + la1) / 2; b = la >= m; la0 = np.where(b, m, la0); la1 = np.where(b, la1, m)
        kod[:, i // 5] = kod[:, i // 5] * 2 + b; cift = not cift
    return np.array(["".join(B32[c] for c in r) for r in kod])


gh = geohash(lat.astype(np.float64), lon.astype(np.float64))
hucreler = sorted(set(g.geohash))
hi = {h: i for i, h in enumerate(hucreler)}
eh = np.array([hi.get(h, -1) for h in gh])
var = eh >= 0
print("ana yol kenarı", len(secili), "| hücreye düşen", int(var.sum()), f"(%{100 * var.mean():.1f})")
kenar = secili[var].astype(np.int32); kh = eh[var].astype(np.uint16)
Y = np.full((len(hucreler), 72), 255, np.uint8); H = np.zeros((len(hucreler), 72), np.uint8)
ii = g.geohash.map(hi).to_numpy(); jj = (g.gun_turu.to_numpy().astype(int) * 24 + g.saat.to_numpy().astype(int))
Y[ii, jj] = np.round(g.yogunluk.to_numpy() * 250).astype(np.uint8); H[ii, jj] = np.clip(np.round(g.hiz_medyan.to_numpy()), 0, 254).astype(np.uint8)
(G / "trafik").mkdir(exist_ok=True)
parcalar, ofs, meta = [kenar.tobytes(), kh.tobytes(), Y.tobytes(), H.tobytes()], 0, []
for ad, p, tip, n in zip(["kenar", "hucre", "yogunluk", "hiz"], parcalar, ["int32", "uint16", "uint8", "uint8"], [len(kenar), len(kh), Y.size, H.size]):
    meta.append({"ad": ad, "tip": tip, "ofset": ofs, "n": n}); ofs += len(p)
    if ofs % 4: parcalar[parcalar.index(p)] = p + b"\0" * (4 - ofs % 4); ofs += 4 - ofs % 4
(G / "trafik" / "34_Istanbul.bin").write_bytes(b"".join(parcalar))
(G / "trafik" / "34_Istanbul.json").write_text(json.dumps({
    "il": "34_Istanbul", "hucre_sayisi": len(hucreler), "dilim": "gun_turu*24+saat (0 hafta içi, 1 cumartesi, 2 pazar)", "yogunluk_olcek": 250, "veri_yok": 255,
    "donem": "Ekim-Kasım 2024, Ocak 2025 (bayramlar hariç)", "kaynak": "İBB Açık Veri Portalı, Saatlik Trafik Yoğunluk Veri Seti (İBB Açık Veri Lisansı)",
    "yollar": "(c) OpenStreetMap katkıcıları (ODbL)", "diziler": meta}, ensure_ascii=False), encoding="utf-8")
print("görüntüleyici dosyası", round(ofs / 2**20, 1), "MB")
