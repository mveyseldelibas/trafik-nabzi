"""Trafik Nabzı web sayfası veri dosyaları (web/veri/).
Girdi: İBB saatlik trafik özeti (tr-ibb-trafik/veri/ibb_trafik_saatlik.parquet), OSM yol ağı (tr-3b-sehir-glb/gorunum/ag/34_Istanbul),
olay ve indeks dosyaları (olay_hazirla.py çıktıları). Çıktılar:
  hucre.json  geohash-6 hücreleri + gün türü × saat (72 dilim) yoğunluk (0-250, 255 = veri yok) ve medyan hız, base64
  yol.json    ana yollar (motorway, trunk, primary, secondary + bağlantılar) hücreye bağlı, 5 basamak koordinat, sadeleştirilmiş
  olay.json, indeks.json  kopya"""
import base64, json, os, shutil
from pathlib import Path

import numpy as np
import pandas as pd

EK = Path(os.environ.get("TN_KAYNAK", "."))  # tr-ibb-trafik/ ve tr-3b-sehir-glb/ klasörlerini içeren kök
W = Path(__file__).resolve().parents[1] / "web" / "veri"; W.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(EK / "tr-ibb-trafik/veri/ibb_trafik_saatlik.parquet")
hucre = sorted(g.geohash.unique()); hi = {h: i for i, h in enumerate(hucre)}
Y = np.full((len(hucre), 72), 255, np.uint8); H = np.full((len(hucre), 72), 255, np.uint8)
ii = g.geohash.map(hi).to_numpy(); jj = g.gun_turu.to_numpy().astype(int) * 24 + g.saat.to_numpy().astype(int)
Y[ii, jj] = np.round(g.yogunluk.to_numpy() * 250).astype(np.uint8); H[ii, jj] = np.clip(np.round(g.hiz_medyan.to_numpy()), 0, 254).astype(np.uint8)
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
(W / "hucre.json").write_text(json.dumps({"gh": hucre, "dilim": 72, "y": b64(Y), "hiz": b64(H),
    "donem": "Ekim-Kasım 2024, Ocak 2025 (bayramlar hariç)", "kaynak": "İBB Açık Veri Portalı, Saatlik Trafik Yoğunluk Veri Seti (İBB Açık Veri Lisansı)"}, ensure_ascii=False), encoding="utf-8")

# ---- yollar
G = EK / "tr-3b-sehir-glb/gorunum/ag"
M = json.loads((G / "34_Istanbul.json").read_text(encoding="utf-8")); buf = (G / "34_Istanbul.bin").read_bytes()
A = {d["ad"]: np.frombuffer(buf, dtype={"int32": np.int32, "float32": np.float32, "uint8": np.uint8, "uint16": np.uint16}[d["tip"]], count=d["n"], offset=d["ofset"]) for d in M["diziler"]}
SIN = ["motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"]
cls_map = {M["sinif"].index(s): k for k, s in enumerate(SIN)}
sec = np.where(np.isin(A["cls"], list(cls_map)))[0]
dxy = A["dugum_xy"].reshape(-1, 2).astype(np.float64); gxy = A["geo_xy"].reshape(-1, 2).astype(np.float64)
b0, b1, s = M["base_lonlat"][0], M["base_lonlat"][1], M["olcek"]
B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def gh6(la, lo):
    la0, la1, lo0, lo1 = -90.0, 90.0, -180.0, 180.0; k = []; v = 0; cift = True
    for i in range(30):
        if cift:
            m = (lo0 + lo1) / 2; b = lo >= m; lo0, lo1 = (m, lo1) if b else (lo0, m)
        else:
            m = (la0 + la1) / 2; b = la >= m; la0, la1 = (m, la1) if b else (la0, m)
        v = v * 2 + b; cift = not cift
        if i % 5 == 4: k.append(B32[v]); v = 0
    return "".join(k)


def sade(p, tol=1.2e-4):  # Douglas-Peucker, derece (~10 m)
    if len(p) < 3: return p
    a, b = p[0], p[-1]; d = b - a; L = np.hypot(*d) or 1e-12
    e = np.abs(np.cross(d, p[1:-1] - a)) / L; i = int(np.argmax(e))
    if e[i] < tol: return np.array([a, b])
    return np.vstack([sade(p[:i + 2], tol)[:-1], sade(p[i + 1:], tol)])


gor = set(); hc, sc, co, of = [], [], [], [0]
for e in sec:
    u, v = int(A["u"][e]), int(A["v"][e]); anah = (min(u, v), max(u, v))
    if anah in gor: continue
    gor.add(anah)
    n = int(A["gn"][e]); g0 = int(A["g0"][e])
    P = np.vstack([dxy[u], gxy[g0:g0 + max(0, n - 2)], dxy[v]]) if n > 2 else np.vstack([dxy[u], dxy[v]])
    ll = np.column_stack([b0 + P[:, 0] / s, b1 + P[:, 1] / s]); m = ll[len(ll) // 2] if len(ll) > 2 else ll.mean(0)
    h = hi.get(gh6(m[1], m[0]))
    if h is None: continue
    ll = sade(ll); q = np.round(ll * 1e5).astype(np.int64)
    co.extend(np.concatenate([q[:1], np.diff(q, axis=0)]).ravel().tolist()); of.append(len(co) // 2); hc.append(h); sc.append(cls_map[int(A["cls"][e])])
(W / "yol.json").write_text(json.dumps({"sinif": SIN, "h": hc, "s": sc, "o": of, "c": co, "not": "c: 1e5 ölçekli lon,lat; her yolun ilk noktası mutlak, sonrakiler fark",
    "kaynak": "© OpenStreetMap katkıcıları (ODbL)"}, separators=(",", ":")), encoding="utf-8")
for a, b in (("tr-3b-sehir-glb/gorunum/trafik/34_Istanbul_olay.json", "olay.json"), ("tr-3b-sehir-glb/gorunum/trafik/34_Istanbul_indeks.json", "indeks.json")):
    shutil.copy(EK / a, W / b)
for f in sorted(W.iterdir()):
    print(f.name, round(f.stat().st_size / 1024), "KB")
print("yol", len(hc), "hücre", len(hucre))
