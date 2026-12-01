"""81 il için geohash-6 hücre öznitelikleri (Türkiye geneli trafik tahmini girdisi).

Yalnız açık veri: OSM yol ağı (ODbL; tr-3b-sehir-glb/gorunum/ag/<il>) ve Türkiye 3B şehir karoları bina envanteri
(Microsoft Global ML Building Footprints + OSM, kat sayıları çoğunlukla model tahmini; veri_v4/buildings_<il>.parquet).
Hücre = ana yol (motorway … tertiary + bağlantılar) geçen her geohash-6 (~1,2 × 0,6 km).
Öznitelikler: hücredeki yol uzunlukları (sınıf grubuna göre), şerit, hız sınırı, tek yön payı, ışık/kavşak sayısı;
çok ölçekli yoğunluk (z15 karosunda ve 3×3, 7×7, 15×15 karo pencerelerinde bina sayısı, toplam kat, tüm yol ve ana yol uzunluğu;
≈1, 3, 7, 14 km), il içindeki yoğunluk tepesine uzaklık. İl düzeyi sabitler (nüfus vb.) bilerek yok: model yalnız İstanbul'da
eğitildiği için il sabitini öğrenemez; şehir ölçeği yerel çok ölçekli yoğunlukla temsil edilir.
Çıktı: veri/oznitelik/<il>.parquet. Kullanım: python oznitelik.py [il ...]   (TN_KAYNAK = evren-katkilari kökü)"""
import json, math, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

EK = Path(os.environ.get("TN_KAYNAK", "."))
AG = EK / "tr-3b-sehir-glb/gorunum/ag"; BINA = EK / "tr-3b-sehir-glb/veri_v4"
OUT = Path(__file__).resolve().parents[2] / "veri" / "oznitelik"; OUT.mkdir(parents=True, exist_ok=True)
TIP = {"int32": np.int32, "float32": np.float32, "uint8": np.uint8, "uint16": np.uint16}
GRUP = {"motorway": "oto", "trunk": "oto", "primary": "bir", "secondary": "iki", "tertiary": "uc",
        "motorway_link": "bag", "trunk_link": "bag", "primary_link": "bag", "secondary_link": "bag", "tertiary_link": "bag"}
SURUS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service", "road",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "busway"}
Z = 15
B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash(la, lo, n=6):
    la0, la1, lo0, lo1 = np.full_like(la, -90.0), np.full_like(la, 90.0), np.full_like(lo, -180.0), np.full_like(lo, 180.0)
    kod = np.zeros((len(la), n), dtype=np.int64); cift = True
    for i in range(n * 5):
        if cift:
            m = (lo0 + lo1) / 2; b = lo >= m; lo0 = np.where(b, m, lo0); lo1 = np.where(b, lo1, m)
        else:
            m = (la0 + la1) / 2; b = la >= m; la0 = np.where(b, m, la0); la1 = np.where(b, la1, m)
        kod[:, i // 5] = kod[:, i // 5] * 2 + b; cift = not cift
    return np.array(["".join(B32[c] for c in r) for r in kod])


def gh_merkez(g):
    la, lo, cift = [-90.0, 90.0], [-180.0, 180.0], True
    for ch in g:
        v = B32.index(ch)
        for b in range(4, -1, -1):
            r = lo if cift else la; m = (r[0] + r[1]) / 2
            if (v >> b) & 1: r[0] = m
            else: r[1] = m
            cift = not cift
    return (la[0] + la[1]) / 2, (lo[0] + lo[1]) / 2


def karo(lat, lon):
    n = 2 ** Z; x = (np.asarray(lon) + 180) / 360 * n
    lr = np.radians(np.asarray(lat)); y = (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2 * n
    return np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)


def pencere(grid, r):  # (2r+1)^2 karo penceresi toplamı (toplamlı alan tablosu)
    p = np.pad(grid, r + 1); c = p.cumsum(0).cumsum(1); k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def il_isle(il):
    M = json.loads((AG / f"{il}.json").read_text(encoding="utf-8")); buf = (AG / f"{il}.bin").read_bytes()
    A = {d["ad"]: np.frombuffer(buf, dtype=TIP[d["tip"]], count=d["n"], offset=d["ofset"]) for d in M["diziler"]}
    sinif = np.array(M["sinif"]); cls = sinif[A["cls"]]
    dxy = A["dugum_xy"].reshape(-1, 2).astype(np.float64)
    b0, b1, s = M["base_lonlat"][0], M["base_lonlat"][1], M["olcek"]
    u, v = A["u"].astype(np.int64), A["v"].astype(np.int64)
    orta = (dxy[u] + dxy[v]) / 2; lon = b0 + orta[:, 0] / s; lat = b1 + orta[:, 1] / s
    L = A["len"].astype(np.float64)
    surus = np.isin(cls, list(SURUS)); ana = np.isin(cls, list(GRUP))
    # kavşak: sürülebilir ağda derecesi ≥ 3 olan düğüm
    der = np.bincount(np.concatenate([u[surus], v[surus]]), minlength=len(dxy))
    kav = np.where(der >= 3)[0]; klon = b0 + dxy[kav, 0] / s; klat = b1 + dxy[kav, 1] / s
    isik = (A["flg"] & 16) > 0

    # ---- hücre düzeyi (yalnız ana yol geçen hücreler)
    gh = geohash(lat[ana], lon[ana]); E = pd.DataFrame({"gh": gh, "L": L[ana], "g": pd.Series(cls[ana]).map(GRUP).to_numpy(),
        "ser": A["lanes"][ana].astype(float), "spd": A["spd"][ana].astype(float), "ow": (A["ow"][ana] > 0).astype(float), "isik": isik[ana].astype(float)})
    E["ser"] = E.ser.replace(0, np.nan); E["spd"] = E.spd.replace(0, np.nan)
    H = E.pivot_table(index="gh", columns="g", values="L", aggfunc="sum", fill_value=0).add_prefix("L_")
    for g in ["oto", "bir", "iki", "uc", "bag"]:
        if "L_" + g not in H: H["L_" + g] = 0.0
    H["L_ana"] = H[[c for c in H if c.startswith("L_")]].sum(axis=1)
    w = lambda c: E.assign(_x=E[c] * E.L, _w=E.L.where(E[c].notna(), 0)).groupby("gh").apply(lambda t: t._x.sum() / t._w.sum() if t._w.sum() > 0 else np.nan, include_groups=False)
    H["serit"] = w("ser"); H["hiz_siniri"] = w("spd")
    H["tek_yon"] = E.assign(_x=E.ow * E.L).groupby("gh")._x.sum() / H.L_ana
    H["isik"] = E.groupby("gh").isik.sum()
    gh_all = geohash(lat[surus], lon[surus]); H["L_surus"] = pd.Series(L[surus]).groupby(gh_all).sum().reindex(H.index).fillna(0).to_numpy()
    H["kavsak"] = pd.Series(1, index=geohash(klat, klon)).groupby(level=0).sum().reindex(H.index).fillna(0).to_numpy()
    mer = np.array([gh_merkez(g) for g in H.index]); H["lat"] = mer[:, 0]; H["lon"] = mer[:, 1]

    # ---- z15 karo ızgarası: bina ve yol yoğunluğu, çok ölçekli
    bp = BINA / f"buildings_{il}.parquet"
    if bp.exists():
        t = pq.read_table(bp, columns=["tile_id", "floors"]).to_pandas()
        xy = t.tile_id.str.split("/", expand=True); bx = xy[1].astype(np.int64).to_numpy(); by = xy[2].astype(np.int64).to_numpy(); bk = t.floors.clip(1, 60).to_numpy(np.float64)
    else:
        bx = by = np.zeros(0, np.int64); bk = np.zeros(0)
    yx, yy = karo(lat[surus], lon[surus]); ax, ay = karo(lat[ana], lon[ana]); hx, hy = karo(H.lat.to_numpy(), H.lon.to_numpy())
    x0 = min(hx.min(), yx.min(), bx.min() if len(bx) else 10**9) - 16; y0 = min(hy.min(), yy.min(), by.min() if len(by) else 10**9) - 16
    x1 = max(hx.max(), yx.max(), bx.max() if len(bx) else 0) + 16; y1 = max(hy.max(), yy.max(), by.max() if len(by) else 0) + 16
    sek = (y1 - y0 + 1, x1 - x0 + 1)
    def izg(x, y, w):
        g = np.zeros(sek); np.add.at(g, (y - y0, x - x0), w); return g
    G = {"bina": izg(bx, by, np.ones(len(bx))), "kat": izg(bx, by, bk), "yol": izg(yx, yy, L[surus]), "anayol": izg(ax, ay, L[ana])}
    iy, ix = hy - y0, hx - x0
    for ad, g in G.items():
        for r, et in [(0, "1"), (1, "3"), (3, "7"), (7, "15")]:
            H[f"{ad}_{et}"] = (g if r == 0 else pencere(g, r))[iy, ix]
    H["kat_ort_7"] = H.kat_7 / H.bina_7.replace(0, np.nan)
    pk = pencere(G["kat"], 3); tepe = np.unravel_index(np.argmax(pk), pk.shape)  # pencere çıktısı bir satır/sütun fazla
    tx, ty = tepe[1] + x0 + 0.5, tepe[0] + y0 + 0.5; n = 2 ** Z
    tlon = tx / n * 360 - 180; tlat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
    H["merkez_km"] = np.hypot((H.lon - tlon) * 111.32 * math.cos(math.radians(tlat)), (H.lat - tlat) * 110.57)
    H["il"] = il
    H.index.name = "gh"; H = H.reset_index()
    H.to_parquet(OUT / f"{il}.parquet", index=False)
    return len(H)


if __name__ == "__main__":
    iller = sys.argv[1:] or sorted(p.stem for p in AG.glob("*.json"))
    for il in iller:
        if (OUT / f"{il}.parquet").exists() and il not in sys.argv[1:]:
            continue
        try:
            print(il, il_isle(il), "hücre", flush=True)
        except Exception as e:
            print(il, "HATA", repr(e)[:200], flush=True)
