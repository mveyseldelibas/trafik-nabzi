"""81 il için tipik gün tahmini ve harita dosyaları: web/veri/il/<il>/{hucre,yol}.json + web/veri/iller.json.
İstanbul'da ölçüm (İBB) gösterilir; diğer illerde model tahmini (egit.py). Yollar: OSM ana yollar (motorway … tertiary + bağlantılar),
hücreye bağlı, sadeleştirilmiş. Kullanım: python tahmin.py [il ...]"""
import base64, json, os, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from oznitelik import geohash, TIP, AG  # noqa: E402

K = Path(__file__).resolve().parents[2]; EK = Path(os.environ.get("TN_KAYNAK", "."))
W = K / "web" / "veri" / "il"; W.mkdir(parents=True, exist_ok=True)
MY = joblib.load(K / "model/yogunluk.joblib"); MH = joblib.load(K / "model/hiz_medyan.joblib")
SIN = ["motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"]
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def sade(p, tol=1.2e-4):
    if len(p) < 3: return p
    a, b = p[0], p[-1]; d = b - a; Ln = np.hypot(*d) or 1e-12
    e = np.abs(d[0] * (p[1:-1, 1] - a[1]) - d[1] * (p[1:-1, 0] - a[0])) / Ln; i = int(np.argmax(e))
    if e[i] < tol: return np.array([a, b])
    return np.vstack([sade(p[:i + 2], tol)[:-1], sade(p[i + 1:], tol)])


def tahmin72(m, X):
    Z = X[m["oz"]].copy()
    for c in m["log"]: Z[c] = np.log1p(Z[c].clip(lower=0))
    n = len(Z); Z = pd.concat([Z] * 72, ignore_index=True)
    Z["gun_turu"] = np.repeat(np.arange(72) // 24, n); Z["saat"] = np.repeat(np.arange(72) % 24, n)
    return m["model"].predict(Z).reshape(72, n).T  # hücre × dilim


def yollar(il, hi, ana_sinif):
    M = json.loads((AG / f"{il}.json").read_text(encoding="utf-8")); buf = (AG / f"{il}.bin").read_bytes()
    A = {d["ad"]: np.frombuffer(buf, dtype=TIP[d["tip"]], count=d["n"], offset=d["ofset"]) for d in M["diziler"]}
    cmap = {M["sinif"].index(s): k for k, s in enumerate(SIN) if s in ana_sinif}
    sec = np.where(np.isin(A["cls"], list(cmap)))[0]
    dxy = A["dugum_xy"].reshape(-1, 2).astype(np.float64); gxy = A["geo_xy"].reshape(-1, 2).astype(np.float64)
    b0, b1, s = M["base_lonlat"][0], M["base_lonlat"][1], M["olcek"]
    orta = (dxy[A["u"][sec]] + dxy[A["v"][sec]]) / 2
    gh = geohash(b1 + orta[:, 1] / s, b0 + orta[:, 0] / s)
    gor = set(); hc, sc, co, of = [], [], [], [0]
    for e, g in zip(sec, gh):
        h = hi.get(g)
        if h is None: continue
        u, v = int(A["u"][e]), int(A["v"][e]); an = (min(u, v), max(u, v))
        if an in gor: continue
        gor.add(an); n = int(A["gn"][e]); g0 = int(A["g0"][e])
        P = np.vstack([dxy[u], gxy[g0:g0 + max(0, n - 2)], dxy[v]]) if n > 2 else np.vstack([dxy[u], dxy[v]])
        ll = sade(np.column_stack([b0 + P[:, 0] / s, b1 + P[:, 1] / s])); q = np.round(ll * 1e5).astype(np.int64)
        co.extend(np.concatenate([q[:1], np.diff(q, axis=0)]).ravel().tolist()); of.append(len(co) // 2); hc.append(h); sc.append(cmap[int(A["cls"][e])])
    return {"sinif": SIN, "h": hc, "s": sc, "o": of, "c": co, "kaynak": "© OpenStreetMap katkıcıları (ODbL)"}


def il_isle(il):
    X = pd.read_parquet(K / "veri/oznitelik" / f"{il}.parquet")
    olcum = il == "34_Istanbul"
    if olcum:  # ölçülen hücreler + ölçüm olmayan ana yol hücrelerine tahmin
        T = pd.read_parquet(EK / "tr-ibb-trafik/veri/ibb_trafik_saatlik.parquet")
        X = X[~X.gh.isin(set(T.geohash))]
    y = np.clip(tahmin72(MY, X), 0, 1); v = np.clip(tahmin72(MH, X), 3, 130)
    gh = X.gh.tolist(); Y = np.round(y * 250).astype(np.uint8); H = np.round(v).astype(np.uint8); kaynak = np.ones(len(gh), np.uint8)  # 1 = tahmin
    if olcum:
        hs = sorted(T.geohash.unique()); hi = {h: i for i, h in enumerate(hs)}
        Yo = np.full((len(hs), 72), 255, np.uint8); Ho = np.full((len(hs), 72), 255, np.uint8)
        ii = T.geohash.map(hi).to_numpy(); jj = T.gun_turu.to_numpy().astype(int) * 24 + T.saat.to_numpy().astype(int)
        Yo[ii, jj] = np.round(T.yogunluk.to_numpy() * 250).astype(np.uint8); Ho[ii, jj] = np.clip(np.round(T.hiz_medyan.to_numpy()), 0, 254).astype(np.uint8)
        gh = hs + gh; Y = np.vstack([Yo, Y]); H = np.vstack([Ho, H]); kaynak = np.r_[np.zeros(len(hs), np.uint8), kaynak]
    hi = {h: i for i, h in enumerate(gh)}
    ana = SIN if not olcum else ["motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"]
    yol = yollar(il, hi, ana)
    d = W / il; d.mkdir(exist_ok=True)
    (d / "hucre.json").write_text(json.dumps({"gh": gh, "dilim": 72, "y": b64(Y), "hiz": b64(H), "kaynak": b64(kaynak),
        "not": "kaynak 0 = İBB ölçümü, 1 = model tahmini (İstanbul'da eğitildi)"}, ensure_ascii=False), encoding="utf-8")
    (d / "yol.json").write_text(json.dumps(yol, separators=(",", ":")), encoding="utf-8")
    lat, lon = X.lat.to_numpy(), X.lon.to_numpy(); mk = X.loc[X.merkez_km.idxmin()]
    return {"il": il, "hucre": len(gh), "olcum": int((kaynak == 0).sum()), "yol": len(yol["h"]),
            "merkez": [round(float(mk.lon), 4), round(float(mk.lat), 4)], "kutu": [round(float(lon.min()), 3), round(float(lat.min()), 3), round(float(lon.max()), 3), round(float(lat.max()), 3)],
            "boyut_kb": round(((d / "hucre.json").stat().st_size + (d / "yol.json").stat().st_size) / 1024),
            "hafta_ici_18_ort": round(float(y[:, 18].mean()), 3), "hafta_ici_04_ort": round(float(y[:, 4].mean()), 3)}


if __name__ == "__main__":
    iller = sys.argv[1:] or sorted(p.stem for p in (K / "veri/oznitelik").glob("*.parquet"))
    ozet_yol = K / "web/veri/iller.json"; oz = json.loads(ozet_yol.read_text(encoding="utf-8")) if ozet_yol.exists() else {}
    for il in iller:
        r = il_isle(il); oz[il] = r; print(json.dumps(r, ensure_ascii=False), flush=True)
        ozet_yol.write_text(json.dumps(oz, ensure_ascii=False, indent=0), encoding="utf-8")
