"""Dış sınama: İstanbul'da eğitilen modelin İzmir'deki 8 ölçülmüş güzergâhta hız tahmini.

Ölçüm: İzmir Büyükşehir Belediyesi Açık Veri, "Ana Arterler Günlük Hız ve Süre Verileri" (İzmir Açık Veri Lisansı):
iş günlerinde 08:15, 09:15 ve 19:05'te güzergâh başı-sonu seyahat süresi ve ortalama hız (Yeşildere, Mustafa Kemal Sahil Bulvarı,
Anadolu, Ankara caddeleri; iki yön). Güzergâh geometrisi: uç noktalar OSM'den (Nominatim) bulunup OSM ana yol ağında en kısa yol.
Uç noktalardan biri yaklaşık (Nilüfer Kavşağı OSM'de adıyla yok; Ankara Caddesi'nin Bornova ucu alındı). Kontrol için ölçülen
hız × süre ile bulunan güzergâh uzunluğu karşılaştırılır.
Tahmin: güzergâhın geçtiği hücrelerin tahmin hızlarının uzunluk ağırlıklı harmonik ortalaması (seyahat süresine denk).
Not: İBB hızı hücredeki araçların ortalama hızıdır, İzmir hızı uçtan uca seyahat hızıdır (ışıklar dahil); kavram birebir aynı değil."""
import json, os, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).parent))
from oznitelik import geohash, TIP  # noqa: E402

K = Path(__file__).resolve().parents[2]; EK = Path(os.environ.get("TN_KAYNAK", "."))
UC = {"Marina Kavşağı": (38.40632, 27.06844), "Konak Pier": (38.42278, 27.12958), "Gaziemir Kavşağı": (38.33041, 27.13561),
      "Zafer Payzın": (38.44318, 27.17188), "Çiğli Kavşağı": (38.48694, 27.07601), "Nilüfer Kavşağı": (38.45949, 27.22204),
      "Liman C": (38.44044, 27.15053)}
YAKLASIK = {"Nilüfer Kavşağı", "Gaziemir Kavşağı"}

ag = EK / "tr-3b-sehir-glb/gorunum/ag"
M = json.loads((ag / "35_Izmir.json").read_text(encoding="utf-8")); buf = (ag / "35_Izmir.bin").read_bytes()
A = {d["ad"]: np.frombuffer(buf, dtype=TIP[d["tip"]], count=d["n"], offset=d["ofset"]) for d in M["diziler"]}
ANA = ["motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"]
sec = np.where(np.isin(np.array(M["sinif"])[A["cls"]], ANA))[0]
u, v, L = A["u"][sec].astype(int), A["v"][sec].astype(int), A["len"][sec].astype(float)
nd = len(A["dugum_z"]); W = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])), shape=(nd, nd)).tocsr()
dxy = A["dugum_xy"].reshape(-1, 2).astype(float); b0, b1, s = M["base_lonlat"][0], M["base_lonlat"][1], M["olcek"]
dll = np.column_stack([b0 + dxy[:, 0] / s, b1 + dxy[:, 1] / s]); kul = np.unique(np.r_[u, v])
def en_yakin(la, lo): d = (dll[kul, 0] - lo) ** 2 * np.cos(np.radians(la)) ** 2 + (dll[kul, 1] - la) ** 2; return kul[np.argmin(d)]
kenar = {(a, b): i for i, (a, b) in enumerate(zip(u, v))}; kenar.update({(b, a): i for i, (a, b) in enumerate(zip(u, v))})

# ölçümler
sys.path.insert(0, os.environ.get("TN_XLSX", "."))
from xlsx_oku import oku  # noqa: E402
r = oku(os.environ.get("TN_IZMIR", "D:/indir-ibb/izmir/izbb-hiz-sure-verileri.xlsx"))["HızDakika"]
O = pd.DataFrame(r[1:]).rename(columns=dict(A="tarih", B="saat", C="bas", D="bit", E="hiz", F="sure"))
O["tarih"] = pd.to_datetime(O.tarih.astype(float), unit="D", origin="1899-12-30"); O["dk"] = (O.saat.astype(float) * 1440).round().astype(int)
O["hiz"] = pd.to_numeric(O.hiz, errors="coerce"); O["sure"] = pd.to_numeric(O.sure, errors="coerce")
O = O[(O.tarih >= "2023-01-01") & (O.tarih.dt.dayofweek < 5) & O.hiz.between(3, 130)]
O["saat_d"] = O.dk // 60; O["km"] = O.hiz * O.sure / 60
olc = O.groupby(["bas", "bit", "saat_d"]).agg(hiz=("hiz", "median"), n=("hiz", "size"), km=("km", "median"), dk_ort=("dk", "median")).reset_index()

X = pd.read_parquet(K / "veri/oznitelik/35_Izmir.parquet").set_index("gh")
mh = joblib.load(K / "model/hiz_medyan.joblib"); my = joblib.load(K / "model/yogunluk.joblib")
def tahmin(m, X, gt, sa):
    Z = X[m["oz"]].copy()
    for c in m["log"]: Z[c] = np.log1p(Z[c].clip(lower=0))
    Z["gun_turu"] = gt; Z["saat"] = sa; return pd.Series(m["model"].predict(Z), index=X.index)

sonuc = []; harita = []  # harita: sayfadaki "İzmir ölçüm güzergâhları" katmanı (web/veri/izmir_olcum.json)
for (bas, bit), g in olc.groupby(["bas", "bit"]):
    a, b = en_yakin(*UC[bas]), en_yakin(*UC[bit])
    dist, pred = dijkstra(W, indices=a, return_predecessors=True); yol = [b]
    while yol[-1] != a and pred[yol[-1]] >= 0: yol.append(pred[yol[-1]])
    yol = yol[::-1]; e = [kenar[(p, q)] for p, q in zip(yol[:-1], yol[1:])]
    orta = (dll[u[e]] + dll[v[e]]) / 2; gh = geohash(orta[:, 1].copy(), orta[:, 0].copy())
    uz = pd.Series(L[e]).groupby(gh).sum()
    harita.append({"bas": bas, "bit": bit, "yaklasik_uc": bas in YAKLASIK or bit in YAKLASIK, "km": round(dist[b] / 1000, 2),
                   "c": np.round(dll[yol], 5).tolist(), "olcum": {}})
    for _, o in g.iterrows():
        vh = tahmin(mh, X.loc[uz.index.intersection(X.index)], 0, int(o.saat_d)).clip(5, 120)
        yh = tahmin(my, X.loc[uz.index.intersection(X.index)], 0, int(o.saat_d)).clip(0, 1)
        w = uz.loc[vh.index]; v_tah = w.sum() / (w / vh).sum()
        harita[-1]["olcum"][f"{int(o.dk_ort) // 60:02d}:{int(o.dk_ort) % 60:02d}"] = {"hiz": round(float(o.hiz), 1), "n": int(o.n), "model_hiz": round(float(v_tah), 1)}
        sonuc.append({"guzergah": f"{bas} → {bit}", "saat": int(o.saat_d), "olcum_hiz": float(o.hiz), "tahmin_hiz": float(v_tah),
                      "tahmin_yogunluk": float((yh * w).sum() / w.sum()), "olcum_n": int(o.n), "olcum_km": round(float(o.km), 2),
                      "yol_km": round(dist[b] / 1000, 2), "yaklasik_uc": bas in YAKLASIK or bit in YAKLASIK})
S = pd.DataFrame(sonuc); print(S.round(2).to_string())
def ozet(d):
    return {"n": len(d), "pearson": float(d.olcum_hiz.corr(d.tahmin_hiz)), "spearman": float(d.olcum_hiz.rank().corr(d.tahmin_hiz.rank())),
            "MAE_kmsa": float((d.olcum_hiz - d.tahmin_hiz).abs().mean()), "yanlilik_kmsa": float((d.tahmin_hiz - d.olcum_hiz).mean()),
            "yogunluk_hiz_spearman": float(d.olcum_hiz.rank().corr((-d.tahmin_yogunluk).rank()))}
R = {"hepsi": ozet(S), "uclari_kesin": ozet(S[~S.yaklasik_uc]), "satirlar": sonuc}
print(json.dumps({k: v for k, v in R.items() if k != "satirlar"}, ensure_ascii=False, indent=1))
(K / "web/veri/izmir_olcum.json").write_text(json.dumps({"kaynak": "İzmir Büyükşehir Belediyesi Açık Veri, Ana Arterler Günlük Hız ve Süre Verileri (İzmir Açık Veri Lisansı)",
    "donem": f"{O.tarih.min():%Y-%m} – {O.tarih.max():%Y-%m}, iş günleri, medyan", "guzergah": harita}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(K / "model/izmir_sinama.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
