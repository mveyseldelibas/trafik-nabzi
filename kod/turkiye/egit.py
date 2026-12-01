"""İstanbul ölçümleriyle hücre × gün türü × saat trafik modeli; mekânsal ayrık sınama.

Hedefler: yoğunluk (1 − hız / serbest hız, 0-1) ve medyan hız (km/sa), İBB Saatlik Trafik Yoğunluk özetinden.
Girdi: oznitelik.py çıktısı (yalnız açık veri) + gün türü + saat. Model: HistGradientBoosting.
Sınama: GroupKFold, gruplar geohash-4 (~39 × 20 km) ve geohash-5 (~5 × 5 km) blokları: model test bloğunu hiç görmez.
Karşılaştırma: (a) her dilimin İstanbul ortalaması, (b) yalnız yol öznitelikleri. Çıktı: model/*.joblib, model/sinama.json"""
import json, os, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

K = Path(__file__).resolve().parents[2]
EK = Path(os.environ.get("TN_KAYNAK", "."))
MD = K / "model"; MD.mkdir(exist_ok=True)
X0 = pd.read_parquet(K / "veri/oznitelik/34_Istanbul.parquet")
T = pd.read_parquet(EK / "tr-ibb-trafik/veri/ibb_trafik_saatlik.parquet").rename(columns={"geohash": "gh"})
YOL = ["L_oto", "L_bir", "L_iki", "L_uc", "L_bag", "L_ana", "serit", "hiz_siniri", "tek_yon", "L_surus", "kavsak"]
YOG = [f"{a}_{b}" for a in ("bina", "kat", "yol", "anayol") for b in ("1", "3", "7", "15")] + ["kat_ort_7", "merkez_km"]
OZ = YOL + YOG
LOG = [c for c in OZ if c.startswith(("L_", "bina_", "kat_", "yol_", "anayol_", "kavsak"))]
LOG = [c for c in LOG if c != "kat_ort_7"]


def hazirla(X):
    X = X.copy()
    for c in LOG: X[c] = np.log1p(X[c].clip(lower=0))
    return X


# Düşük talep: araç sayısı hücrenin en yoğun dilimindekinin %25'inden azsa yoğunluk 0 sayılır. Gece az araçla ölçülen düşük hız
# (araç türü karışımı, ör. kamyon) sıkışıklık değildir; bunu yapmazsak model şehir dışında geceyi akşamdan yoğun öğreniyor.
TALEP = 0.25
T["talep"] = T.arac_ort / T.groupby("gh").arac_ort.transform("max")
T["yogunluk_ham"] = T.yogunluk; T.loc[T.talep < TALEP, "yogunluk"] = 0.0
print("talep eşiğiyle sıfırlanan dilim payı", round(float((T.talep < TALEP).mean()), 3))
D = T.merge(X0, on="gh", how="inner")
print("hedefli hücre", T.gh.nunique(), "| öznitelikli (ana yol geçen)", D.gh.nunique(), "| satır", len(D))
D = hazirla(D)
D["g4"] = D.gh.str[:4]; D["g5"] = D.gh.str[:5]


def model(): return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=48, min_samples_leaf=80, l2_regularization=1.0, random_state=7)


def sina(hedef, oz, grup):
    tah = np.zeros(len(D)); gk = GroupKFold(n_splits=5)
    for tr, te in gk.split(D, groups=D[grup]):
        m = model().fit(D.iloc[tr][oz + ["gun_turu", "saat"]], D.iloc[tr][hedef]); tah[te] = m.predict(D.iloc[te][oz + ["gun_turu", "saat"]])
    return tah


S = {}
for hedef in ("yogunluk", "hiz_medyan"):
    y = D[hedef].to_numpy()
    dilim_ort = D.groupby(["gun_turu", "saat"])[hedef].transform("mean").to_numpy()
    S[hedef] = {"dilim_ortalamasi": {"MAE": float(mean_absolute_error(y, dilim_ort)), "R2": float(r2_score(y, dilim_ort))}}
    for grup in ("g4", "g5"):
        for ad, oz in (("yalniz_yol", YOL), ("tum", OZ)):
            t = sina(hedef, oz, grup)
            if hedef == "yogunluk": t = np.clip(t, 0, 1)
            # hücre profili: hücrenin 72 dilimlik ortalaması ve saat eğrisi ayrı ayrı
            P = D.assign(t=t).groupby("gh").agg(y=(hedef, "mean"), t=("t", "mean"))
            S[hedef][f"{ad}_{grup}"] = {"MAE": float(mean_absolute_error(y, t)), "R2": float(r2_score(y, t)),
                                       "hucre_ort_R2": float(r2_score(P.y, P.t)), "hucre_ort_spearman": float(P.y.rank().corr(P.t.rank()))}
            if ad == "tum" and grup == "g4": D[f"tah_{hedef}"] = t
        print(hedef, json.dumps(S[hedef], ensure_ascii=False), flush=True)

# hata nerede büyük: merkeze uzaklık dilimleri (dış ilçeler küçük şehre en yakın örnek)
D["uzak"] = pd.cut(np.expm1(D.merkez_km) if "merkez_km" in LOG else D.merkez_km, [0, 10, 25, 45, 200])
S["yogunluk_uzaklik_g4"] = {str(k): {"n_hucre": int(g.gh.nunique()), "MAE": float(mean_absolute_error(g.yogunluk, g.tah_yogunluk)),
                                     "gercek_ort": float(g.yogunluk.mean()), "tahmin_ort": float(g.tah_yogunluk.mean())} for k, g in D.groupby("uzak", observed=True)}
print(json.dumps(S["yogunluk_uzaklik_g4"], ensure_ascii=False, indent=0))
for hedef in ("yogunluk", "hiz_medyan"):
    m = model().fit(D[OZ + ["gun_turu", "saat"]], D[hedef]); joblib.dump({"model": m, "oz": OZ, "log": LOG}, MD / f"{hedef}.joblib")
S["veri"] = {"hucre": int(D.gh.nunique()), "satir": len(D), "oznitelik": OZ, "talep_esigi": TALEP}
(MD / "sinama.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
print("model kaydedildi")
