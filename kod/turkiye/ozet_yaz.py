"""Sınama sonuçlarını sayfaya (web/veri/model.json) ve README'deki tabloya yazar."""
import json, re
from pathlib import Path

K = Path(__file__).resolve().parents[2]
S = json.loads((K / "model/sinama.json").read_text(encoding="utf-8")); I = json.loads((K / "model/izmir_sinama.json").read_text(encoding="utf-8"))
f = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
y, h, iz = S["yogunluk"], S["hiz_medyan"], I["hepsi"]
izmir_metin = (f"hızları ortalama {f(iz['yanlilik_kmsa'], 0)} km/sa yüksek tahmin etti ve güzergâhların sıralamasını tutturamadı "
               f"(Spearman {f(iz['spearman'])}, {iz['n']} ölçüm).")
(K / "web/veri/model.json").write_text(json.dumps({"r2y": f(y["tum_g4"]["R2"]), "r2h": f(h["tum_g4"]["R2"]), "izmir": izmir_metin,
    "ham": {"istanbul": {"yogunluk": y, "hiz": h}, "izmir": {k: v for k, v in I.items() if k != "satirlar"}}}, ensure_ascii=False), encoding="utf-8")
tablo = f"""| Sınama | Yoğunluk MAE / R² | Hız MAE (km/sa) / R² |
|---|---|---|
| Kıyas: her saatin İstanbul ortalaması | {f(y['dilim_ortalamasi']['MAE'], 3)} / {f(y['dilim_ortalamasi']['R2'])} | {f(h['dilim_ortalamasi']['MAE'], 1)} / {f(h['dilim_ortalamasi']['R2'])} |
| İstanbul, görülmemiş ~39 × 20 km bloklar (geohash-4), yalnız yol öznitelikleri | {f(y['yalniz_yol_g4']['MAE'], 3)} / {f(y['yalniz_yol_g4']['R2'])} | {f(h['yalniz_yol_g4']['MAE'], 1)} / {f(h['yalniz_yol_g4']['R2'])} |
| İstanbul, görülmemiş ~39 × 20 km bloklar, bütün öznitelikler | **{f(y['tum_g4']['MAE'], 3)} / {f(y['tum_g4']['R2'])}** | **{f(h['tum_g4']['MAE'], 1)} / {f(h['tum_g4']['R2'])}** |
| İstanbul, görülmemiş ~5 × 5 km bloklar (geohash-5) | {f(y['tum_g5']['MAE'], 3)} / {f(y['tum_g5']['R2'])} | {f(h['tum_g5']['MAE'], 1)} / {f(h['tum_g5']['R2'])} |
| **İzmir**, 4 ana cadde × 2 yön, iş günü 08:15 / 09:15 / 19:05 ({iz['n']} ölçüm, 2023–2026 medyanı) | — | MAE {f(iz['MAE_kmsa'], 1)}, yanlılık +{f(iz['yanlilik_kmsa'], 1)}, Spearman {f(iz['spearman'])} |

İzmir ölçümü: İzmir Büyükşehir Belediyesi Açık Veri, "Ana Arterler Günlük Hız ve Süre Verileri" (İzmir Açık Veri Lisansı).
Güzergâh uç noktaları OSM'den; ikisi yaklaşık (Nilüfer ve Gaziemir kavşakları adıyla bulunamadı). Ayrıntı: `model/sinama.json`, `model/izmir_sinama.json`."""
p = K / "README.md"; s = p.read_text(encoding="utf-8")
s = re.sub(r"TABLO_SINAMA|\| Sınama \| Yoğunluk MAE.*?`model/izmir_sinama.json`\.", lambda m: tablo, s, flags=re.S)
p.write_text(s, encoding="utf-8"); print(tablo)
