"""Kaydırınca il yükleme için dizin: geohash-4 karesi (~39 × 20 km) → o karede en çok hücresi olan il. Çıktı: web/veri/g4.json"""
import json
from collections import Counter
from pathlib import Path

K = Path(__file__).resolve().parents[2]; W = K / "web/veri"
iller = sorted(json.loads((W / "iller.json").read_text(encoding="utf-8")))
say = {}
for i, il in enumerate(iller):
    for g, n in Counter(h[:4] for h in json.loads((W / "il" / il / "hucre.json").read_text(encoding="utf-8"))["gh"]).items():
        if n > say.get(g, (0, -1))[0]: say[g] = (n, i)
(W / "g4.json").write_text(json.dumps({"iller": iller, "g4": {g: i for g, (n, i) in sorted(say.items())}}, separators=(",", ":")), encoding="utf-8")
print(len(say), "kare,", (W / "g4.json").stat().st_size // 1024, "KB")
