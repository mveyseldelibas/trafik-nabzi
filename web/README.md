---
title: Trafik Nabzı
emoji: 🚦
colorFrom: green
colorTo: red
sdk: static
pinned: false
license: other
short_description: 81 ilde saat saat trafik; İstanbul ölçüm, diğerleri tahmin
---

Türkiye'nin 81 ilinde trafiği saat saat gösteren açık harita. **İstanbul'da ölçüm** (İBB açık verisi): tipik gün (~1 km hücre),
canlı şehir indeksiyle "şimdi" tahmini, son 30 günün kaza, arıza ve yol çalışması kayıtları, 2024'ten bu yana kaza kara noktaları
(sayım, risk oranı değil). **Diğer 80 ilde model tahmini, ölçüm değil:** İstanbul hücreleriyle eğitilmiş, yalnız açık veri (OSM yolları,
bina ve yol yoğunluğu) kullanan bir model. İstanbul'da görmediği bölgelerde hız R² 0,73; İzmir'in ölçülen 4 caddesinde hızı ~12 km/sa
yüksek tahmin etti ve caddeleri sıralayamadı. Sınama ayrıntısı GitHub'da.

![24 saat](trafik-nabzi-24-saat.gif)

Kod ve ayrıntılı açıklama: https://github.com/mveyseldelibas/trafik-nabzi · Veri: https://huggingface.co/datasets/mvdelibas/tr-ibb-trafik-saatlik

Veri © İBB Açık Veri Portalı (İBB Açık Veri Lisansı) · Sınama: İzmir Büyükşehir Belediyesi Açık Veri (İzmir Açık Veri Lisansı) · Binalar: Microsoft Global ML Building Footprints (ODbL) ve OSM · Yollar © OpenStreetMap katkıcıları (ODbL) · Altlık: OpenFreeMap · Kod MIT. İBB ile bağlantılı değildir.

**English:** Open map of traffic by hour for all 81 provinces of Turkey. Istanbul is measured (IBB open data: typical day per ~1 km cell,
a "now" estimate scaled by the live city index, incident reports, accident hotspots). The other 80 provinces show a model estimate trained on
Istanbul with open features only; it overestimated speeds by ~12 km/h on four measured İzmir arterials, so treat those colours as rough.
