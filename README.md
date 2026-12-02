# Trafik Nabzı

Türkiye'nin 81 ilinde trafiği saat saat gösteren açık bir harita. İstanbul'da İBB ölçümü: tipik gün, canlı şehir indeksiyle "şimdi" tahmini,
son 30 günün kaza, arıza ve yol çalışması kayıtları ve 2024'ten bu yana kaza kara noktaları. Diğer 80 ilde açık veriyle eğitilmiş bir modelin
tahmini (ölçüm değil; sınama sonuçları aşağıda).

- Harita: https://huggingface.co/spaces/mvdelibas/trafik-nabzi
- Veri seti: https://huggingface.co/datasets/mvdelibas/tr-ibb-trafik-saatlik
- Canlı indeks besleyicisi: https://github.com/mveyseldelibas/ibb-trafik-indeks
- Aynı veri 3B şehir görünümünde: https://huggingface.co/spaces/mvdelibas/turkiye-3b-sehir-demo

![24 saat](https://huggingface.co/spaces/mvdelibas/trafik-nabzi/resolve/main/trafik-nabzi-24-saat.gif)

## Ne gösteriyor, ne göstermiyor

| Katman | Kaynak | Ne olduğu |
|---|---|---|
| Tipik gün (hafta içi, cumartesi, pazar × 24 saat) | İBB Saatlik Trafik Yoğunluk Veri Seti, Eki–Kas 2024 ve Oca 2025, bayramlar hariç | **Ölçüm.** Geohash-6 hücresi (~1,2 × 0,6 km) başına medyan hız. Hücredeki bütün ana yollar aynı rengi alır. |
| Yoğunluk | aynı | 1 − hız / serbest akış hızı (hücrenin 90. yüzdelik hızı). Hücrenin kendine göre ölçüdür. |
| Şimdi | İBB Trafik İndeks Değeri (canlı, şehir geneli) | **Tahmin.** Tipik gün, canlı indeksin o saatin tipiğine oranıyla ölçeklenir. Yerel bir kaza ya da kapama buna yansımaz. |
| Olaylar | İBB UYM Trafik Duyuruları | Son 30 günün kaza, arıza, yol çalışması, kapama kayıtları; konum duyurudaki noktadır. İBB ayda bir günceller. |
| Kara noktalar | aynı, 2024'ten bu yana kazalar | ~150 m (geohash-7) içinde en az 8 kaza bildirimi. **Sayımdır, risk oranı değil:** trafiği yoğun yolda daha çok kaza bildirilir. |

Saatlik yoğunluk verisi İBB'de Ocak 2025'ten sonra güncellenmedi; bu yüzden tipik gün o döneme aittir.

## Türkiye geneli model

İstanbul dışında açık trafik ölçümü yok. Diğer 80 il için renkler, İstanbul'un ölçülen hücreleriyle eğitilmiş bir modelden gelir
(`kod/turkiye/`). Haritada bu illerde "model tahmini, ölçüm değil" yazar.

- **Girdi (yalnız açık veri):** hücredeki OSM yol uzunlukları (otoyol/ana arter, birincil, ikincil, üçüncül, bağlantı), şerit, hız sınırı,
  tek yön payı, kavşak sayısı; çevredeki bina sayısı, toplam kat, tüm yol ve ana yol uzunluğu (≈1, 3, 7, 14 km pencerelerde);
  ildeki yoğunluk tepesine uzaklık. Bina verisi: Türkiye 3B şehir karoları (Microsoft ML bina tabanları + OSM; kat sayıları çoğunlukla tahmin).
  İl düzeyi sabitler (nüfus vb.) bilerek yok: tek şehirde eğitilen model bunları öğrenemez.
- **Hedef:** hücre × gün türü × saat için yoğunluk (1 − hız / serbest hız) ve medyan hız. Araç sayısı hücrenin en yoğun saatinin
  %25'inden azsa yoğunluk 0 sayılır: gece az araçla ölçülen düşük hız (araç türü karışımı) sıkışıklık değildir.
- **Model:** HistGradientBoosting (scikit-learn).

**Sınama.**

| Sınama | Yoğunluk MAE / R² | Hız MAE (km/sa) / R² |
|---|---|---|
| Kıyas: her saatin İstanbul ortalaması | 0,083 / 0,28 | 21,8 / 0,02 |
| İstanbul, görülmemiş ~39 × 20 km bloklar (geohash-4), yalnız yol öznitelikleri | 0,068 / 0,43 | 11,7 / 0,62 |
| İstanbul, görülmemiş ~39 × 20 km bloklar, bütün öznitelikler | **0,062 / 0,53** | **9,8 / 0,73** |
| İstanbul, görülmemiş ~5 × 5 km bloklar (geohash-5) | 0,057 / 0,59 | 8,8 / 0,76 |
| **İzmir**, 4 ana cadde × 2 yön, iş günü 08:15 / 09:15 / 19:05 (12 ölçüm, 2023–2026 medyanı) | — | MAE 11,9, yanlılık +11,8, Spearman 0,14 |

İzmir ölçümü: İzmir Büyükşehir Belediyesi Açık Veri, "Ana Arterler Günlük Hız ve Süre Verileri" (İzmir Açık Veri Lisansı).
Güzergâh uç noktaları OSM'den; ikisi yaklaşık (Nilüfer ve Gaziemir kavşakları adıyla bulunamadı). Ayrıntı: `model/sinama.json`, `model/izmir_sinama.json`.
Bu 8 güzergâh haritada ayrı bir katman olarak da var (mavi kesik çizgi): tıklayınca ölçülen hız ile model tahmini yan yana görünür.

Saat saat bakınca model İstanbul'da dengeli: görmediği bloklarda her saatin ortalama yoğunluğunu tutturuyor (hafta içi 18:00 ölçüm 0,249, model 0,243;
23:00 ölçüm 0,071, model 0,073). Gece saatlerinde bütün illerin yeşil görünmesi bu yüzden beklenen bir şey: İstanbul ölçümünde de 23:00'te yolların %80'i "akıcı".
Model en uç sıkışıklığı ise bastırıyor: İstanbul ölçümünde hafta içi 18:00'de hücrelerin ~%20'si "çok yoğun/tıkalı", görmediği bloklardaki model tahmininde ~%8.
Tahmin dağılımını ölçüme eşlemek kırmızıları geri getiriyor ama ayrık blok sınamasında yoğunluk R²'sini 0,53'ten 0,28'e düşürdüğü için yapılmadı.

Okuma: İstanbul içinde, görmediği bölgelerde bile ana örüntüyü (merkez/çevre, saat eğrisi, hız düzeyi) iyi yakalıyor.
İzmir'de ise güzergâhları sıralayamadı ve hızı yüksek tahmin etti; ölçüm türü de farklı (İzmir'de uçtan uca seyahat hızı, ışıklar dahil;
İBB'de hücredeki araçların ortalama hızı). Bu yüzden diğer illerdeki renkler göreli bir fikir verir; tek bir caddenin gerçek durumu için kullanılmamalı.
Başka illerden açık ölçüm çıktıkça (belediyelerin açık veri portalları) model onlarla sınanacak.

## Neden canlı indeks ayrı bir depoda

İBB'nin veri servisleri (api, data, uym.ibb.gov.tr) tarayıcıya CORS izni vermiyor ve yurt dışındaki bulut sunucularından gelen
bağlantıları düşürüyor (GitHub Actions'tan denendi: zaman aşımı; aynı ağdaki www.ibb.istanbul ise açık). Bu yüzden indeks, Türkiye'deki
bir bilgisayardan saatte bir okunup [ibb-trafik-indeks](https://github.com/mveyseldelibas/ibb-trafik-indeks) deposuna yazılıyor; sayfa oradan okuyor.
O bilgisayar kapalıyken "Şimdi" seçeneği şu anki saatin tipik gününü gösterir.

## Klasörler

İl başına harita dosyaları (`web/veri/il/`, ~97 MB) ve eğitilmiş model dosyaları bu depoda yok; Space'te duruyor
(https://huggingface.co/spaces/mvdelibas/trafik-nabzi/tree/main/veri/il). Aşağıdaki betiklerle yeniden üretilebilir.

- `web/`: statik sayfa (haritayı kaydırınca görünen iller kendiliğinden yüklenir) (MapLibre GL, OpenFreeMap altlığı) ve `web/veri/` dosyaları. Herhangi bir statik sunucuyla açılır: `python -m http.server -d web`
- `kod/hazirla_saatlik.py`: İBB saatlik CSV'lerinden gün türü × saat özeti
- `kod/olay_hazirla.py`: UYM duyurularından olaylar, kara noktalar ve tipik indeks
- `kod/web_veri.py`: İstanbul olay ve indeks dosyaları; `TN_KAYNAK` ortam değişkeni girdi kökünü gösterir
- `kod/turkiye/`: `oznitelik.py` (81 il hücre öznitelikleri) → `egit.py` (model + İstanbul sınaması) → `izmir_sina.py` (dış sınama ve `web/veri/izmir_olcum.json`) → `tahmin.py` (il dosyaları) → `g4_dizin.py` (kaydırınca il yükleme dizini, `web/veri/g4.json`) → `ozet_yaz.py`

## Kaynaklar ve lisans

Veri © İstanbul Büyükşehir Belediyesi, [İBB Açık Veri Portalı](https://data.ibb.gov.tr), [İBB Açık Veri Lisansı](https://data.ibb.gov.tr/license) (atıf şart).
Yollar © OpenStreetMap katkıcıları (ODbL). Altlık harita: [OpenFreeMap](https://openfreemap.org) (OpenMapTiles, OSM). Kod MIT lisanslı.
Bu proje İBB ile bağlantılı değildir. Resmi canlı trafik haritası: https://uym.ibb.gov.tr/yharita6/

## English

**Trafik Nabzı** ("traffic pulse") is an open map of Istanbul traffic by hour, built from the Istanbul Metropolitan Municipality's open data:
a typical weekday/Saturday/Sunday by hour (measured median speeds per ~1.2 × 0.6 km geohash cell, Oct–Nov 2024 and Jan 2025, drawn on major
OSM roads), a "now" estimate that scales the typical day by IBB's live city-wide traffic index, traffic incident reports from the last 30 days,
and accident hotspots since 2024 (report counts within ~150 m, not risk rates). Every road in a cell gets the same value; the "now" view is
an estimate, not a measurement. IBB's data services do not send CORS headers and drop connections from cloud servers abroad, so the live
index is fetched hourly from a machine in Turkey and published in a separate repository. Data © IBB Open Data Portal, IBB Open Data License;
roads © OpenStreetMap contributors (ODbL). Code: MIT. Not affiliated with IBB.
