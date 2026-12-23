# Sıradaki Geliştirme Adımı: Görüntü İşleme Analiz & Görselleştirme Modülü

> **Proje Durum Notu:** Hiçbir ek veri indirmesi gerektirmeden çalışan temel teknik altyapı (`lipreading/` paketi, sızıntısız veri bölme, klasik görüntü işleme ön işleme/bozulma/onarma operatörleri, ortak CNN omurgalı `CNNBaseline` ve `CNNLSTM` modelleri, eğitim/değerlendirme/dayanıklılık motoru ve `main.py` CLI) tamamlandı. **Bir sonraki adımda doğrudan CENG471 ders müfredatına ve sınıf içi canlı sunuma odaklanan Görüntü İşleme Analiz & Görselleştirme Modülü kodlanacaktır.**

---

## 1. Modülün Amacı

CENG471 dönem projesi yönergesine (Bölüm 1, 5, 8 ve 10) uygun olarak projeyi yalnızca bir derin öğrenme sınıflandırma çalışması olmaktan çıkarıp, **düşük çözünürlüklü ağız videolarında görüntü işleme aşamalarının teorik etkisini, ara çıktılarını ve nicel kalite metriklerini (MSE, PSNR, SSIM, Histogram/CDF)** sergileyen kapsamlı bir analiz ve canlı sunum aracına dönüştürmek.

---

## 2. Kodlanacak Alt Bileşenler

Planlanan modül (`lipreading/analysis.py` ve `demo.py`), halihazırda `lipreading/transforms.py` içinde altyapısı kurulan operatörleri kullanarak şu 5 görsel ve sayısal çıktıyı üretecektir:

1. **Yoğunluk Dönüşümleri ve Histogram / CDF Analizi (Hafta 5–7):**
   - `s11` ağız kırpımlarındaki dar orta-gri histogram sıkışmasının ve konuşmacı içi aydınlatma farklarının (`f(x,y) = i(x,y) * r(x,y)`) gösterimi.
   - `raw`, `contrast_stretch`, `gamma`, `hist_eq` (Global HE) ve `clahe` (Adaptif Lokal HE) uygulandığında kare görünümü + **normalize histogram + birikimli dağılım (CDF)** grafiklerinin yan yana çizimi.
2. **İki Kare Arası Çıkarma ve Kenar Temsilleri (Hafta 4, 8–9):**
   - Ardışık kare farkı `|I_t - I_{t-1}|` ile statik yanak/ten dokusunun bastırılıp yalnızca hareketli dudak sınırlarının öne çıkarılması.
   - `Unsharp Masking` keskinleştirme ve `Sobel` gradyan büyüklüğü (`G_x`, `G_y`) ile yatay dudak konturu analizi.
3. **Geometrik Kayıt / Hizalama ve İnterpolasyon Karşılaştırması (Hafta 3–4):**
   - Konuşmacının başını hareket ettirdiği geniş kutulu videolarda (`w > 100 px`) sabit kutu kırpımı ile dudak köşesi noktalarına dayalı **2B Affine Hizalama (Registration)** karşılaştırması.
   - `Nearest`, `Bilinear`, `Bicubic` ve `Area` interpolasyon yöntemlerinin `64×96` dudak keskinliğine etkisi.
4. **Eşikleme ve Morfolojik Ağız Açıklığı Dalga Formu `A(t)` (Hafta 6, 11):**
   - Ağız içi karanlık boşluk / diş bölgesinin eşiklenmesi ve morfolojik `opening` / `closing` işlemleriyle gürültüden arındırılması.
   - Kelime telaffuzu boyunca zamana bağlı **ağız açıklık alanı eğrisi `A(t)`** grafiğinin çıkarılması (ör. *"blue"* vs. *"white"*).
5. **Bozulma & Uzamsal Filtreleme Onarım Panelleri + Canlı Sunum Demosu (Hafta 8–9 & Yönerge Bölüm 8, 10):**
   - Gauss ve Tuz-Biber (*Salt & Pepper*) gürültüsü, bulanıklık ve düşük kontrast altında doğrusal (`Gaussian 3×3`) ve doğrusal olmayan (`Median 3×3`, `Median 5×5`, `CLAHE`) filtrelerin **MSE / PSNR / SSIM** tabloları ve görsel karşılaştırma ızgaraları.
   - Sınıf içi sunumda girdi videoyu, tüm ara görüntü işleme katmanlarını ve `CNN Baseline` vs. `CNN–LSTM` kelime tahmin olasılıklarını tek ekranda gösteren canlı demo (`demo.py`).

---

## 3. Mevcut Altyapı ile Bağlantı Noktaları

- `lipreading/transforms.py`: Kontrast germe, Global HE, CLAHE, Gamma, Unsharp Masking, Sobel, Kare Farkı, Bozulma/Onarma filtreleri ve `MSE` / `PSNR` / `SSIM` fonksiyonları hazır.
- `lipreading/engine.py` (`evaluate_robustness_suite`): Eğitilmiş bir model üzerinde tüm bozulma + filtre kombinasyonlarının PSNR/SSIM ve Macro F1 sonuçlarını `robustness_results.csv` olarak üretmeye hazır.
- Sıradaki adımda bu fonksiyonların üzerine doğrudan **rapor figürü üretici betikler** ve **etkileşimli canlı sunum arayüzü** inşa edilecektir.
