# EVREN üzerinde CNN–LSTM ile dudak okuma

Araştırma tarihi: 8 Kasım 2026. Proje, sesi kullanılmayan kısa bir videoda söylenen tek İngilizce kelimeyi tanıyacak. Aynı kare CNN’iyle iki yöntem karşılaştırılacak: kare özelliklerinin ortalamasını alan CNN ve kare sırasını LSTM ile işleyen CNN–LSTM.

## 1. Hangi EVREN özelliği kullanılacak?

| Özellik | Doğrulanan işlev | Projedeki karşılığı |
| --- | --- | --- |
| Eğitim | Bir veri seti sürümünü seçip katalogdaki mimariler ve görevlerle eğitim başlatır. `Özel` seçeneği hiperparametreler içindir. | Eğitim formunda kendi PyTorch kodunu veya CNN–LSTM mimarisini çalıştırmak için bir alan belgelenmiyor. |
| YZ Çalışma Alanı → Notebook | Python hücreleri, `.ipynb` içe aktarma, CPU/GPU çalışma ortamı, Stüdyo dosyaları ve projeye bağlı veri setlerini okuma. | Özgün CNN–LSTM eğitiminin EVREN’deki yolu. |
| GPU Rezervasyon | Yönetilen eğitim işleri için kapasite ayırır. | SSH, sunucu hesabı veya Notebook erişimi sağlamaz. |
| SDK ve çıkarım API’leri | Belgelenen görüntü yükleme, desteklenen model ağırlıklarını indirme ve çıkarım işlevleri. | Genel amaçlı bir PyTorch eğitim ortamının yerine geçmez. |

[EVREN ana sayfası](https://evren.ssyz.org.tr/), 29 Ekim duyurusunda YZ Çalışma Alanı için EVREN Kaşifi erken erişimini duyuruyor; duyurudaki son tarih **30 Kasım 2026, 23.59**. [Yayımlanan arayüz kodu](https://evren.ssyz.org.tr/assets/index-KoAEYx1A.js) Notebook rotalarını yönetici veya Kaşif seçimi onaylanmış hesaplara açıyor. Bu, arayüzdeki erişim koşuludur; bu projedeki hesabın yetkisi test edilmedi. Normal hesapla giriş yapılabilmesi, Notebook ve GPU erişimi olduğu anlamına gelmez. [Eğitim formu](https://evren.ssyz.org.tr/assets/TrainingJobList-CPHbWR-X.js), [Notebook listesi](https://evren.ssyz.org.tr/assets/NotebookListPage-DiAmsJ6_.js), [EVREN SDK](https://pypi.org/project/evren-sdk/).

## 2. GRID verisini bilgisayarda hazırlama

1. **İlk kontrol:** Sheffield’ın [hazır örnek videosunu ve hizalamasını](https://spandh.dcs.shef.ac.uk/gridcorpus/#examples) kullan. Tek bir kelimeyi çıkar ve ağız kırpımını birkaç ardışık karede kontrol et. Bunun için GPU veya tam arşiv gerekmiyor.
2. **Pilot veri:** [GRID Zenodo kaydından](https://zenodo.org/records/3625687) gerekli konuşmacı ZIP’lerini ve `alignments.zip` dosyasını al. `s1.zip` 423,5 MB, `alignments.zip` 20,1 MB. Ses arşivini alma. Arşiv yapısında `s1/bbaf2n.mpg` ile `alignments/s1/bbaf2n.align` eşleşiyor. Konuşmacı numarası ve dosya gövdesini anahtar olarak kullan. Eksik ve yinelenen eşleşmeleri say. Konuşmacı 21’in videosu yok.
3. **Kelime aralığı:** `.align` dosyasındaki `sil` satırlarını atla. [Sheffield’ın örnek hizalamasında](https://spandh.dcs.shef.ac.uk/gridcorpus/examples/swwp2s.align) `19250 27250 white` aralığı, 25 kHz ölçeğinde 0,77–1,09 saniyedir. GRID videosu 25 fps olarak belgelenmiş olsa da okunan dosyanın FPS’ini ve ilk karenin zamanını doğrula. Kareleri `başlangıç ≤ kare zamanı < bitiş` koşuluyla seç; genel HTK zaman birimini varsayma. [GRID corpus](https://spandh.dcs.shef.ac.uk/gridcorpus/), [LipNet veri tanımı](https://arxiv.org/html/1611.01599).
4. **Ağız dizisi:** Yüz işaretlerinden ağız bölgesini bul, kırpmayı kareler arasında tutarlı tut, griye çevir ve örneğin 64×96 piksele ölçekle. İlk pilot için kelime aralığından zaman sırasını koruyan 16 kare örnekle. 16’dan kısa örneklerde geçerli kare sayısını sakla ve dolguyu modelde maskele. Kırpma hatalarını konuşmacı ve sınıf bazında kaydet. Başta, ortada ve sonda ağız bölgesini elle kontrol et.
5. **Sözlük:** GRID, harf adları hariç **26 söylenen kelime** içeriyor: 4 komut, 4 renk, 4 edat, 10 sayı kelimesi ve 4 zarf. “Around 30 English words” için 26 kelime uygun GRID kapsamıdır. Tam 30 **sınıf** gerekirse dört söylenen harf adı eklenebilir; bu durumda kapsam 26 kelime ve 4 harf adıdır. Sınıf sırasını `vocab.json` içinde sabitle. [GRID dilbilgisi](https://spandh.dcs.shef.ac.uk/gridcorpus/).
6. **Bölme:** Konuşmacıları eğitim, doğrulama ve test kümelerine önceden ayır. Bir kişinin farklı klipleri tek bölümde kalmalı. Tek konuşmacı kırpma kontrolüne yeter; örneğin 6 konuşmacıyı 4/1/1 ayırmak uçtan uca deneme içindir. Nihai deney daha çok konuşmacıyla yapılır. 33 video konuşmacısı kullanılırsa 23/5/5 başlangıç dağılımıdır; her bölümde sınıf kapsamı ve sayısı kontrol edilir. Normalizasyon istatistiklerini yalnız eğitimden çıkar. Veri artırmayı yalnız eğitimde ve bir klibin karelerine tutarlı uygula.

Yerel paket sözleşmesi:

| Dosya | İçerik |
| --- | --- |
| `manifest.csv` | `sample_id,speaker_id,utterance_id,label,label_id,split,start_tick,end_tick,num_frames,relative_path` |
| `vocab.json`, `splits.json` | Sabit sınıf sırası ve konuşmacı bölmeleri |
| `clips/` veya `shards/` | Sesi olmayan ağız videoları veya `uint8` gri kare dizileri |
| `DATA_SOURCE.md` | GRID künyesi, DOI `10.5281/zenodo.3625687`, lisans ve yapılan kırpma/örnekleme işlemleri |

300 klip × 16 × 64 × 96 × 1 bayt yaklaşık **29,5 MB ham piksel verisi** eder. Bu, dosya arşivi ya da MP4 boyutu değildir. Küçük yerel paketle gerçek boyutu ve kod çözme süresini ölç. GRID’in [kayıt metaverisi](https://zenodo.org/api/records/3625687) bu sürümü [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) olarak bildiriyor; atfı ve değişiklik notunu koru. Videoları ve kırpımları özel tut; ağız bölgesini kırpmak tek başına anonimleştirme sayılmaz.

## 3. EVREN’e veri ve kod aktarımı

Belgelenen yükleme ve Notebook veri bağlantısını birleştiren aşağıdaki akış, hesap erişimi açıldığında küçük örnekle doğrulanacak. Tam veri seti için bu kontrol önce yapılır.

1. `Projeler → Yeni Proje` ile projeyi aç. `Veri Setleri → Yeni Veri Seti` bölümünde Görsel türünde, görünürlüğü **Özel (Private)** olan veri setini oluştur. Proje ve veri setinin üye erişimini kontrol et. `Yükle` ile yerelde hazırlanan **birkaç sessiz `.mp4` ağız klibini** yükle. Dosya adını sabit `sample_id` ile eşleştir. [Veri seti kılavuzu](https://evren.ssyz.org.tr/assets/UserGuidePage-DztteajX.js), MP4/AVI/MOV/WEBM/MKV için **dosya başına 500 MB** sınırı listeliyor. GRID’in kaynak `.mpg` biçimi listede yok.
2. Projenin **Veri Setleri** bölümünde bu veri setini bağla. Notebook’u aynı projeyle ilişkilendir. [Notebook dosya arayüzünde](https://evren.ssyz.org.tr/assets/Workbench-BpWylMoz.js) proje verisi `/evren/datasets/<slug>` altında salt okunur olarak gösteriliyor. Notebook’ta dizini listele, yüklenen bir klibi aç, kaç kare okunduğunu ve `sample_id` eşleşmesini doğrula. Arayüz açıklaması tek başına veri setinin bu hesapta bağlandığını ya da kaynak dosya adlarının aynen kalacağını doğrulamaz. Notebook’un gördüğü ad ile manifest arasında tekil eşleme şart.
3. Küçük pilotun `manifest.csv`, sözlük ve bölme bilgisini Notebook kodunda veya düzenlenebilir bir Stüdyo metin dosyasında taşı. Eğitim kodunu yerelde bir `.ipynb` içine paketle ve Notebook içe aktarma işlevini kullan. Daha sonra aynı kodu yerel depoda sürümle. Çalışma ortamının internet erişimini, özel GitHub’dan klonlamayı veya `pip install` yapabilmeyi varsayma.
4. **Eğitimde okuma biçimi:** MP4 aktarımı çalışırsa pilotu Notebook’ta bir kez çöz ve oturumun yazılabilir alanında kare dizilerine dönüştür. Her epoch’ta yeniden video çözme. Video Notebook’ta açılamazsa birkaç sıralı JPEG kareyle aynı bağlantı test edilebilir; manifest, `sample_id` ve kare indeksine göre diziyi kurar. Hesapta genel ikili dosya aktarımı ayrıca doğrulanırsa doğrudan hazırlanmış `.npz` parçalarını kullanmak daha az işlem gerektirir. Yayımlanan Stüdyo arayüzünde dosya düzenleme ve indirme görünse de genel `.npz`/ZIP yükleme yolu doğrulanmadı.
5. **Deney girdisini sabitle:** Notebook’un gerçekten okuduğu dosya listesini, etiket manifestini ve veri seti kimliğini kaydet. Sürüm seçimi sunuluyorsa dondurulmuş sürümü seç. Sunulmuyorsa iki modelin de aynı dosya içeriğini kullandığını manifest ve dosya özetleriyle doğrula.

**İki yükleme sınırı farklı:** `İçe Aktar` işlevinde belgelenen **30 GB ZIP**, veri kataloğuna içe aktarma sınırıdır; Notebook dosya sınırı değildir. Bu içe aktarma YOLO, COCO, VOC ve sınıf klasörleri gibi tanıdığı yapılar içindir. GRID’in `.align` dosyası, özel `manifest.csv` ve `.npz` arşivi kendiliğinden kelime dizilerine dönüşmez. [EVREN kılavuzu](https://evren.ssyz.org.tr/assets/UserGuidePage-DztteajX.js).

## 4. Notebook’ta eğitim ve doğrulama

1. **CPU ön kontrolü:** `Runtime bağla` üzerinden erişilebilen çalışma ortamını aç. Bir örneği yükle ve tensörün `[B, T, 1, H, W]` boyutunu, kare sırasını ve etiketi doğrula. `torch`, NumPy ve seçilen video okuyucunun sürümünü kaydet. Bir ileri geçiş ve bir kayıp hesabı yap.
2. **GPU ön kontrolü:** Uygunsa **tek H200** seç. `torch.cuda.is_available()` ve `torch.cuda.get_device_name(0)` yanında GPU’da gerçek bir tensör işlemi çalıştır. Beta arayüzünde CPU veya 1–8 GPU seçimi görülüyor; hesaba sunulan seçenekler, süre, kota ve ücret çalışma ortamında doğrulanır. [Notebook editörü](https://evren.ssyz.org.tr/assets/NotebookEditorPage-Bha1pPN4.js), [altyapı](https://evren.ssyz.org.tr/infrastructure/).
3. **Karşılaştırma:** Kare CNN’i `[B, T, D]` özellik dizisi üretsin. CNN temel modeli geçerli karelerin ortalamasından; CNN–LSTM son geçerli LSTM çıktısından sınıf skorlarını üretsin. Dolguyu ortalamada maskeyle, LSTM’de uzunluklar ile dışarıda bırak. İki deneyde aynı veri bölmesi, giriş biçimi ve CNN yapısını kullan. [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html), [değişken uzunluklu diziler](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html), [kelime düzeyinde CNN–LSTM örneği](https://arxiv.org/abs/1703.04105).
4. **Küçük deneme:** Bir mini batch üzerinde kaybın düştüğünü doğrula. Sonra çok konuşmacılı küçük pilotta bir epoch çalıştır; doğrulama metriği ve bir checkpoint üret. Bu aşama veri, GPU ve dosya akışını doğrular, nihai performansı ölçmez.
5. **Nihai eğitim:** İki modeli aynı bölmede eğit. Başlangıç ayarı olarak `CrossEntropyLoss`, AdamW, öğrenme hızı `3e-4`, batch 16 veya 32 denenebilir; pilotun bellek ve süre ölçümüyle ayarla. Doğrulama makro F1 ile checkpoint seç. Ayrılmış testte doğruluk, makro F1, sınıf başına örnek sayısı ve karışıklık matrisini raporla. Testi ayar seçmek için kullanma.

[EVREN fiyatlandırma](https://evren.ssyz.org.tr/pricing/) sayfası yönetilen işler için kredi hesabı gösteriyor; örneğin hesaplayıcıda 1 H200 için 10 CR/saat görüntüleniyor. Bu örnek Notebook fiyatı değildir. [Ana sayfadaki](https://evren.ssyz.org.tr/) LLM/çıkarım kampanyası da Notebook eğitiminin ücretsiz olduğu anlamına gelmez. Hesap kotası, aktif GPU süresi ve boşta kalma kuralları, kuyruk, kalıcı disk sınırı ve kredi kesintisi bu araştırmada hesap içinden doğrulanmadı.

## 5. Çıktıları saklama ve geri alma

- Stüdyo’nun yazılabilir alanına `best.pt`, `last.pt`, `metrics.csv`, karışıklık matrisi, `config.json`, `vocab.json` ve `splits.json` kaydet. `last.pt` içine devam için model ve optimizer durumunu, epoch numarasını ve kullanılmışsa scheduler/AMP durumunu yaz. [PyTorch checkpoint kılavuzu](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).
- Deney kaydına Git sürümünü, rastgelelik tohumunu, veri manifesti özetini, Torch/CUDA sürümlerini, GPU türünü, çalışma süresini ve hesapta görülen kredi kullanımını ekle. Aynı bölmelerle iki modeli yeniden karşılaştırmaya yetecek bilgiyi sakla.
- Stüdyo’dan ağırlık ve raporları indir. Oturumu bitirmeden önce bilgisayarda `best.pt` dosyasını CPU’da yükleyip ayrılmış bir klipten sınıf tahmini al. Kalıcılık ve saklama süresi hesapta doğrulanana kadar tek kopyayı EVREN’de bırakma. [Notebook dosya arayüzü](https://evren.ssyz.org.tr/assets/Workbench-BpWylMoz.js).

Notebook erişimi yoksa yerelde veri hazırlama, model ve CPU ön kontrolü yapılabilir. EVREN’in standart görüntü sınıflandırmasında sıralı karelerden bir mozaik kullanmak ayrı bir görüntü temeli deneyi olur; CNN–LSTM eğitimi olarak raporlanamaz. Böyle bir karşılaştırmada hazır sihirbazın konuşmacı bazında hazırlanmış bölmeleri koruduğu ayrıca kontrol edilmelidir.

İlk uçtan uca başarı ölçütü: bir GRID klibi yerelde doğru kesildi; özel proje üzerinden Notebook’ta aynı örnek okunabildi; çok konuşmacılı küçük pilot tek GPU’da bir epoch tamamladı; checkpoint indirildi ve yerelde aynı sözlükle tahmin üretti. Bu belge araştırma ve uygulama planıdır; hesap erişimi, veri yükleme, GPU tahsisi, ücretlendirme ve eğitim çalıştırması yapılmadı.
