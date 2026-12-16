# MF Kampanya Planlama Sistemi - Kullanım

## Kurulum (bir kez)
```
pip install pandas numpy xgboost scipy openpyxl streamlit
```

## Klasör yapısı
```
proje/
  ham_veri/                  <- depo-cikislari-YYYY-MM, depo-stoklari-YYYY-MM, kampanya-baremleri dosyaları (alt klasör olabilir)
  ayarlar.py                 <- bölge, klasörler (tek ayar dosyası)
  tatiller.csv               <- dini bayramlar (her yeni yıl için satır ekleyin)
  01_kampanya_takvimi.py ... 05_tahmin_tablosu.py, ozellikler.py
  06_optimizasyon.py         <- kampanya plani (aday secimli MILP, ucretsiz SciPy/HiGHS cozucu)
  06b_ekip_modeli_girdisi.py <- ekibin Gurobi MILP'i icin girdi JSON'u
  guncelle.py                <- tek komutla güncelleme
  app.py                     <- arayüz
  cikti/                     <- bütün çıktılar (otomatik oluşur)
```

## Günlük kullanım: arayüz
```
streamlit run app.py
```
Tarayıcıda açılır.
- **İlaç sorgula:** ay, ilaç ve senaryo seçin, sonra "Tahmin et"e basın. Her ilaç için en iyi kampanya seçeneklerini (barem listesi, başlangıç günü, süre, ay toplamı, net ek satış, ek MF) ve hafta hafta satış grafiğini gösterir.
- **Kampanya planı (optimizasyon):** Ay, Cmax, süre aralığı, MF bütçesi, MF maliyeti (λ) ve stok kısıtını seçin, "Planı oluştur"a basın. Kısıtlara uyan ve toplam net ek satışı en büyük planı verir: hangi ilaç, hangi gün başlar, kaç gün sürer, hangi barem listesiyle. Gün gün aktif kampanya grafiği ve haftalık plan da gösterilir. Altındaki bölümden ekibin Gurobi modeli için girdi JSON'u indirilebilir.
- **Aday kampanyalar (LP girdisi):** Tüm ürünler için aday kampanya tablosunu ve ürün özetini (N_i, S_i) üretip indirir.
- **Analizler:** Model testi, mevsimsellik/kanibalizasyon ve veri kalite raporları.

## Yeni veri gelince
1. Yeni ayların dosyalarını `ham_veri/` klasörüne koyun. Kampanya barem dosyası güncellendiyse onu da.
2. Arayüzde **"Veriyi güncelle"** butonuna basın. Ya da terminalde `python guncelle.py` çalıştırın.

Sistem bundan sonrasını kendisi yapar:
- Sadece yeni dosyaları okur.
- Analizleri ve modeli yeniler.
- Yeni model eskisinden kötüyse eskisini korur.
- `cikti/dogruluk_gecmisi_istanbul.csv` dosyasına bir satır ekler.

Veri 2 yılı geçince sistem iki şeyi kendiliğinden dener ve testte faydalıysa kullanır:
- **İlaç bazında mevsimsellik:** örneğin grip ilacı kışın daha çok satar.
- **Muadil ilaçlar arası kanibalizasyon:** 03'te anlamlı bir çift bulunursa.

## Terminalden (isteğe bağlı)
```
python 05_tahmin_tablosu.py --ay 2026-03 --ilac biktarvy lampit
python 05_tahmin_tablosu.py --ay 2027-07 --ilac biktarvy --senaryo trend --elle "BİKTARVY=1.1"
python 05_tahmin_tablosu.py --ay 2026-03                      # tüm ürünler: LP tablosu
python 06_optimizasyon.py --ay 2026-03 --cmax 3 --mf-butce 5000 --lambda-mf 0.5
python 06_optimizasyon.py --ay 2026-03 --cmax 2 --stok-kisiti --ilac biktarvy lampit gazyva
python 06b_ekip_modeli_girdisi.py --ay 2026-03 --ilac biktarvy gazyva --cmax 2 --lmin 2 --lmax 5
```

## Optimizasyon modeli (06)
Aday c = (ürün, geçmişte kullanılmış barem listesi, başlangıç günü, süre). Bunları ML (05) önceden hesaplar: kampanyalı ve kampanyasız satış, kampanya sonrası kayıp, MF.
- Karar: z_c ∈ {0,1}.
- Amaç: max Σ z_c (net ek satış_c − λ · ek MF_c).
- Kısıtlar:
  - her ürüne en fazla 1 kampanya,
  - her gün aktif kampanya ≤ Cmax,
  - Σ ek MF ≤ B (isteğe bağlı),
  - stok (isteğe bağlı): ek ihtiyaç ≤ son stok, ya da ekip kuralı N(1+mf) + ek ≤ S,
  - süre Lmin–Lmax, hafta sonu / tatil / arife / ayın son iş günü başlamaz, kampanya tek blok (bu üçü adayların tanımında).

Ekibin Gurobi modelindeki kurallar korunmuştur. Farkları: karar birimi barem değil barem listesidir; amaç toplam değil net ek satıştır (çift sayım yok); kampanya sonrası düşüş ve MF maliyeti hesaba katılır.

## Sonuçları okurken
- **Kampanyasız satış ve aralık:** Ürünün testteki hatasından hesaplanır. Ay uzaklaştıkça aralık genişler.
- **Kampanya önerileri:** Sadece geçmişte kullanılmış barem listeleri ve markanın geçmişte kullandığı süreler denenir.
- **Kampanya etkisi üst sınırı:** Bir kampanya, markanın geçmiş kampanyalarındaki tipik (medyan) artıştan fazlasını vaat etmez. "Geçmişe göre sınırlandı" notu, modelin bundan daha yüksek tahmin ettiğini gösterir.
- **Aykırı kampanyalar:** Markanın tipik kampanyasının 2 katından fazla satan kampanyalar (örneğin barem dışı bir sebeple olan sıçramalar) eğitimde kullanılmaz ve raporda listelenir.
- **Senaryolar:**
  - *sabit*: verinin sonundaki seviye devam eder.
  - *trend*: 2025'teki sürekli artış ya da azalış sürer, yılda en fazla ±%30.
  - *elle*: şirketin kendi beklentisi.