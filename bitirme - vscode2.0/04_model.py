"""
ADIM 4 - TALEP MODELI v2 (XGBoost, Tweedie regresyonu)
Once : 01, 02 (03 istege bagli)
Sonra: python 04_model.py
Girdi: cikti/panel_urun_gun_istanbul.csv  (+ ayni klasorde ozellikler.py)
Cikti: cikti/model_istanbul.json              son model (tum veriyle egitilmis)
       cikti/model_bilgi_istanbul.json        05_tahmin_tablosu.py icin bilgiler (secilen yontem dahil)
       cikti/model_raporu_istanbul.txt        test sonuclari (bunu gonder)
       cikti/test_tahminleri_istanbul.csv     kayan test: gercek vs tahmin (grafik icin)
       cikti/kampanya_uplift_istanbul.csv     her ozel kampanya icin tahmini satis artisi

v1'den farklar:
  1) Normal seviye (baz) her ay icin o aydan onceki son 8 haftadan hesaplanir (buyuyen urunler takip edilir).
  2) KAYAN TEST: Temmuz..Aralik her ay ayri test edilir; model her seferinde sadece o aydan oncesini gorur.
     Gercek kullanimin aynisi: her ay bir sonraki ay planlanacak.
  3) Kampanya ozellikleri sadelestirildi, ezberlemeyi zorlastiran ayarlar (sig agac, guclu duzenleme).
  4) 4 yontem karsilastirilir; aylik urun hatasi en dusuk olan 05'te kullanilmak uzere secilir:
       - XGBoost modeli
       - Basit: baz x (gun, donem, tatil) carpani
       - Basit + ortalama kampanya artisi
       - HIBRIT: basit yontemin seviyesi x modelin kampanya carpani
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ayarlar import BOLGE, OUT  # noqa: E402
from ozellikler import (EK_OZELLIKLER, MONOTON, OZELLIKLER, aykiri_isaretle, aykiri_olaylar,  # noqa: E402
                        ay_menusu, baz_tablosu, ek_ozellik_ekle,
                        ozellik_ekle, standart_senaryo, wape, stok_referansi, stok_normal)

TEST_AY_SAYISI = 6                 # kayan test: verinin son 6 ayi (veri geldikce kendiliginden kayar)
EK_OZ_ESIK = 0.003                 # sartli ozellik, aylik WAPE'yi en az 0.3 puan dusururse modele alinir
HEDEF = "AnaMal"
KAMPANYA_AGIRLIGI = 3
PARAM = dict(n_estimators=600, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8,
             colsample_bytree=0.8, reg_lambda=5.0, objective="reg:tweedie", tweedie_variance_power=1.2,
             tree_method="hist", random_state=42)
YONTEMLER = {"model": "XGBoost modeli (planlama modu: stok normal)",
             "model_gercek_stok": "  (teshis) model, gercek stokla", "basit": "Basit: baz x gun carpani",
             "basit_kamp": "Basit + ort. kampanya artisi", "hibrit": "HIBRIT: basit seviye x model kampanya carpani"}
rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


# Stok ozellikleri icin 3 secenek denenir; aylik hatasi en dusuk olan kullanilir (veri ne diyorsa).
STOK_OZ = ["stoksuz_payi_dun", "stoksuz_payi_7g", "stok_karsilama_gun"]
OZ_SECENEKLERI = {
    "A: tum stok ozellikleri": list(OZELLIKLER),
    "B: stok karsilama gunu yok": [f for f in OZELLIKLER if f != "stok_karsilama_gun"],
    "C: stok ozelligi yok": [f for f in OZELLIKLER if f not in STOK_OZ],
}
OZ = list(OZELLIKLER)   # secimden sonra guncellenir
MEVSIM_OFSET = False    # True: normal seviye markanin mevsim endeksiyle duzeltilir (log_baz + mevsim_farki).
                        # Ozellik yerine ofset: agac modeli egitimde gormedigi buyuk ay farklarini (uzak aylar) uretemez.


def marj(df, ofset):
    return df["log_baz"] + (df["mevsim_farki"] if ofset else 0.0)


def egit(df, oz=None, ofset=None):
    oz = oz or OZ
    ofset = MEVSIM_OFSET if ofset is None else ofset
    m = xgb.XGBRegressor(**PARAM, monotone_constraints={k: v for k, v in MONOTON.items() if k in oz})
    w = np.where(df["ozel_kampanya"] == 1, KAMPANYA_AGIRLIGI, 1.0) * np.where(df["aykiri"] == 1, 0.0, 1.0)
    m.fit(df[oz], df[HEDEF], base_margin=marj(df, ofset), sample_weight=w)
    m._ofset = ofset
    return m


def tahmin(m, df):
    return m.predict(df[m.get_booster().feature_names], base_margin=marj(df, getattr(m, "_ofset", False)))


def basit_carpanlar(egt):
    """Agirlikli oranlar: toplam satis / toplam baz (kucuk urunlerin asiri oranlari ortalamayi bozmasin)."""
    grp = egt.groupby(["haftanin_gunu", "donem_no", "resmi_tatil"])
    carpan = grp[HEDEF].sum() / grp["baz"].sum()
    isg = egt["is_gunu"] == 1
    a = egt[isg & (egt["ozel_kampanya"] == 1)]
    b = egt[isg & (egt["ozel_kampanya"] == 0) & (egt["kampanya_sonrasi_7g"] == 0)]
    k_artis = (a[HEDEF].sum() / a["baz"].sum()) / (b[HEDEF].sum() / b["baz"].sum()) if len(a) and len(b) else 1.0
    return carpan, (k_artis if np.isfinite(k_artis) else 1.0)


def dort_yontem(m, egt, tst):
    """tst'ye 4 yontemin tahminlerini ekler."""
    tst = tst.copy()
    carpan, k_artis = basit_carpanlar(egt)
    idx = pd.MultiIndex.from_frame(tst[["haftanin_gunu", "donem_no", "resmi_tatil"]])
    tst["basit"] = tst["baz"] * carpan.reindex(idx).fillna(1).to_numpy()
    tst["basit_kamp"] = tst["basit"] * np.where(tst["ozel_kampanya"] == 1, k_artis, 1)
    tst["model_gercek_stok"] = tahmin(m, tst)          # sadece teshis: gelecekte stok bilinmez
    tp = stok_normal(tst, stok_referansi(egt))        # 05 ile ayni kosul: stok sorunu yok varsayimi
    tst["model"] = tahmin(m, tp)
    tst["model_kampanyasiz"] = tahmin(m, standart_senaryo(tp))
    tst["hibrit"] = tst["basit"] * tst["model"] / tst["model_kampanyasiz"].clip(lower=1e-6)
    return tst


p0 = pd.read_csv(f"{OUT}/panel_urun_gun_{BOLGE}.csv", parse_dates=["Tarih"])
p0 = p0[p0["piyasada"] == 1].copy()
p0["pencere_bas"] = p0["Tarih"] - pd.to_timedelta(p0["pencere_gun_no"].fillna(1) - 1, unit="D")
log(f"Panel: {len(p0):,} urun-gun | {p0['Urun'].nunique()} urun | {p0['Tarih'].min().date()} .. {p0['Tarih'].max().date()}")

# Baz tablosu gelecege bakmaz (her ay icin sadece o aydan oncesi) -> tum panel icin bir kez hesaplanabilir
bz = baz_tablosu(p0)
pa = ozellik_ekle(p0, bz, ay_menusu(p0))
pa, hazir, ciftler = ek_ozellik_ekle(pa, OUT, BOLGE)
AYKIRI = aykiri_olaylar(pa)
pa = aykiri_isaretle(pa, AYKIRI)
if len(AYKIRI):
    log(f"Aykiri kampanya (markanin tipik kampanyasinin {2:.0f} katindan fazla; egitimde kullanilmaz, testte yine olculur):")
    for _, r in AYKIRI.iterrows():
        log(f"  {r['Marka']:12s} {str(r['olay'])[:10]}: normalin {r['kat']:.1f} kati (markanin tipik kampanyasi {r['tipik_kat']:.1f} kat)")
TEST_AYLARI = sorted(pa["Ay"].unique())[-TEST_AY_SAYISI:]
log(f"Test aylari (son {TEST_AY_SAYISI} ay): {TEST_AYLARI[0]} .. {TEST_AYLARI[-1]}")
log("Sartli ozellikler: " + ", ".join(f"{k}: {'HAZIR' if v else 'veri yetersiz'}" for k, v in hazir.items())
    + (f" | muadil ciftleri: {', '.join(f'{a}->{b}' for b, s_ in ciftler.items() for a in s_)}" if ciftler else ""))

# ===========================================================================
# TEST 0 - STOK OZELLIKLERI SECIMI (planlama modunda kayan test)
# ===========================================================================
log("\n=== TEST 0: OZELLIK SECIMI (planlama modu, kayan test, aylik urun WAPE) ===")
log("0a) Stok ozellikleri modelde kalsin mi?")


def kayan_wape(oz, ofset=None):
    pr = []
    for ay in TEST_AYLARI:
        egt = pa[pa["Ay"] < ay]
        tst = pa[(pa["Ay"] == ay) & (pa["baz_kaynagi"] != "ayni_ay(gecmis yok)")]
        if tst.empty:
            continue
        t = stok_normal(tst, stok_referansi(egt))
        pr.append(t[["Urun", "Ay", HEDEF, "muadil_kampanyada"]].assign(tah=tahmin(egit(egt, oz, ofset), t)))
    r = pd.concat(pr)
    a = r.groupby(["Urun", "Ay"])[[HEDEF, "tah"]].sum()
    satir = (f"aylik WAPE %{100*wape(a[HEDEF], a['tah']):5.1f} | sapma %{100*(r['tah'].sum()/r[HEDEF].sum()-1):+5.1f} | "
             + " ".join(f"{ay[2:]}:%{100*wape(g[HEDEF], g['tah']):.0f}" for ay, g in a.groupby(level='Ay')))
    return wape(a[HEDEF], a["tah"]), satir, r


def muadil_gun_wape(r):
    """Muadil kampanyadayken etkilenen urunlerin o gunlerdeki toplam hatasi (urun-ay bazinda)."""
    x = r[r["muadil_kampanyada"] == 1].groupby(["Urun", "Ay"])[[HEDEF, "tah"]].sum()
    return wape(x[HEDEF], x["tah"]) if len(x) else np.nan


oz_skor = {}
for ad, oz in OZ_SECENEKLERI.items():
    oz_skor[ad], satir, _ = kayan_wape(oz)
    log(f"  {ad:34s} {satir}")
oz_secim = min(oz_skor, key=oz_skor.get)
OZ = OZ_SECENEKLERI[oz_secim]
en_iyi = oz_skor[oz_secim]
log(f"  -> Secilen: {oz_secim}")
log("0b) Sartli ozellikler (mevsim, muadil): eklenince hata dusuyor mu?")
ek_secim = {}
for f in EK_OZELLIKLER:
    if not hazir.get(f):
        log(f"  {f:34s} denenmedi (veri yetersiz)")
        ek_secim[f] = "veri yetersiz"
        continue
    if f == "mevsim_farki":
        w, satir, r1 = kayan_wape(OZ, ofset=True)
    else:
        w, satir, r1 = kayan_wape(OZ + [f])
    if f == "muadil_kampanyada":
        # Etki sadece muadilin kampanya gunlerinde: o gunlerin hatasina bakilir (aylik toplam bunu fark etmez)
        _, _, r0 = kayan_wape(OZ)
        g0, g1 = muadil_gun_wape(r0), muadil_gun_wape(r1)
        alindi = (g1 < 0.9 * g0) and (w <= en_iyi + 0.001)
        satir += f" | muadil kampanya gunlerinde hata %{100*g0:.0f} -> %{100*g1:.0f}"
    else:
        alindi = w < en_iyi - EK_OZ_ESIK
    log(f"  + {f:32s} {satir} -> {'ALINDI' if alindi else 'alinmadi'} (simdiki %{100*en_iyi:.1f})")
    ek_secim[f] = f"alindi ({100*en_iyi:.1f} -> {100*w:.1f})" if alindi else f"alinmadi ({100*en_iyi:.1f} -> {100*w:.1f})"
    if alindi:
        if f == "mevsim_farki":
            MEVSIM_OFSET, en_iyi = True, w
        else:
            OZ, en_iyi = OZ + [f], w
oz_skor.update({f"+{k}": v for k, v in ek_secim.items()})

# ===========================================================================
# TEST 1 - KAYAN TEST (verinin son 6 ayi, her ay ayri)
# ===========================================================================
log("\n=== TEST 1: KAYAN TEST - her ay, sadece o aydan onceki veriyle egitilip tahmin edildi ===")
log("WAPE = toplam mutlak hata / toplam satis (dusuk = iyi). Sapma = toplam tahmin / toplam gercek - 1.")
parcalar = []
for ay in TEST_AYLARI:
    egt = pa[pa["Ay"] < ay]
    tst = pa[(pa["Ay"] == ay) & (pa["baz_kaynagi"] != "ayni_ay(gecmis yok)")]   # gecmisi olmayan yeni urun adil degil
    if tst.empty:
        continue
    m = egit(egt)
    parcalar.append(dort_yontem(m, egt, tst))
T = pd.concat(parcalar)
T[["Marka", "Urun", "Tarih", "Ay", HEDEF, "model", "model_gercek_stok", "basit", "basit_kamp", "hibrit", "ozel_kampanya", "menu_str"]].to_csv(
    f"{OUT}/test_tahminleri_{BOLGE}.csv", index=False, encoding="utf-8-sig")

aylik = T.groupby(["Urun", "Ay"])[[HEDEF] + list(YONTEMLER)].sum()
oz = T[T["ozel_kampanya"] == 1]
olay = (oz.groupby(["Marka", "pencere_bas"])[[HEDEF] + list(YONTEMLER)].sum())
skor = {}
log(f"Test: {len(T):,} urun-gun, {T['Ay'].nunique()} ay, {len(olay)} ozel kampanya")
for k, ad in YONTEMLER.items():
    skor[k] = wape(aylik[HEDEF], aylik[k])
    log(f"  {ad:48s} aylik urun WAPE %{100*skor[k]:5.1f} | kampanya toplami WAPE %{100*wape(olay[HEDEF], olay[k]):5.1f}"
        f" | gunluk WAPE %{100*wape(T[HEDEF], T[k]):5.1f} | sapma %{100*(T[k].sum()/T[HEDEF].sum()-1):+5.1f}")
log("  Planlama modu: gelecek ayin stogu bilinmedigi icin model 'stok sorunu yok' varsayimiyla tahmin eder (kisitsiz talep);")
log("  stok kisiti LP'de ayrica uygulanir. 'gercek stokla' satiri sadece karsilastirma icindir, secime girmez.")
log("  Aylik urun WAPE = LP icin en onemli olcu. Kampanya toplami WAPE = kampanya penceresindeki toplam satisin hatasi.")

log("\nAy ay aylik urun WAPE:")
for ay, g in aylik.groupby(level="Ay"):
    log(f"  {ay}: " + " | ".join(f"{k} %{100*wape(g[HEDEF], g[k]):4.1f}" for k in YONTEMLER))

secilen = min(["model", "hibrit"], key=lambda k: skor[k])
if skor["basit_kamp"] < skor[secilen] * 0.97:
    log(f"\nUYARI: Basit+kampanya yontemi ({100*skor['basit_kamp']:.1f}) model tabanli yontemlerden belirgin iyi.")
log(f"\nSECILEN YONTEM (05'te kullanilacak): {YONTEMLER[secilen]}")

log("\nEn cok satan 10 urunde aylik WAPE (secilen yontem vs basit+kampanya):")
for u in T.groupby("Urun")[HEDEF].sum().nlargest(10).index:
    a = aylik.loc[u]
    log(f"  {u:20s} %{100*wape(a[HEDEF], a[secilen]):5.1f} vs %{100*wape(a[HEDEF], a['basit_kamp']):5.1f}"
        f"   (6 ay gercek {a[HEDEF].sum():>9,.0f} | tahmin {a[secilen].sum():>9,.0f})")

# ===========================================================================
# TEST 2 - KAYAN TESTTEKI OZEL KAMPANYALAR
# ===========================================================================
log("\n=== TEST 2: TEST AYLARINDAKI OZEL KAMPANYALAR (pencere toplami) ===")
if len(olay):
    o = olay.reset_index()
    kamp_yok = oz.assign(ky=oz["basit"]).groupby(["Marka", "pencere_bas"])["ky"].sum().to_numpy()
    o["kampanyasiz(basit)"] = kamp_yok
    o["gercek_artis_%"] = 100 * (o[HEDEF] / o["kampanyasiz(basit)"] - 1)
    o["tahmini_artis_%"] = 100 * (o[secilen] / o["kampanyasiz(basit)"] - 1)
    o["hata_%"] = 100 * (o[secilen] / o[HEDEF].clip(lower=1) - 1)
    log(f"{len(o)} kampanya | secilen yontemle medyan mutlak hata %{o['hata_%'].abs().median():.0f}"
        f" | basit+kampanya ile %{(100*(o['basit_kamp']/o[HEDEF].clip(lower=1)-1)).abs().median():.0f}")
    for _, r in o.sort_values(HEDEF, ascending=False).head(15).iterrows():
        log(f"  {r['Marka']:10s} {str(r['pencere_bas'])[:10]}: gercek {r[HEDEF]:>7,.0f} | tahmin {r[secilen]:>7,.0f}"
            f" (hata %{r['hata_%']:+4.0f}) | gercek artis %{r['gercek_artis_%']:+4.0f}, tahmini artis %{r['tahmini_artis_%']:+4.0f}")

# ===========================================================================
# TEST 3 - GORULMEMIS BAREM LISTESI (5 katli, olaylar uzerinden)
# ===========================================================================
log("\n=== TEST 3: HIC GORULMEMIS BAREM LISTESI ICIN TAHMIN NE KADAR IYI? ===")
ev = pa[pa["ozel_kampanya"] == 1][["Marka", "pencere_bas"]].drop_duplicates().reset_index(drop=True)
ev["kat"] = np.random.default_rng(0).permutation(len(ev)) % 5
anahtar = ev["Marka"] + "|" + ev["pencere_bas"].astype(str)
kat_harita = dict(zip(anahtar, ev["kat"]))
pc = pa.copy()
pc["olay_id"] = np.where(pc["ozel_kampanya"] == 1, pc["Marka"] + "|" + pc["pencere_bas"].astype(str), None)
pc["olay_id"] = pc.groupby("Urun")["olay_id"].ffill(limit=7).where((pc["ozel_kampanya"] == 1) | (pc["kampanya_sonrasi_7g"] == 1))
pc["kat"] = pc["olay_id"].map(kat_harita)
sonuc = []
for k in range(5):
    egt = pc[pc["kat"] != k]
    tut = pc[(pc["kat"] == k) & (pc["ozel_kampanya"] == 1)]
    if tut.empty:
        continue
    tut = dort_yontem(egit(egt), egt, tut)
    gorulen = set(zip(egt["Urun"], egt["menu_str"]))
    tut["gorulmus"] = [(u, mm) in gorulen for u, mm in zip(tut["Urun"], tut["menu_str"])]
    sonuc.append(tut.groupby(["Marka", "pencere_bas"]).agg(gercek=(HEDEF, "sum"), tahmin=(secilen, "sum"),
                                                          gorulmus=("gorulmus", "max")).reset_index())
cv = pd.concat(sonuc)
cv["mutlak_hata_%"] = 100 * (cv["tahmin"] - cv["gercek"]).abs() / cv["gercek"].clip(lower=1)
for g, ad in [(True, "Barem listesi egitimde baska bir kampanyada gorulmus"), (False, "Barem listesi egitimde HIC gorulmemis")]:
    c = cv[cv["gorulmus"] == g]
    if len(c):
        log(f"  {ad:55s}: {len(c):3d} kampanya | medyan hata %{c['mutlak_hata_%'].median():.0f} | toplam WAPE %{100*wape(c['gercek'], c['tahmin']):.0f}")

# ===========================================================================
# SON MODEL
# ===========================================================================
son = egit(pa)
son.save_model(f"{OUT}/model_{BOLGE}.json")
k_carpan, k_artis = basit_carpanlar(pa)
aykiri_liste = [f"{m} {str(o)[:10]} ({k}x, tipik {t}x)" for m, o, k, t in AYKIRI.itertuples(index=False)]
bilgi = {"aykiri_kampanyalar": aykiri_liste,
         "surum": 3, "ozellikler": OZ, "mevsim_ofset": MEVSIM_OFSET, "ozellik_secimi": {k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in oz_skor.items()},
         "test_aylari": TEST_AYLARI, "muadil_ciftleri": {b: sorted(a) for b, a in ciftler.items()}, "monoton": MONOTON, "param": PARAM,
         "egitim_son_tarih": str(p0["Tarih"].max().date()), "secilen_yontem": secilen,
         "test_aylik_wape": {k: round(float(v), 4) for k, v in skor.items()},
         "basit_carpan": {f"{a}|{b}|{c}": round(float(v), 4) for (a, b, c), v in k_carpan.items()},
         "basit_kampanya_artisi": round(float(k_artis), 4),
         "stok_karsilama_ref": {"urun": {u: round(float(v), 2) for u, v in stok_referansi(pa)[0].items()},
                                "genel": round(float(stok_referansi(pa)[1]), 2)}}
with open(f"{OUT}/model_bilgi_{BOLGE}.json", "w", encoding="utf-8") as f:
    json.dump(bilgi, f, ensure_ascii=False, indent=1)
# Arsiv: her egitimin modeli tarihiyle saklanir (gerekirse eskisine donulebilir)
os.makedirs(f"{OUT}/arsiv", exist_ok=True)
etiket = bilgi["egitim_son_tarih"]
son.save_model(f"{OUT}/arsiv/model_{BOLGE}_{etiket}.json")
with open(f"{OUT}/arsiv/model_bilgi_{BOLGE}_{etiket}.json", "w", encoding="utf-8") as f:
    json.dump(bilgi, f, ensure_ascii=False, indent=1)

oz_all = stok_normal(pa[pa["ozel_kampanya"] == 1], stok_referansi(pa))
oz_all["tahmin"] = tahmin(son, oz_all)
oz_all["kampanyasiz"] = tahmin(son, standart_senaryo(oz_all))
up = oz_all.groupby(["Marka", "Urun", "pencere_bas", "pencere_sure", "menu_str"]).agg(
    gercek=(HEDEF, "sum"), tahmin=("tahmin", "sum"), kampanyasiz_tahmin=("kampanyasiz", "sum")).reset_index()
up["tahmini_uplift_%"] = (100 * (up["tahmin"] / up["kampanyasiz_tahmin"] - 1)).round(1)
up.to_csv(f"{OUT}/kampanya_uplift_{BOLGE}.csv", index=False, encoding="utf-8-sig")
hacim = pa.groupby("Marka")["baz"].mean()
mu = (up.groupby("Marka")[["tahmin", "kampanyasiz_tahmin"]].sum().pipe(lambda d: 100 * (d["tahmin"] / d["kampanyasiz_tahmin"] - 1))
      .sort_values(ascending=False))
log("\n=== SON MODEL: OZEL KAMPANYALARIN TAHMINI ORTALAMA ETKISI (marka bazinda) ===")
for b, v in mu.items():
    not_ = "  (dusuk hacim - guvenilir degil)" if hacim.get(b, 0) < 5 else ""
    log(f"  {b:12s} %{v:+.0f}{not_}")
onem = pd.Series(son.get_booster().get_score(importance_type="gain")).reindex(OZ).fillna(0)
onem = (100 * onem / onem.sum()).sort_values(ascending=False)
log("\nOzellik onemi (ilk 10): " + ", ".join(f"{k} %{v:.0f}" for k, v in onem.head(10).items()))
log(f"\nKaydedildi: {OUT}/model_{BOLGE}.json, {OUT}/model_bilgi_{BOLGE}.json")
with open(f"{OUT}/model_raporu_{BOLGE}.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(rapor))