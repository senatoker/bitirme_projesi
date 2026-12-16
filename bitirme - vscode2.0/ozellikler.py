"""
ORTAK OZELLIK FONKSIYONLARI - v2 (04_model.py ve 05_tahmin_tablosu.py ayni sekilde kullanir)
Bu dosyayi dogrudan calistirmayin; diger scriptler iceri aktarir.

v2 degisiklikleri:
  - "Normal seviye" (baz) artik sabit degil: her ay icin, o aydan ONCEKI son 8 haftanin sakin gunlerinden
    hesaplanir. Buyuyen / kuculen urunler (ornek BIKTARVY yilda +%48) dogru takip edilir ve planlama
    aninda da tam olarak ayni sekilde hesaplanabilir (gelecege bakmaz).
  - Kampanya ozellikleri sadelestirildi (az sayida kampanya oldugu icin model ayrinti ezberliyordu).
  - Pazar geneli aylik endeks modelden cikarildi: tek yillik veride test edilemiyor. 05'te istege bagli
    carpan olarak (elle girilen mevsim katsayilariyla birlikte) uygulanacak.
"""
import os

import numpy as np
import pandas as pd

MENU_KOL = ["kademe_sayisi", "min_esik", "giris_iskonto", "max_iskonto", "ort_iskonto"]
BAZ_PENCERE_GUN = 56       # normal seviye icin bakilan gecmis (8 hafta)
BAZ_MIN_GUN = 10           # bu kadar sakin gun yoksa daha uzun gecmise bakilir
TEPKI_CEKIM = 10           # kampanya tepkisi: bu kadar kampanya gununden azsa genel ortalamaya (1x) dogru cekilir

OZELLIKLER = [
    # takvim
    "haftanin_gunu", "donem_no", "ayin_gunu", "is_gunu", "resmi_tatil", "arife",
    "ayin_son_is_gunu", "ayin_kacinci_is_gunu",
    # ozel kampanya (sade)
    "ozel_kampanya", "kampanya_gun_no", "kampanya_sure",
    "fark_max_iskonto", "fark_giris_iskonto",
    "kampanya_sonrasi_7g", "ozel_kampanyali_marka_sayisi",
    "kampanya_tepkisi",   # markanin GECMIS kisa kampanyalarinda satis normalin kac katina cikti (log), ozel gunlerde
    # stok
    "stoksuz_payi_dun", "stoksuz_payi_7g", "stok_karsilama_gun",
    # urunun buyuklugu (kucuk urunlerde hafta sonu / kampanya davranisi farkli olabilir)
    "log_baz",
]

# Mantik kisitlari: ozel kampanya ve daha comert iskonto satisi DUSURMEZ;
# kampanya sonrasi ve stoksuzluk satisi ARTIRMAZ.
# SARTLI OZELLIKLER: veri yeterli olunca hesaplanir; 04 kayan testte hatayi dusururse modele alir.
EK_OZELLIKLER = [
    "mevsim_farki",        # markanin gecmis yillardaki mevsim endeksi: hedef ay / baz penceresinin aylari (log). 13+ ay gecmis gerekir
    "muadil_kampanyada",   # 03'te anlamli bulunan bir muadil (A) o gun ozel kampanyada mi (B'nin satirlarinda)
]
MEVSIM_MIN_GECMIS_AY = 13      # mevsim endeksi icin hedef aydan once gereken ay sayisi (ayni takvim ayi en az 1 kez gorulmeli)
MONOTON = {"muadil_kampanyada": -1, "ozel_kampanya": 1, "kampanya_tepkisi": 1, "fark_max_iskonto": 1, "fark_giris_iskonto": 1,
           "kampanya_sonrasi_7g": -1, "stoksuz_payi_dun": -1}


def sakin_gun(p):
    """Kampanya, tatil ve stok etkisinden uzak 'normal' is gunleri."""
    return ((p["is_gunu"] == 1) & (p["ozel_kampanya"] == 0) & (p["kampanya_sonrasi_7g"] == 0)
            & (p["stoksuz_payi_dun"].fillna(0) < 0.3))


def sonraki_ay(ay):
    return (pd.Period(ay, freq="M") + 1).strftime("%Y-%m")


def baz_tablosu(p):
    """Her Urun x Ay icin normal is gunu seviyesi: o ay baslamadan ONCEKI son 8 haftanin sakin gunleri.
    Yedekler (sirayla): ay oncesi tum gecmis -> (gecmisi olmayan yeni urun/ilk ay) ayni ayin sakin gunleri."""
    d = p[["Urun", "Tarih", "Ay", "AnaMal"]].copy()
    d["sakin_satis"] = d["AnaMal"].where(sakin_gun(p))
    d = d.sort_values(["Urun", "Tarih"])
    rol = (d.set_index("Tarih").groupby("Urun")["sakin_satis"]
           .rolling(f"{BAZ_PENCERE_GUN}D", min_periods=BAZ_MIN_GUN).mean().rename("rol").reset_index())
    d = d.merge(rol, on=["Urun", "Tarih"], how="left")
    d["genis"] = d.groupby("Urun")["sakin_satis"].transform(lambda x: x.expanding(min_periods=3).mean())
    # Ayin son gunundeki deger -> bir sonraki ayin bazi
    son = d.sort_values("Tarih").groupby(["Urun", "Ay"]).tail(1)[["Urun", "Ay", "rol", "genis"]]
    son["Ay"] = son["Ay"].map(sonraki_ay)
    tum_aylar = d[["Urun", "Ay"]].drop_duplicates()
    b = tum_aylar.merge(son, on=["Urun", "Ay"], how="left")
    ayni = d.groupby(["Urun", "Ay"])["sakin_satis"].mean().rename("ayni_ay").reset_index()
    b = b.merge(ayni, on=["Urun", "Ay"], how="left")
    b["baz"] = b["rol"].combine_first(b["genis"]).combine_first(b["ayni_ay"])
    b["baz_kaynagi"] = np.select([b["rol"].notna(), b["genis"].notna(), b["ayni_ay"].notna()],
                                 ["son_8_hafta", "tum_gecmis", "ayni_ay(gecmis yok)"], "yok")
    b["baz"] = b["baz"].fillna(0.05).clip(lower=0.05)
    return b[["Urun", "Ay", "baz", "baz_kaynagi"]]


TEPKI_CEKIM_OLAY = 3       # kampanya tepkisi: markanin bu kadar kampanyasindan azi varsa 1x'e dogru cekilir


def tepki_olaylari(p, sadece_guvenilir=False):
    """Markanin her gecmis ozel kampanyasi (pencere) icin: pencere satisi / normal seviye, o ayin sakin gun
    oranina gore duzeltilmis (log). p'de 'baz' sutunu olmali."""
    d = p[p["is_gunu"] == 1]
    oz = d[d["ozel_kampanya"] == 1].copy()
    if sadece_guvenilir and "baz_kaynagi" in oz:   # aykiri aramasi: gecmisi olmayan ilk ayda normal seviye guvenilmez
        oz = oz[oz["baz_kaynagi"] != "ayni_ay(gecmis yok)"]
    oz["olay"] = oz["Tarih"] - pd.to_timedelta(oz["pencere_gun_no"].fillna(1) - 1, unit="D")
    e = oz.groupby(["Marka", "olay"]).agg(y=("AnaMal", "sum"), b=("baz", "sum"), bitis=("Tarih", "max")).reset_index()
    sk = d[sakin_gun(d)].groupby(["Marka", "Ay"]).agg(sy=("AnaMal", "sum"), sb=("baz", "sum")).reset_index()
    e["Ay"] = e["olay"].dt.strftime("%Y-%m")
    e = e.merge(sk, on=["Marka", "Ay"], how="left")
    duz = (e["sy"] / e["sb"]).where(e["sb"] > 0).fillna(1.0).clip(0.5, 2.0)
    e["log_r"] = np.log(((e["y"] / e["b"].replace(0, np.nan)) / duz).clip(0.2, 20)).fillna(0.0)
    return e[["Marka", "olay", "bitis", "log_r"]]


def tepki_tarihte(e, tarih):
    """tarih'ten ONCE bitmis kampanyalarin MEDYAN tepkisi (tek bir uc olay - ornek BIKTARVY 12 Agustos - ortalamayi
    ucurmasin), az kampanyasi olan markada 0'a (=1x) dogru cekilir. Marka -> log tepki."""
    g = e[e["bitis"] < tarih].groupby("Marka")["log_r"].agg(["median", "size"])
    return g["size"] / (g["size"] + TEPKI_CEKIM_OLAY) * g["median"]


AYKIRI_KAT = 2.0           # bir kampanya markanin diger kampanyalarinin medyanindan bu kattan fazla yuksekse "aykiri"


def aykiri_olaylar(p):
    """Markanin tipik kampanyasindan cok farkli (AYKIRI_KAT kat ustu) kampanyalar. Bunlar barem/takvim disi bir
    sebepten olmus olabilir (ornek BIKTARVY 12-14 Agustos 2025). Modelin bunu 'normal kampanya tepkisi' diye
    ogrenmemesi icin egitimden cikarilir. En az 3 kampanyasi olan markalarda aranir."""
    e = tepki_olaylari(p, sadece_guvenilir=True)
    # kampanya baslangicinin 7 gun oncesi/sonrasinda resmi tatil var mi
    tatil_gun = pd.to_datetime(p.loc[p["resmi_tatil"] == 1, "Tarih"].unique())
    yakin = {t for g_ in tatil_gun for t in pd.date_range(g_ - pd.Timedelta(days=7), g_ + pd.Timedelta(days=7))}
    tatil_yakin = {b: pd.Series([o in yakin for o in g["olay"]], index=g["olay"]) for b, g in e.groupby("Marka")}
    k = []
    for b, g in e.groupby("Marka"):
        if len(g) < 3:
            continue
        for i, r in g.iterrows():
            yakin_tatil = bool(tatil_yakin.get(r["Marka"], pd.Series(dtype=bool)).reindex([r["olay"]]).fillna(False).iloc[0])
            if yakin_tatil:              # bayram/tatil hemen oncesi-sonrasi: normal seviye zaten bozuk, aykiri sayma
                continue
            tipik = g.drop(i)["log_r"].median()
            if r["log_r"] - tipik > np.log(AYKIRI_KAT):
                k.append({"Marka": b, "olay": r["olay"], "kat": round(float(np.exp(r["log_r"])), 2),
                          "tipik_kat": round(float(np.exp(tipik)), 2)})
    return pd.DataFrame(k, columns=["Marka", "olay", "kat", "tipik_kat"])


def aykiri_isaretle(p, aykiri):
    """Aykiri kampanyalarin gunlerine aykiri=1 yazar."""
    p = p.copy()
    bas = p["Tarih"] - pd.to_timedelta(p["pencere_gun_no"].fillna(1) - 1, unit="D")
    s = set(zip(aykiri["Marka"], pd.to_datetime(aykiri["olay"])))
    p["aykiri"] = [int(oz == 1 and (m, b) in s) for oz, m, b in zip(p["ozel_kampanya"], p["Marka"], bas)]
    return p


def kampanya_tepkisi(p):
    """Her Marka x Ay icin o aydan ONCE bitmis kampanyalarin tepkisi (gelecege bakmaz)."""
    e = tepki_olaylari(p)
    parca = []
    for ay in sorted(p["Ay"].unique()):
        t = tepki_tarihte(e, pd.Timestamp(f"{ay}-01"))
        parca.append(pd.DataFrame({"Marka": t.index, "Ay": ay, "tepki_log": t.to_numpy()}))
    return pd.concat(parca, ignore_index=True) if parca else pd.DataFrame(columns=["Marka", "Ay", "tepki_log"])


def ay_menusu(p):
    """Her urun-ay icin ayin normal (ozel olmayan) barem listesinin ozellikleri."""
    n = p[(p["ozel_kampanya"] == 0) & (p["kampanya_var"] == 1)]
    return n.groupby(["Urun", "Ay"])[MENU_KOL].median().add_prefix("ay_").reset_index()


def ozellik_ekle(p, baz_df, aymenu):
    p = p.drop(columns=[c for c in p.columns if (c.startswith("ay_") and c[3:] in MENU_KOL)
                        or c in ("baz", "baz_kaynagi")], errors="ignore")
    p = p.merge(aymenu, on=["Urun", "Ay"], how="left").merge(baz_df, on=["Urun", "Ay"], how="left")
    for c in MENU_KOL:
        p[c] = p[c].fillna(p[f"ay_{c}"])
        p[f"fark_{c}"] = np.where(p["ozel_kampanya"] == 1, p[c] - p[f"ay_{c}"], 0.0)
    p["kampanya_gun_no"] = np.where(p["ozel_kampanya"] == 1, p["pencere_gun_no"], 0)
    p["kampanya_sure"] = np.where(p["ozel_kampanya"] == 1, p["pencere_sure"], 0)
    p["baz"] = p["baz"].fillna(0.05)
    p["log_baz"] = np.log(p["baz"])
    p["donem_no"] = p["donem"].map({"P1": 1, "P2": 2, "P3": 3})
    p["stok_karsilama_gun"] = (p["stok_dun"] / p["baz"]).clip(upper=365)
    p = p.drop(columns=["tepki_log"], errors="ignore").merge(kampanya_tepkisi(p), on=["Marka", "Ay"], how="left")
    p["kampanya_tepkisi"] = np.where(p["ozel_kampanya"] == 1, p["tepki_log"].fillna(0), 0.0)
    return p.sort_values(["Urun", "Tarih"]).reset_index(drop=True)


def stok_referansi(egt):
    """Her urun icin stok sorunu OLMAYAN gunlerdeki tipik stok karsilama gunu (medyan). 05'te de kullanilir."""
    ok = egt[egt["stoksuz_payi_dun"].fillna(0) < 0.3]
    med = ok.groupby("Urun")["stok_karsilama_gun"].median()
    return med, float(ok["stok_karsilama_gun"].median())


def stok_normal(X, ref):
    """PLANLAMA MODU: gelecek ayin stok durumu bilinmez -> stok sorunu yokmus gibi tahmin (kisitsiz talep).
    Stok kisiti LP'de S_i ile ayrica uygulanir. ref = stok_referansi(egitim) ciktisi."""
    med, genel = ref
    X = X.copy()
    X["stoksuz_payi_dun"] = 0.0
    X["stoksuz_payi_7g"] = 0.0
    X["stok_karsilama_gun"] = X["Urun"].map(med).fillna(genel).to_numpy()
    return X


def standart_senaryo(X, sonrasi_da=True):
    """Ayni gunler, ozel kampanya OLMASAYDI (ayin normal listesi gecerli olsaydi).
    sonrasi_da=True: kampanya sonrasi dususu de yok sayilir (kampanyanin TOPLAM etkisi icin)."""
    X = X.copy()
    X["ozel_kampanya"] = 0
    X["kampanya_tepkisi"] = 0.0
    X["kampanya_gun_no"] = 0
    X["kampanya_sure"] = 0
    for c in MENU_KOL:
        X[f"fark_{c}"] = 0.0
    if sonrasi_da:
        X["kampanya_sonrasi_7g"] = 0
    return X


def mevsim_farki_tablosu(p, hedef_aylar, baz_aylari=None):
    """Her Marka x hedef ay: log(mevsim endeksi[hedef takvim ayi]) - log(ortalama endeks[baz aylari]).
    Endeks SADECE hedef aydan onceki sakin gunlerden hesaplanir (gelecege bakmaz); trend ayrilir.
    baz_aylari: hedef ay -> normal seviyenin hesaplandigi aylar (varsayilan: onceki 2 ay = son 8 hafta).
    Yeterli gecmis yoksa (13 aydan az / ilgili takvim ayi hic gorulmemis) 0 = etkisiz."""
    d = p[sakin_gun(p)].groupby(["Marka", "Ay"])["AnaMal"].agg(["sum", "size"]).reset_index()
    d = d[d["size"] >= 8].copy()                   # size = sakin urun-gun sayisi
    d["Per"] = pd.PeriodIndex(d["Ay"], freq="M")
    d["ort"] = d["sum"] / d["size"]                # urun-gun basina ortalama (ambalaj sayisi degisse de)
    sonuc = []
    for h in hedef_aylar:
        H = pd.Period(h, freq="M")
        bazlar = baz_aylari(H) if baz_aylari else [H - 1, H - 2]
        gec = d[d["Per"] < H]
        for b, g in gec.groupby("Marka"):
            v = 0.0
            if len(g) >= MEVSIM_MIN_GECMIS_AY:
                x = np.array([q.ordinal for q in g["Per"]], float)
                y = np.log(g["ort"].clip(lower=0.01).to_numpy())
                e, k = np.polyfit(x, y, 1)
                r = pd.Series(y - (e * x + k), index=[q.month for q in g["Per"]]).groupby(level=0).mean()
                r = r - r.mean()
                if H.month in r.index and all(q.month in r.index for q in bazlar):
                    v = float(r[H.month] - np.log(np.mean(np.exp([r[q.month] for q in bazlar]))))
            sonuc.append({"Marka": b, "Ay": H.strftime("%Y-%m"), "mevsim_farki": v})
    return pd.DataFrame(sonuc, columns=["Marka", "Ay", "mevsim_farki"])


def muadil_ciftleri(out, bolge):
    yol = os.path.join(out, f"muadil_etkileri_{bolge}.csv")
    if not os.path.exists(yol):
        return {}
    m = pd.read_csv(yol)
    c = {}
    for a, b in zip(m["A"], m["B"]):
        c.setdefault(b, set()).add(a)
    return c


def ek_ozellik_ekle(p, out, bolge):
    """Sartli ozellikleri ekler; hangilerinin kullanilabilir oldugunu da dondurur."""
    p = p.drop(columns=[c for c in EK_OZELLIKLER if c in p.columns])
    aylar = sorted(p["Ay"].unique())
    mf = mevsim_farki_tablosu(p, aylar)
    p = p.merge(mf, on=["Marka", "Ay"], how="left")
    p["mevsim_farki"] = p["mevsim_farki"].fillna(0.0)
    ciftler = muadil_ciftleri(out, bolge)
    oz = p.groupby(["Tarih", "Marka"])["ozel_kampanya"].max().unstack(fill_value=0)
    p["muadil_kampanyada"] = 0
    for b, alar in ciftler.items():
        alar = [a for a in alar if a in oz.columns]
        if not alar:
            continue
        aktif = oz[alar].max(axis=1)
        sec = p["Marka"] == b
        p.loc[sec, "muadil_kampanyada"] = p.loc[sec, "Tarih"].map(aktif).fillna(0).astype(int).to_numpy()
    hazir = {"mevsim_farki": bool((p["mevsim_farki"] != 0).any()),
             "muadil_kampanyada": bool(p["muadil_kampanyada"].any())}
    return p, hazir, ciftler


def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / max(y.sum(), 1e-9)