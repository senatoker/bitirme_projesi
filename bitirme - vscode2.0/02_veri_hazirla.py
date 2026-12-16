"""
ADIM 2 - HAM VERIDEN TEMIZ PANEL  (v2: teshis sonuclarina gore duzeltildi)
Once : python 01_kampanya_takvimi.py
Sonra: python 02_veri_hazirla.py

Teshiste bulunanlar ve burada nasil ele alindiklari:
  1) Her ay dosyasi bir onceki ayin GEC GELEN satislarini da iceriyor (ornek: Subat dosyasinda Ocak satirlari).
     Bunlar onceki dosyanin kopyasi DEGIL (%2-8 ortusme) -> tum dosyalar birlestirilir, satir SatisTarihi'ne
     gore kendi gunune yazilir. Iki dosyada birden gecen birebir ayni satirlar bir kez sayilir.
  2) Satirlarin cogu tam 2 kez geciyor (2x >> 1x, 4x >> 3x) -> disa aktarim kopyasi. TEKRAR_KURALI ile secilir:
       "yarila"     : n kez gecen satir ceil(n/2) kez sayilir (varsayilan; 2x->1, 4x->2)
       "tekille"    : her farkli satir 1 kez
       "hepsini_tut": hic silme (eski davranis)
  3) Stok dosyalari GUNLUK kapanis stogu -> urun x gun stok ozellikleri. Gun d icin d-1 kapanisi kullanilir
     (d gununun kapanisi o gunun satisindan sonra olustugu icin sizinti olmasin).
  +) Yili bozuk tarihler (ornek 2288-10-05, Donem 2025-10) Donem'in yili yapilarak kurtarilir.
v3 (cok yillik):
  - Yil sabit degil; ham_veri'deki butun aylar (2025, 2026, ...) birlikte islenir.
  - Her ham dosya bir kez okunur ve cikti/ara/ altina kaydedilir. Yeni ay eklenince SADECE yeni dosya okunur.
    Dosya degisirse (boyut/tarih) otomatik yeniden okunur.
  - Tatiller ayarlar.py + tatiller.csv'den gelir.

Girdi : ham_veri/**/ *depo-cikislari-YYYY-MM.*  ve  *depo-stoklari-YYYY-MM.*
Cikti : cikti/panel_urun_gun_istanbul.csv       MODEL PANELI (urun x gun)
        cikti/istanbul_ana_tablo_temiz.csv      okunabilir ana tablo (her satir bir siparis + sube stogu + kampanya)
        cikti/kalite_raporu_istanbul.txt        veri kalitesi raporu (bunu gonder)
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ayarlar import BOLGE, HAM, IL_FILTRESI, OUT, TEKRAR_KURALI, tatiller  # noqa: E402

YENIDEN_OKU = "--yeniden" in sys.argv   # python 02_veri_hazirla.py --yeniden : butun ham dosyalari bastan oku
ARA = os.path.join(OUT, "ara")
os.makedirs(ARA, exist_ok=True)
GECMIS_AY = 12                       # bir ay dosyasinda en fazla bu kadar ay onceye ait (gec gelen) satir kabul edilir
SURUM = f"v3_{TEKRAR_KURALI}_{BOLGE}_g{GECMIS_AY}"
rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


def oku(yol):
    if yol.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(yol, dtype=str)
    else:
        df = None
        for enc in ("utf-8-sig", "cp1254"):
            try:
                with open(yol, encoding=enc) as f:
                    ilk = f.readline()
                ayrac = max([";", ",", "\t"], key=ilk.count)
                df = pd.read_csv(yol, sep=ayrac, dtype=str, encoding=enc, quoting=csv.QUOTE_NONE)
                break
            except UnicodeDecodeError:
                continue
    df.columns = [re.sub(r'["\s]', "", c) for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip().str.strip('"')
    return df


def dosyalar(desen):
    d = [f for f in glob.glob(os.path.join(HAM, "**", f"*{desen}*"), recursive=True)
         if os.path.isfile(f) and f.lower().endswith((".csv", ".xlsx", ".xls"))]
    secili = {}
    for f in sorted(d, key=len):                      # ayni ay icin kopya dosya varsa adi en kisa olan
        ay = re.search(r"(\d{4}-\d{2})", os.path.basename(f)).group(1)
        if ay in secili:
            log(f"UYARI: {ay} icin ikinci dosya atlandi: {os.path.basename(f)}")
        secili.setdefault(ay, f)
    return [(ay, secili[ay]) for ay in sorted(secili)]


def sayi(s):
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")


def kopya_sayisi(n):
    if TEKRAR_KURALI == "yarila":
        return np.ceil(n / 2)
    if TEKRAR_KURALI == "tekille":
        return np.ones(len(n))
    return n.astype(float)


ANAHTAR = ["EczaDeposuSubesi", "KurumID", "EczaneIl", "SatisTarihi", "Marka", "Urun", "AnaMal", "MF"]


def onbellek(tur, ay, yol, ek=""):
    """Ham dosya icin ara dosya adi: dosya adi/boyut/degisiklik zamani veya ayar degisirse ad da degisir."""
    st = os.stat(yol)
    h = hashlib.md5(f"{os.path.basename(yol)}|{st.st_size}|{int(st.st_mtime)}|{SURUM}|{ek}".encode()).hexdigest()[:10]
    return os.path.join(ARA, f"{tur}_{ay}_{h}.csv.gz")

# ---------------------------------------------------------------------------
# 1) DEPO CIKISLARI
# ---------------------------------------------------------------------------
SIPARIS_TABLOSU = IL_FILTRESI is not None
cik = dosyalar("depo-cikislari")
if not cik:
    sys.exit(f"'{HAM}/' icinde depo-cikislari dosyasi yok.")
log(f"=== DEPO CIKISLARI: {len(cik)} dosya ({cik[0][0]} .. {cik[-1][0]}) | tekrar kurali: {TEKRAR_KURALI} ===")
il_parca, sube_parca, sip_parca, tek_sube = [], [], [], []
onceki_ana = None                  # bir onceki dosyanin kendi ayina ait satirlari (dosyalar arasi tekrar icin)
yeni_okunan = 0
for ay, yol in cik:
    ob = onbellek("cikis", ay, yol)
    if os.path.exists(ob) and not YENIDEN_OKU:
        g = pd.read_csv(ob, parse_dates=["SatisTarihi"], dtype={"KurumID": str, "EczaDeposuSubesi": str})
        meta = json.load(open(ob + ".json"))
    else:
        yeni_okunan += 1
        df = oku(yol)
        n_ham = len(df)
        s = df["SatisTarihi"].str[:10]
        d = df["Donem"].str[:7]
        bozuk = (s.str[:4] != d.str[:4]) & (s.str[5:7] == d.str[5:7])
        s = s.where(~bozuk, d.str[:4] + s.str[4:])
        df["SatisTarihi"] = pd.to_datetime(s, errors="coerce")
        df["AnaMal"] = sayi(df["AnaMal"]).fillna(0)
        df["MF"] = sayi(df["MF"]).fillna(0)
        # Dosyanin ayi ve en fazla GECMIS_AY onceki ay (gec gelen satislar) gecerli; gelecek tarih / cok eski tarih / bos tarih atilir
        ay_bas = pd.Timestamp(f"{ay}-01")
        aralik = (df["SatisTarihi"] >= ay_bas - pd.DateOffset(months=GECMIS_AY)) & (df["SatisTarihi"] <= ay_bas + pd.offsets.MonthEnd(0))
        disi = int((~aralik).sum())
        df = df[aralik]
        if IL_FILTRESI:
            df = df[df["EczaneIl"] == IL_FILTRESI]
        g = df.groupby(ANAHTAR, sort=False, dropna=False).size().reset_index(name="n")
        del df
        g["adet"] = kopya_sayisi(g["n"].to_numpy())
        meta = {"dosya": os.path.basename(yol), "n_ham": n_ham, "bozuk": int(bozuk.sum()), "aralik_disi": disi}
        g.to_csv(ob, index=False)
        json.dump(meta, open(ob + ".json", "w"))
    tek_sube.append(g.assign(tekrarli=np.where(g["n"] >= 2, g["n"], 0), mfli=(g["MF"] > 0))
                    [["EczaDeposuSubesi", "mfli", "n", "tekrarli"]])

    # dosyalar arasi: onceki aya ait satirlar onceki dosyada da varsa bir kez say (max kurali)
    satis_ay = g["SatisTarihi"].dt.strftime("%Y-%m")
    onceki_kisim = satis_ay < ay
    ortak = 0
    if onceki_ana is not None and onceki_kisim.any():
        P = g[onceki_kisim].merge(onceki_ana.rename(columns={"adet": "adet_once"}), on=ANAHTAR, how="left")
        ortak = int(P["adet_once"].notna().sum())
        P["adet"] = (P["adet"] - P["adet_once"].fillna(0)).clip(lower=0)
        g = pd.concat([P.drop(columns="adet_once"), g[~onceki_kisim]], ignore_index=True)
        satis_ay = g["SatisTarihi"].dt.strftime("%Y-%m")
    onceki_ana = g.loc[satis_ay == ay, ANAHTAR + ["adet"]].copy()

    log(f"{ay}: ham {meta['n_ham']:,} satir | bozuk yil duzeltilen {meta['bozuk']} | tarih araligi disi {meta['aralik_disi']}"
        f" | farkli satir {len(g):,} | sayilan siparis {g['adet'].sum():,.0f} | onceki aya ait {int(onceki_kisim.sum()):,}"
        f" (onceki dosyada da olan {ortak:,})")

    g = g[g["adet"] > 0]
    if SIPARIS_TABLOSU:
        sip_parca.append(g[ANAHTAR + ["adet"]].copy())
    for c in ["AnaMal", "MF"]:
        g[c] = g[c] * g["adet"]
    g["mfli_siparis"] = np.where(g["MF"] > 0, g["adet"], 0)
    il_parca.append(g.groupby(["Marka", "Urun", "EczaneIl", "SatisTarihi"]).agg(
        AnaMal=("AnaMal", "sum"), MF=("MF", "sum"), siparis=("adet", "sum"),
        mfli_siparis=("mfli_siparis", "sum"), eczane=("KurumID", "nunique")).reset_index())
    g["Ay"] = g["SatisTarihi"].dt.strftime("%Y-%m")
    sube_parca.append(g.groupby(["Urun", "EczaDeposuSubesi", "Ay"]).agg(
        AnaMal=("AnaMal", "sum"), MF=("MF", "sum")).reset_index())
    del g
log(f"Ham dosyadan okunan: {yeni_okunan} | ara dosyadan (onceden okunmus): {len(cik) - yeni_okunan}"
    + ("  (--yeniden ile hepsi bastan okunur)" if len(cik) - yeni_okunan else ""))

# Ayni gun birden fazla dosyadan gelen parcalari topla
il_gun = (pd.concat(il_parca).groupby(["Marka", "Urun", "EczaneIl", "SatisTarihi"], as_index=False)
          [["AnaMal", "MF", "siparis", "mfli_siparis", "eczane"]].sum())
sube_ay = pd.concat(sube_parca).groupby(["Urun", "EczaDeposuSubesi", "Ay"], as_index=False)[["AnaMal", "MF"]].sum()
sip_hepsi = pd.concat(sip_parca, ignore_index=True) if SIPARIS_TABLOSU else None
del il_parca, sube_parca, sip_parca

# Tekrar orani gercekten "disa aktarim kopyasi" gibi mi? Subeye ve MF'ye gore esit dagilmali
t = pd.concat(tek_sube)
log("\n=== TEKRAR ORANI (satirlarin yuzde kaci 2+ kez geciyor) ===")
log(f"Genel: %{100*t['tekrarli'].sum()/t['n'].sum():.1f}")
mf = t.groupby("mfli")[["tekrarli", "n"]].sum()
if len(mf) == 2:
    log(f"MF'siz siparislerde %{100*mf.loc[False,'tekrarli']/mf.loc[False,'n']:.1f} | "
        f"MF'li siparislerde %{100*mf.loc[True,'tekrarli']/mf.loc[True,'n']:.1f}")
sb = t.groupby("EczaDeposuSubesi")[["tekrarli", "n"]].sum()
sb = (100 * sb["tekrarli"] / sb["n"])[sb["n"] > 1000]
if len(sb):
    log(f"Subelere gore (1000+ satirli {len(sb)} sube): min %{sb.min():.0f} | medyan %{sb.median():.0f} | max %{sb.max():.0f}")
    log("  En dusuk 3: " + ", ".join(f"{k} %{v:.0f}" for k, v in sb.nsmallest(3).items()))
    log("  En yuksek 3: " + ", ".join(f"{k} %{v:.0f}" for k, v in sb.nlargest(3).items()))
del t, tek_sube

# ---------------------------------------------------------------------------
# 2) GUNLUK STOK -> Urun x Gun
#    stoksuz_payi: urunun satislarinin (onceki ay sube payina gore) yuzde kaci o gun stogu 0 olan subelerden geliyor
# ---------------------------------------------------------------------------
ilgili_sube = sorted(set(sube_ay["EczaDeposuSubesi"].astype(str)))
sube_imza = hashlib.md5("|".join(ilgili_sube).encode()).hexdigest()[:8]   # sube listesi degisirse stok yeniden okunur
sube_ay["hacim"] = sube_ay["AnaMal"] + sube_ay["MF"]
w = sube_ay[["Urun", "EczaDeposuSubesi", "Ay", "hacim"]].astype({"EczaDeposuSubesi": str})
w_once = w.assign(Ay=(pd.PeriodIndex(w["Ay"], freq="M") + 1).astype(str)).rename(columns={"hacim": "w_once"})
w_ayni = w.rename(columns={"hacim": "w_ayni"})
stok_dos = dosyalar("depo-stoklari")
log(f"\n=== GUNLUK STOK: {len(stok_dos)} dosya ===")
parca, sube_parca_stok = [], []
for ay, yol in stok_dos:
    ob = onbellek("stok", ay, yol, sube_imza)
    if os.path.exists(ob) and not YENIDEN_OKU:
        s = pd.read_csv(ob, parse_dates=["Tarih"], dtype={"EczaDeposuSubesi": str})
        neg = json.load(open(ob + ".json"))["negatif"]
    else:
        s = oku(yol)
        s["Tarih"] = pd.to_datetime(s["StokKapanisTarihi"].str[:10], errors="coerce")
        s["StokAdedi"] = sayi(s["StokAdedi"])
        neg = int((s["StokAdedi"] < 0).sum())
        s["StokAdedi"] = s["StokAdedi"].clip(lower=0).fillna(0)
        s = s.groupby(["Tarih", "EczaDeposuSubesi", "Urun"], as_index=False)["StokAdedi"].sum()
        s = s[s["EczaDeposuSubesi"].astype(str).isin(ilgili_sube)]     # sadece bolgeye satis yapan subeler
        s.to_csv(ob, index=False)
        json.dump({"negatif": neg}, open(ob + ".json", "w"))
    s["EczaDeposuSubesi"] = s["EczaDeposuSubesi"].astype(str)
    if SIPARIS_TABLOSU:
        sube_parca_stok.append(s.copy())
    s["Ay"] = s["Tarih"].dt.strftime("%Y-%m")
    s = (s.merge(w_once, on=["Urun", "EczaDeposuSubesi", "Ay"], how="left")
          .merge(w_ayni, on=["Urun", "EczaDeposuSubesi", "Ay"], how="left").fillna({"w_once": 0, "w_ayni": 0}))
    once_var = s.groupby(["Urun", "Tarih"])["w_once"].transform("sum") > 0
    s["w"] = np.where(once_var, s["w_once"], s["w_ayni"])      # ilk ay icin onceki ay yok -> ayni ay
    s["w_stoksuz"] = s["w"] * (s["StokAdedi"] <= 0)
    s["stoklu"] = (s["StokAdedi"] > 0).astype(int)
    gun_s = s.groupby(["Urun", "Tarih"], as_index=False).agg(
        stok_toplam=("StokAdedi", "sum"), stoklu_sube=("stoklu", "sum"),
        w=("w", "sum"), w_stoksuz=("w_stoksuz", "sum"))
    gun_s["stoksuz_payi"] = np.where(gun_s["w"] > 0, gun_s["w_stoksuz"] / gun_s["w"], np.nan)
    parca.append(gun_s.drop(columns=["w", "w_stoksuz"]))
    log(f"{ay}: {s['Tarih'].nunique()} gun | sube {s['EczaDeposuSubesi'].nunique()} | urun {s['Urun'].nunique()}"
        f" | negatif stok (0 yapildi) {neg} | ort. stoksuz_payi %{100*gun_s['stoksuz_payi'].mean():.1f}")
stok_gun = pd.concat(parca) if parca else pd.DataFrame(columns=["Urun", "Tarih", "stok_toplam", "stoklu_sube", "stoksuz_payi"])
stok_sube_gun = pd.concat(sube_parca_stok) if sube_parca_stok else None

# ---------------------------------------------------------------------------
# 3) URUN x GUN PANELI
# ---------------------------------------------------------------------------
gun = (il_gun.groupby(["Marka", "Urun", "SatisTarihi"])
       .agg(AnaMal=("AnaMal", "sum"), MF=("MF", "sum"), siparis=("siparis", "sum"),
            mfli_siparis=("mfli_siparis", "sum"), eczane=("eczane", "sum"))
       .reset_index().rename(columns={"SatisTarihi": "Tarih"}))
ilk_ay, son_ay = cik[0][0], cik[-1][0]
gunler = pd.date_range(f"{ilk_ay}-01", pd.Timestamp(f"{son_ay}-01") + pd.offsets.MonthEnd(0), freq="D")
YILLAR = sorted(set(gunler.year))
iskelet = gun[["Marka", "Urun"]].drop_duplicates().merge(pd.DataFrame({"Tarih": gunler}), how="cross")
p = iskelet.merge(gun, on=["Marka", "Urun", "Tarih"], how="left")
for c in ["AnaMal", "MF", "siparis", "mfli_siparis", "eczane"]:
    p[c] = p[c].fillna(0)

RESMI_TATIL, ARIFE, eksik_yil = tatiller(YILLAR)
if eksik_yil:
    log(f"UYARI: tatiller.csv'de {eksik_yil} yili/yillari icin dini bayram yok; bu yillarda bayram gunleri normal gun sayilir.")
p["haftanin_gunu"] = p["Tarih"].dt.day_of_week          # 0 = Pazartesi
p["hafta_sonu"] = (p["haftanin_gunu"] >= 5).astype(int)
p["ay"] = p["Tarih"].dt.month
p["ayin_gunu"] = p["Tarih"].dt.day
p["donem"] = pd.cut(p["ayin_gunu"], [0, 10, 20, 31], labels=["P1", "P2", "P3"]).astype(str)
p["resmi_tatil"] = p["Tarih"].isin(RESMI_TATIL).astype(int)
p["arife"] = p["Tarih"].isin(ARIFE).astype(int)
p["is_gunu"] = ((p["hafta_sonu"] == 0) & (p["resmi_tatil"] == 0)).astype(int)
isg = pd.Series(gunler[(gunler.day_of_week < 5) & ~gunler.isin(RESMI_TATIL)])
p["ayin_son_is_gunu"] = p["Tarih"].isin(isg.groupby(isg.dt.to_period("M")).max().values).astype(int)
p["Ay"] = p["Tarih"].dt.strftime("%Y-%m")
p = p.sort_values(["Urun", "Tarih"]).reset_index(drop=True)
p["ayin_kacinci_is_gunu"] = p.groupby(["Urun", "Ay"])["is_gunu"].cumsum() * p["is_gunu"]

kg_yol = f"{OUT}/kampanya_gunluk.csv"
if not os.path.exists(kg_yol):
    sys.exit("Once 01_kampanya_takvimi.py calistirin (cikti/kampanya_gunluk.csv yok).")
kg = pd.read_csv(kg_yol, parse_dates=["Tarih", "pencere_bas"])
kcols = ["Urun", "Tarih", "menu_str", "kademe_sayisi", "min_esik", "max_esik", "giris_iskonto",
         "max_iskonto", "ort_iskonto", "kisa_kampanya", "pencere_sure", "pencere_gun_no",
         "menu_standarttan_farkli", "cakisma", "ozel_kampanya"]
if "ozel_kampanya" not in kg:
    sys.exit("kampanya_gunluk.csv eski surum: once 01_kampanya_takvimi.py'yi tekrar calistirin.")
p = p.merge(kg[kcols], on=["Urun", "Tarih"], how="left")
p["kampanya_var"] = p["menu_str"].notna().astype(int)
for c in ["kisa_kampanya", "menu_standarttan_farkli", "cakisma", "ozel_kampanya"]:
    p[c] = p[c].fillna(0).astype(int)
p = p.sort_values(["Urun", "Tarih"]).reset_index(drop=True)
gk = p.groupby("Urun")["ozel_kampanya"]
son7 = sum(gk.shift(k).fillna(0) for k in range(1, 8))
p["kampanya_sonrasi_7g"] = ((son7 > 0) & (p["ozel_kampanya"] == 0)).astype(int)
p["marka_ozel_kampanya"] = p.groupby(["Marka", "Tarih"])["ozel_kampanya"].transform("max")
mk = p.groupby(["Tarih", "Marka"])["ozel_kampanya"].max().groupby("Tarih").sum().rename("ozel_kampanyali_marka_sayisi")
p = p.merge(mk, on="Tarih", how="left")

# Stok: d gunu icin d-1 kapanisi (+ son 7 gunun ortalama stoksuzlugu)
p = p.merge(stok_gun, on=["Urun", "Tarih"], how="left").sort_values(["Urun", "Tarih"]).reset_index(drop=True)
gs = p.groupby("Urun")
p["stok_dun"] = gs["stok_toplam"].shift(1)
p["stoklu_sube_dun"] = gs["stoklu_sube"].shift(1)
p["stoksuz_payi_dun"] = gs["stoksuz_payi"].shift(1)
p["stoksuz_payi_7g"] = gs["stoksuz_payi"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
p = p.drop(columns=["stok_toplam", "stoklu_sube", "stoksuz_payi"])

ilk_son = gun.groupby("Urun")["Tarih"].agg(ilk_satis="min", son_satis="max")
p = p.merge(ilk_son, on="Urun", how="left")
p["piyasada"] = ((p["Tarih"] >= p["ilk_satis"]) & (p["Tarih"] <= p["son_satis"])).astype(int)
p.to_csv(f"{OUT}/panel_urun_gun_{BOLGE}.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 3b) OKUNABILIR ANA TABLO (eski istanbul ana tablosunun temiz hali): her satir bir siparis
# ---------------------------------------------------------------------------
if SIPARIS_TABLOSU:
    sip = sip_hepsi
    sip = sip.loc[sip.index.repeat(sip["adet"].astype(int))].drop(columns="adet")   # her satir = 1 siparis
    ss = stok_sube_gun
    dun = ss.assign(Tarih=ss["Tarih"] + pd.Timedelta(days=1)).rename(columns={"StokAdedi": "SubeStok_OncekiGunKapanis"})
    sip = (sip.merge(dun, left_on=["SatisTarihi", "EczaDeposuSubesi", "Urun"],
                     right_on=["Tarih", "EczaDeposuSubesi", "Urun"], how="left").drop(columns="Tarih")
              .merge(ss.rename(columns={"StokAdedi": "SubeStok_GunKapanis"}), left_on=["SatisTarihi", "EczaDeposuSubesi", "Urun"],
                     right_on=["Tarih", "EczaDeposuSubesi", "Urun"], how="left").drop(columns="Tarih"))
    sip["Stoksuzluk_Flag"] = (sip["SubeStok_OncekiGunKapanis"] == 0).astype(int)
    sip = sip.merge(kg[["Urun", "Tarih", "menu_str", "ozel_kampanya"]]
                    .rename(columns={"Tarih": "SatisTarihi", "menu_str": "AktifBaremler", "ozel_kampanya": "OzelKampanya"}),
                    on=["Urun", "SatisTarihi"], how="left")
    sip["OzelKampanya"] = sip["OzelKampanya"].fillna(0).astype(int)
    sip.insert(0, "Ay", sip["SatisTarihi"].dt.strftime("%Y-%m"))
    sip = sip.sort_values(["SatisTarihi", "Urun", "EczaDeposuSubesi"])
    sip.to_csv(f"{OUT}/{BOLGE}_ana_tablo_temiz.csv", index=False, encoding="utf-8-sig")
    log(f"\nOkunabilir ana tablo: {OUT}/{BOLGE}_ana_tablo_temiz.csv ({len(sip):,} siparis satiri)")
    log(f"  Kontrol: tablodaki AnaMal toplami {sip['AnaMal'].sum():,.0f} = paneldeki {p['AnaMal'].sum():,.0f}")
    del sip, ss, dun, sip_hepsi

# ---------------------------------------------------------------------------
# 4) KALITE RAPORU
# ---------------------------------------------------------------------------
log("\n=== AYLIK TOPLAMLAR (dosyalar birlestirildikten sonra, satis tarihine gore) ===")
aylik = p.groupby("Ay")[["siparis", "AnaMal", "MF"]].sum()
for a, r in aylik.iterrows():
    log(f"{a}: siparis {r.siparis:>10,.0f} | AnaMal {r.AnaMal:>12,.0f} | MF {r.MF:>10,.0f}")
tum_aylar = pd.period_range(ilk_ay, son_ay, freq="M").strftime("%Y-%m")
eksik_ay = [a for a in tum_aylar if a not in dict(cik)]
eksik_stok = [a for a in tum_aylar if a not in dict(stok_dos)]
if eksik_ay:
    log(f"UYARI: depo cikis dosyasi EKSIK aylar: {eksik_ay} (bu aylarin satisi 0 gorunur!)")
if eksik_stok:
    log(f"UYARI: stok dosyasi eksik aylar: {eksik_stok}")
log(f"NOT: {son_ay}'in gec gelen satislari bir sonraki ayin dosyasinda gelir; o dosya yoksa {son_ay} biraz eksik olabilir.")
kg_aylar = set(pd.to_datetime(kg["Tarih"]).dt.strftime("%Y-%m"))
takvimsiz_ay = [a for a in tum_aylar if a not in kg_aylar]
if takvimsiz_ay:
    log(f"UYARI: kampanya barem takviminde olmayan aylar: {takvimsiz_ay} -> barem dosyasini guncelleyip 01'i calistirin.")

log("\n=== PANEL OZETI ===")
log(f"Kapsam: {'Turkiye geneli' if not IL_FILTRESI else IL_FILTRESI} | urun {p['Urun'].nunique()} | marka {p['Marka'].nunique()}"
    f" | satir {len(p):,} | il {il_gun['EczaneIl'].nunique()}")
log(f"Toplam AnaMal {p['AnaMal'].sum():,.0f} | MF {p['MF'].sum():,.0f} | MF/AnaMal %{100*p['MF'].sum()/p['AnaMal'].sum():.1f}")
takvimsiz = sorted(set(p.loc[p['AnaMal'] > 0, 'Urun']) - set(kg['Urun']))
log(f"Satisi olup takvimde olmayan urun: {len(takvimsiz)} {takvimsiz[:10]}")
gec = ilk_son[ilk_son['ilk_satis'] > gunler[0] + pd.Timedelta(days=30)]
erken = ilk_son[ilk_son['son_satis'] < gunler[-1] - pd.Timedelta(days=30)]
log(f"Veri doneminde piyasaya giren urun: {len(gec)} {list(gec.index[:12])}")
log(f"Veri doneminde satisi biten urun : {len(erken)} {list(erken.index[:12])}")
log(f"Stok bilgisi olmayan urun-gun: %{100*p['stok_dun'].isna().mean():.1f}")
log(f"Ort. stoksuz_payi_dun: %{100*p['stoksuz_payi_dun'].mean():.1f} | "
    f"stoksuz payi >%50 olan urun-gun: %{100*(p['stoksuz_payi_dun'] > .5).mean():.1f}")
gh = p.groupby("haftanin_gunu")["AnaMal"].sum()
log("Haftanin gunune gore satis payi (Pzt..Paz): " + " ".join(f"{100*v/gh.sum():.0f}%" for v in gh))
dh = p.groupby("donem")["AnaMal"].sum()
log("Ay ici donem payi: " + " ".join(f"{k}={100*v/dh.sum():.0f}%" for k, v in dh.items()))
log(f"\nBitti. Panel: {OUT}/panel_urun_gun_{BOLGE}.csv")
with open(f"{OUT}/kalite_raporu_{BOLGE}.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(rapor))