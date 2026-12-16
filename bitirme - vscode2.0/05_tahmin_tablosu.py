"""
ADIM 5 - LP ICIN ADAY KAMPANYA TABLOSU
Once : 01, 02, 04 (03 varsa mevsim etiketleri de eklenir)
Sonra: python 05_tahmin_tablosu.py                                  -> HEDEF_AY icin tum urunler (LP tablosu)
       python 05_tahmin_tablosu.py --ay 2026-01 --ilac biktarvy lampit
                                                                   -> sadece bu ilaclar: en iyi secenekler + hafta hafta satis
       --senaryo sabit|trend   satis seviyesi senaryosu (varsayilan sabit; trend = 03'te bulunan surekli artis/azalis devam eder)
       --elle "BİKTARVY=1.2,LAMPİT=0.9"   sirketin kendi beklentisi (marka basina carpan)

SEVIYE (2025 verisiyle uzak aylar icin de calisir):
  satis seviyesi = verinin son 8 haftasi x ay duzeltmesi x senaryo
  - ay duzeltmesi: model mevsim ozelligini kullaniyorsa (2+ yil veri) marka bazinda modelden; kullanmiyorsa
    03'teki pazar geneli aylik endeksten (hedef ay / verinin son 2 ayi)
  - kutu sayilari alt-ust araligiyla verilir; aralik urunun testteki hatasindan gelir ve ay uzaklastikca genisler
       (ilac adi buyuk/kucuk harf ve Turkce karakter fark etmez; "biktarvy" hem TABS hem CAPS'i bulur,
        tam urun icin tirnakla yazin: --ilac "LAMPİT LIKIT")
Girdi: cikti/panel_urun_gun_istanbul.csv, cikti/kampanya_gunluk.csv, cikti/istanbul_ana_tablo_temiz.csv,
       cikti/model_istanbul.json, cikti/model_bilgi_istanbul.json, (varsa) cikti/test_tahminleri_istanbul.csv,
       (varsa) cikti/mevsimsellik_sonuc.csv
Cikti (AY = HEDEF_AY):
  cikti/aday_kampanyalar_{AY}_istanbul.csv  her satir bir aday: urun x gecmiste kullanilmis barem listesi x baslangic x sure
  cikti/urun_ozet_{AY}_istanbul.csv         urun basina N_i (kampanyasiz ay satisi), S_i (son stok), en iyi aday, guvenilirlik
  cikti/barem_paylari_istanbul.csv          bir barem listesi aktifken eczanelerin hangi siparis tipini sectigi (kutu payi)
  cikti/tahmin_raporu_{AY}_istanbul.txt     ozet (bunu gonder)

Her aday TEK BASINA degerlendirilir (o ay o urunde sadece bu kampanya yapilsa). Ayni anda kac kampanya
yapilabilecegi (Cmax), stok (S_i) ve MF butcesi LP'nin kisitlaridir.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ayarlar import BOLGE, OUT, tatiller  # noqa: E402
from ozellikler import (BAZ_MIN_GUN, BAZ_PENCERE_GUN, MENU_KOL, TEPKI_CEKIM, ay_menusu, baz_tablosu,  # noqa: E402
                        aykiri_olaylar, mevsim_farki_tablosu, ozellik_ekle, sakin_gun, tepki_olaylari, tepki_tarihte)

# ----------------------------------------------------------------------------- AYARLAR
HEDEF_AY = "2026-01"            # planlanacak ay (verinin bittigi aydan sonraki ay)
SURELER = None                  # None: her marka icin GECMISTE KULLANDIGI kisa kampanya sureleri (hic yoksa genelde en sik 2 sure).
                                # Tum markalara ayni sureleri denemek icin liste verin, ornek [3, 4, 5]
SONRASI_GUN = 7                 # kampanya sonrasi etkinin izlendigi gun sayisi (modelle ayni)
YUKSEK_HATA_ESIGI = 0.25        # urunun testteki aylik hatasi bundan buyukse "yuksek oynaklik"
DUSUK_HACIM = 5                 # gunluk normal satis bundan azsa "dusuk hacim"
YENI_URUN_GUN = 90              # ilk satisi son bu kadar gun icindeyse "yeni urun"
SINIR_YUZDELIK = 0.50           # kampanya etkisi ust siniri: markanin ayni sureli gecmis kampanyalarinin MEDYANI (tipik kampanya)
TREND_TAVAN = 0.30              # trend senaryosunda yillik artis/azalis en fazla bu kadar (asiri uclar sinirlanir)
ARALIK_GENISLEME = 0.10         # hedef ay veri sonundan her ay uzaklastiginda hata payi bu oranda buyur

ap = argparse.ArgumentParser()
ap.add_argument("--ay", default=HEDEF_AY, help="planlanacak ay, ornek 2026-01")
ap.add_argument("--ilac", nargs="*", default=None, help="ilac/urun adlari (bos = tum urunler)")
ap.add_argument("--secenek", type=int, default=5, help="ilac basina gosterilecek en iyi secenek sayisi")
ap.add_argument("--senaryo", choices=["sabit", "trend"], default="sabit", help="satis seviyesi senaryosu")
ap.add_argument("--elle", default="", help='marka carpanlari, ornek "BİKTARVY=1.2,LAMPİT=0.9"')
ap.add_argument("--etiket", default="", help="sorgu cikti dosyalarinin adi (arayuz icin); bos = ilac adlarindan")
ARG = ap.parse_args()
HEDEF_AY = ARG.ay
RESMI_TATIL, ARIFE, _eksik_yil = tatiller(range(2024, int(HEDEF_AY[:4]) + 2))

rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


# ----------------------------------------------------------------------------- GIRDILER
bilgi = json.load(open(f"{OUT}/model_bilgi_{BOLGE}.json", encoding="utf-8"))
OZ = bilgi["ozellikler"]
MEVSIM_OFSET = bool(bilgi.get("mevsim_ofset", False))
model = xgb.XGBRegressor()
model.load_model(f"{OUT}/model_{BOLGE}.json")

p0 = pd.read_csv(f"{OUT}/panel_urun_gun_{BOLGE}.csv", parse_dates=["Tarih"], low_memory=False)
kg = pd.read_csv(f"{OUT}/kampanya_gunluk.csv", parse_dates=["Tarih", "pencere_bas"])
son_tarih = p0["Tarih"].max()
ay_bas = pd.Timestamp(f"{HEDEF_AY}-01")
ay_son = ay_bas + pd.offsets.MonthEnd(0)
ufuk = (ay_bas.to_period("M") - son_tarih.to_period("M")).n
if ufuk > 2:
    log(f"NOT: {HEDEF_AY}, verinin bittigi aydan {ufuk} ay sonra. Kampanya onerileri (liste, gun, sure) gecerlidir; kutu "
        f"sayilari '{ARG.senaryo}' senaryosuna dayanir ve genis bir aralikla verilir. Yeni veri eklenirse (guncelle.py) daralir.")
if int(HEDEF_AY[:4]) in _eksik_yil:
    log(f"UYARI: {HEDEF_AY[:4]} icin dini bayram tarihleri tatiller.csv'de yok (sadece sabit tatiller var).")
if ay_bas <= son_tarih:
    log(f"UYARI: {HEDEF_AY} verinin icinde ({son_tarih.date()}'e kadar veri var). Bu bir geriye donuk deneme olur.")
log(f"Hedef ay: {HEDEF_AY} | veri sonu: {son_tarih.date()} | model ozellikleri: {len(OZ)} | secilen yontem: {bilgi['secilen_yontem']}")
if bilgi.get("secilen_yontem") != "model":
    log("NOT: 04 'model' disinda bir yontem secti; bu tablo yine de model ile uretiliyor.")

pa = ozellik_ekle(p0, baz_tablosu(p0), ay_menusu(p0))   # gecmis icin baz ve tepki hesaplari

# ----------------------------------------------------------------------------- 1) URUN LISTESI VE NORMAL SEVIYE (baz)
# Hedef aydan onceki son 8 hafta (yoksa tum gecmis) sakin gun ortalamasi - 04'teki baz ile ayni kural
d = p0[p0["Tarih"] < ay_bas].copy()
d["sakin_satis"] = d["AnaMal"].where(sakin_gun(d))
son8 = d[d["Tarih"] > d["Tarih"].max() - pd.Timedelta(days=BAZ_PENCERE_GUN)]
b1 = son8.groupby("Urun")["sakin_satis"].agg(["mean", "count"])
b2 = d.groupby("Urun")["sakin_satis"].agg(["mean", "count"])
urunler = d.groupby(["Urun", "Marka"]).agg(ilk_satis=("ilk_satis", "first"), son_satis=("son_satis", "first")).reset_index()
urunler["ilk_satis"] = pd.to_datetime(urunler["ilk_satis"])
urunler["son_satis"] = pd.to_datetime(urunler["son_satis"])
urunler["baz"] = urunler["Urun"].map(b1["mean"].where(b1["count"] >= BAZ_MIN_GUN))
urunler["baz_kaynagi"] = np.where(urunler["baz"].notna(), "son_8_hafta", "tum_gecmis")
urunler["baz"] = urunler["baz"].fillna(urunler["Urun"].map(b2["mean"].where(b2["count"] >= 3)))
urunler.loc[urunler["baz"].isna(), "baz_kaynagi"] = "yok"
# Piyasadan cekilmis urunleri cikar (son 30 gunde hic satis yok)
cekilmis = urunler["son_satis"] < son_tarih - pd.Timedelta(days=30)
log(f"Urun: {len(urunler)} | piyasadan cekilmis (son 30 gunde satis yok) cikarildi: {int(cekilmis.sum())}")
urunler = urunler[~cekilmis].copy()


def norm(x):
    tr = str.maketrans("İIıiŞşĞğÜüÖöÇç", "IIIISSGGUUOOCC")
    return " ".join(str(x).translate(tr).upper().split())


urunler["baz"] = urunler["baz"].fillna(0.05).clip(lower=0.05)

# Marka kampanya tepkisi: tum gecmis kampanyalar (hedef aydan once biten her sey)
tepki = tepki_tarihte(tepki_olaylari(pa[pa["Tarih"] < ay_bas]), ay_bas)   # 04 ile ayni kural (gecmis kampanyalarin medyani)
urunler["tepki_log"] = urunler["Marka"].map(tepki).fillna(0.0)

# Ayin normal barem listesi: en son ayin normal listesi (hedef ayda kampanya takvimi henuz yok)
am = ay_menusu(p0[p0["Tarih"] < ay_bas]).sort_values("Ay").groupby("Urun").tail(1).drop(columns="Ay")
urunler = urunler.merge(am, on="Urun", how="left")

# ----------------------------------------------------------------------------- 1b) SEVIYE DUZELTMESI (ay, senaryo, elle)
son_per = son_tarih.to_period("M")
hedef_per = ay_bas.to_period("M")
urunler["mevsim_farki"] = 0.0
if MEVSIM_OFSET:                  # 2+ yil veri: marka bazinda mevsim endeksi (04 testte faydali buldu)
    mf = mevsim_farki_tablosu(pa[pa["Tarih"] < ay_bas], [HEDEF_AY], baz_aylari=lambda H: [son_per, son_per - 1])
    urunler["mevsim_farki"] = urunler["Marka"].map(mf.set_index("Marka")["mevsim_farki"]).fillna(0.0)
    urunler["ay_carpani"] = 1.0
    ay_kaynak = "model (marka bazinda mevsim)"
else:                             # tek yil: pazar geneli aylik endeks
    urunler["ay_carpani"] = 1.0
    ay_kaynak = "yok (mevsim_endeksi dosyasi bulunamadi)"
    yol = f"{OUT}/mevsim_endeksi_{BOLGE}.csv"
    if os.path.exists(yol):
        me = pd.read_csv(yol)
        pz = me[me["Marka"] == "_PAZAR_"].set_index("takvim_ay")["endeks"]
        if all(m_ in pz.index for m_ in [hedef_per.month, son_per.month, (son_per - 1).month]):
            c = pz[hedef_per.month] / np.mean([pz[son_per.month], pz[(son_per - 1).month]])
            urunler["ay_carpani"] = c
            ay_kaynak = f"pazar geneli endeks ({hedef_per.month}. ay / son 2 ay = x{c:.3f})"
trend = {}
if ARG.senaryo == "trend" and os.path.exists(f"{OUT}/mevsimsellik_sonuc.csv"):
    ms = pd.read_csv(f"{OUT}/mevsimsellik_sonuc.csv")
    ms = ms[ms["sonuc"].astype(str).str.contains("trend var") & ms["trend_yillik_%"].notna()]
    trend = {r["Marka"]: float(np.clip(r["trend_yillik_%"] / 100, -TREND_TAVAN, TREND_TAVAN)) for _, r in ms.iterrows()}
urunler["trend_carpani"] = urunler["Marka"].map(lambda b: (1 + trend.get(b, 0.0)) ** (max(ufuk, 0) / 12))
elle = {}
for parca in [x for x in ARG.elle.split(",") if "=" in x]:
    k, v = parca.split("=")
    elle[norm(k)] = float(v)
urunler["elle_carpan"] = urunler["Marka"].map(lambda b: elle.get(norm(b), 1.0))
urunler["seviye_carpani"] = urunler["ay_carpani"] * urunler["trend_carpani"] * urunler["elle_carpan"]
CARPAN = urunler.set_index("Urun")["seviye_carpani"].to_dict()
log(f"Seviye: son 8 hafta x ay duzeltmesi [{ay_kaynak}] x senaryo [{ARG.senaryo}"
    + (f": {', '.join(f'{b} %{100*t:+.0f}/yil' for b, t in trend.items())}" if trend else "") + "]"
    + (f" x elle [{ARG.elle}]" if elle else ""))
urunler_tum = urunler.copy()

if ARG.ilac:
    sec = pd.Series(False, index=urunler.index)
    for q in ARG.ilac:
        m = urunler["Urun"].map(norm).str.contains(norm(q), regex=False)
        if not m.any():
            oneri = [u for u in urunler["Urun"] if norm(q)[:4] in norm(u)][:8]
            log(f"BULUNAMADI: '{q}'. Benzer urunler: {oneri if oneri else 'yok'}"
                + (" (piyasadan cekilmis olabilir)" if norm(q) in " ".join(map(norm, d["Urun"].unique())) else ""))
        sec |= m
    if not sec.any():
        sys.exit("Hicbir ilac bulunamadi.")
    urunler = urunler[sec].copy()
    log(f"Sorgu: {', '.join(urunler['Urun'])}")

# ----------------------------------------------------------------------------- 2) TAKVIM (hedef ay + sonrasi icin 10 gun)
gunler = pd.date_range(ay_bas, ay_son + pd.Timedelta(days=SONRASI_GUN + 3), freq="D")
C = pd.DataFrame({"Tarih": gunler})
C["haftanin_gunu"] = C["Tarih"].dt.day_of_week
C["ayin_gunu"] = C["Tarih"].dt.day
C["donem_no"] = pd.cut(C["ayin_gunu"], [0, 10, 20, 31], labels=[1, 2, 3]).astype(int)
C["resmi_tatil"] = C["Tarih"].isin(RESMI_TATIL).astype(int)
C["arife"] = C["Tarih"].isin(ARIFE).astype(int)
C["is_gunu"] = ((C["haftanin_gunu"] < 5) & (C["resmi_tatil"] == 0)).astype(int)
C["Ay"] = C["Tarih"].dt.strftime("%Y-%m")
C["ayin_kacinci_is_gunu"] = C.groupby("Ay")["is_gunu"].cumsum() * C["is_gunu"]
tam_ay = pd.date_range(ay_bas, ay_bas + pd.offsets.MonthEnd(2), freq="D")   # sonraki ayin son is gunu icin
isg = pd.Series(tam_ay[(tam_ay.day_of_week < 5) & ~tam_ay.isin(RESMI_TATIL)])
C["ayin_son_is_gunu"] = C["Tarih"].isin(isg.groupby(isg.dt.to_period("M")).max().values).astype(int)
C["gun_idx"] = np.arange(len(C))
ay_ici = C["Tarih"] <= ay_son
if not C.loc[ay_ici & C["Tarih"].dt.year.gt(RESMI_TATIL.year.max())].empty:
    log("UYARI: hedef ayin yili icin resmi tatil listesi yok; 05'teki RESMI_TATIL listesine ekleyin.")


def tahmin(df):
    X = df.copy()
    for c in ["stoksuz_payi_dun", "stoksuz_payi_7g"]:        # stok ozellikleri secildiyse: stok sorunu yok
        X[c] = 0.0
    if "stok_karsilama_gun" in OZ:
        ref = bilgi.get("stok_karsilama_ref", {"urun": {}, "genel": 30})
        X["stok_karsilama_gun"] = X["Urun"].map(ref["urun"]).fillna(ref["genel"])
    for c in OZ:                      # sartli ozellikler (mevsim/muadil) 05'in sonraki surumunde hesaplanacak
        if c not in X:
            X[c] = 0.0
    marj = X["log_baz"] + (X["mevsim_farki"] if MEVSIM_OFSET else 0.0)
    y = model.predict(X[OZ], base_margin=marj)
    k = X["Urun"].map(CARPAN).fillna(1.0).to_numpy()
    return y * k


def kampanyasiz_satirlar(u):
    """u: urun tablosu -> urun x gun, hicbir ozel kampanya yok."""
    X = u[["Urun", "Marka", "baz", "tepki_log", "mevsim_farki"] + [f"ay_{c}" for c in MENU_KOL]].merge(C, how="cross")
    X["muadil_kampanyada"] = 0
    X["log_baz"] = np.log(X["baz"])
    for c in ["ozel_kampanya", "kampanya_gun_no", "kampanya_sure", "kampanya_sonrasi_7g", "ozel_kampanyali_marka_sayisi"]:
        X[c] = 0
    for c in MENU_KOL:
        X[f"fark_{c}"] = 0.0
    X["kampanya_tepkisi"] = 0.0
    return X


# ----------------------------------------------------------------------------- 3) KAMPANYASIZ SENARYO -> N_i
B = kampanyasiz_satirlar(urunler)
B["tahmin"] = tahmin(B)
taban = B.pivot(index="Urun", columns="gun_idx", values="tahmin")          # urun x gun kampanyasiz tahmin
urunler["N_i_kampanyasiz_ay"] = urunler["Urun"].map(B[B["Tarih"] <= ay_son].groupby("Urun")["tahmin"].sum())

# Son bilinen stok (S_i): panelde stok_dun = onceki gun kapanisi -> son gunun degeri
sk = p0.sort_values("Tarih").groupby("Urun").tail(1).set_index("Urun")
urunler["S_i_son_stok"] = urunler["Urun"].map(sk["stok_dun"])
urunler["stok_tarihi"] = (son_tarih - pd.Timedelta(days=1)).date()

# ----------------------------------------------------------------------------- 4) GECMISTE KULLANILMIS BAREM LISTELERI
kg = kg[kg["Tarih"] < ay_bas]
menuler = (kg.groupby(["Urun", "menu_str"])
           .agg(**{c: (c, "first") for c in MENU_KOL},
                gun_sayisi=("Tarih", "nunique"),
                son_kullanim=("Tarih", "max"))
           .reset_index())
ozel_say = (kg[kg["ozel_kampanya"] == 1].groupby(["Urun", "menu_str"])["pencere_bas"].nunique()
            .rename("ozel_kampanya_sayisi"))
menuler = menuler.merge(ozel_say, on=["Urun", "menu_str"], how="left").fillna({"ozel_kampanya_sayisi": 0})

# MF orani (MF / AnaMal) bu barem listesi aktifken gercekte ne olmus? Yoksa listenin ortalama iskontosundan.
pm = p0[(p0["Tarih"] < ay_bas) & p0["menu_str"].notna()]
mfo = pm.groupby(["Urun", "menu_str"])[["AnaMal", "MF"]].sum()
mfo = (mfo["MF"] / mfo["AnaMal"].replace(0, np.nan)).rename("mf_orani_gercek")
menuler = menuler.merge(mfo, on=["Urun", "menu_str"], how="left")
menuler["mf_orani"] = menuler["mf_orani_gercek"].fillna(menuler["ort_iskonto"] / (1 - menuler["ort_iskonto"]).clip(lower=0.05))
menuler["mf_kaynagi"] = np.where(menuler["mf_orani_gercek"].notna(), "gecmis_siparis", "barem_ortalamasi")
# Normal listenin MF orani (kampanyasiz senaryoda da MF veriliyor, cunku her gun bir liste aktif)
son_normal = (kg[kg["ozel_kampanya"] == 0].sort_values("Tarih").groupby("Urun").tail(1)[["Urun", "menu_str"]]
              .rename(columns={"menu_str": "normal_menu"}))
urunler = urunler.merge(son_normal, on="Urun", how="left")
urunler = urunler.merge(menuler[["Urun", "menu_str", "mf_orani"]].rename(columns={"menu_str": "normal_menu", "mf_orani": "mf_orani_normal"}),
                        on=["Urun", "normal_menu"], how="left")
urunler["mf_orani_normal"] = urunler["mf_orani_normal"].fillna(0.0)

# ----------------------------------------------------------------------------- 5) ADAYLAR
kisa_pen = kg[kg["kisa_kampanya"] == 1].drop_duplicates(["Marka", "pencere_bas"])
ksa = kisa_pen["pencere_sure"].value_counts()
genel_sure = sorted(int(x) for x in ksa.head(2).index) or [3, 4]
if SURELER is None:
    # Model hic gormedigi kampanya surelerini tahmin edemez (gunluk etkiyi uzun pencereye aynen tasir) -> sadece
    # markanin gecmiste kullandigi sureler; "sadece gecmiste kullanilmis barem listeleri" kuralinin sure karsiligi.
    marka_sure = kisa_pen.groupby("Marka")["pencere_sure"].apply(lambda x: sorted({int(v) for v in x}))
    izinli_sure = pd.DataFrame([(b, s_) for b in urunler["Marka"].unique() for s_ in marka_sure.get(b, genel_sure)],
                               columns=["Marka", "sure"])
    SURELER = sorted(izinli_sure["sure"].unique())
    log("Kampanya sureleri: her marka icin gecmiste kullandigi sureler (hic kisa kampanyasi olmayan markalara "
        f"genelde en sik {genel_sure} gun). Ornek: " + "; ".join(f"{b}: {marka_sure.get(b, genel_sure)}"
                                                               for b in list(urunler["Marka"].unique())[:6]))
else:
    izinli_sure = pd.DataFrame([(b, s_) for b in urunler["Marka"].unique() for s_ in SURELER], columns=["Marka", "sure"])
    log(f"Denenecek kampanya sureleri (gun): {SURELER}")
basla = C[ay_ici & (C["is_gunu"] == 1) & (C["ayin_son_is_gunu"] == 0) & (C["arife"] == 0)][["Tarih", "gun_idx"]]
bs = basla.merge(pd.DataFrame({"sure": SURELER}), how="cross")
bs = bs[bs["Tarih"] + pd.to_timedelta(bs["sure"] - 1, unit="D") <= ay_son]     # pencere ay icinde bitsin

A = (urunler[["Urun", "Marka"]].merge(menuler[["Urun", "menu_str"] + MENU_KOL + ["ozel_kampanya_sayisi", "mf_orani", "mf_kaynagi", "gun_sayisi"]], on="Urun")
     .merge(bs.rename(columns={"Tarih": "baslangic"}), how="cross"))
A = A.merge(izinli_sure, on=["Marka", "sure"], how="inner").reset_index(drop=True)

# --- KAMPANYA ETKISI UST SINIRI: model ne derse desin, bir kampanyanin is gunu basina satisi normal seviyenin
#     "markanin ayni sureli gecmis kampanyalarinda gorulen" katini asamaz (aykiri kampanyalar haric).
#     Sure gruplari: kisa (<=5 gun) / uzun (>5 gun). Markanin o grupta kampanyasi yoksa tum kampanyalari,
#     hic yoksa tum markalarin kampanyalari kullanilir.
_g = pa[(pa["Tarih"] < ay_bas) & (pa["ozel_kampanya"] == 1) & (pa["is_gunu"] == 1)].copy()
_g["olay"] = _g["Tarih"] - pd.to_timedelta(_g["pencere_gun_no"].fillna(1) - 1, unit="D")
_ayk = aykiri_olaylar(pa[pa["Tarih"] < ay_bas])
_ayk_set = set(zip(_ayk["Marka"], pd.to_datetime(_ayk["olay"])))
_e = _g.groupby(["Marka", "olay"]).agg(y=("AnaMal", "sum"), b=("baz", "sum"), sure=("pencere_sure", "max")).reset_index()
_e = _e[np.array([(m, o) not in _ayk_set for m, o in zip(_e["Marka"], _e["olay"])], dtype=bool) & (_e["b"] > 0).to_numpy()]
_e["kat"] = (_e["y"] / _e["b"]).clip(lower=1.0)
_e["grup"] = np.where(_e["sure"] <= 5, "kisa", "uzun")
q = SINIR_YUZDELIK
SINIR_MG = _e.groupby(["Marka", "grup"])["kat"].quantile(q).to_dict()
SINIR_M = _e.groupby("Marka")["kat"].quantile(q).to_dict()
SINIR_G = float(_e["kat"].quantile(q)) if len(_e) else 2.0
A["sinir_kat"] = [SINIR_MG.get((m, "kisa" if s_ <= 5 else "uzun"), SINIR_M.get(m, SINIR_G))
                  for m, s_ in zip(A["Marka"], A["sure"])]
A["aday_id"] = np.arange(len(A))
log(f"Aday sayisi: {len(A):,} ({A['Urun'].nunique()} urun x gecmis barem listeleri x {len(basla)} baslangic gunu x markanin sureleri)")

UR_COLS = ["Urun", "Marka", "baz", "tepki_log", "mevsim_farki"] + [f"ay_{c}" for c in MENU_KOL]
C_ = C.drop(columns="Tarih")


def aday_satirlari(A):
    """Bir grup aday icin pencere + sonraki 7 gunun gunluk tahmin satirlari (tahmin=kampanyali, taban=kampanyasiz)."""
    uzun = A[["aday_id", "Urun", "gun_idx", "sure"] + MENU_KOL].loc[A.index.repeat(A["sure"] + SONRASI_GUN)].copy()
    uzun["k"] = uzun.groupby("aday_id").cumcount()                       # 0.. sure+6
    uzun["gun"] = uzun["gun_idx"] + uzun["k"]
    uzun = uzun[uzun["gun"] < len(C)]
    X = (uzun.merge(urunler[UR_COLS], on="Urun", how="left")
         .merge(C_, left_on="gun", right_on="gun_idx", how="left", suffixes=("", "_c")))
    pencere = (X["k"] < X["sure"]).to_numpy()
    X["log_baz"] = np.log(X["baz"])
    X["ozel_kampanya"] = pencere.astype(int)
    X["kampanya_gun_no"] = np.where(pencere, X["k"] + 1, 0)
    X["kampanya_sure"] = np.where(pencere, X["sure"], 0)
    X["kampanya_sonrasi_7g"] = (~pencere).astype(int)
    X["ozel_kampanyali_marka_sayisi"] = pencere.astype(int)     # aday tek basina degerlendirilir
    X["kampanya_tepkisi"] = np.where(pencere, X["tepki_log"], 0.0)
    for c in MENU_KOL:
        X[f"fark_{c}"] = np.where(pencere, X[c] - X[f"ay_{c}"].fillna(X[c]), 0.0)
    X["tahmin"] = tahmin(X)
    X["taban"] = taban.reindex(X["Urun"]).to_numpy()[np.arange(len(X)), X["gun"].to_numpy()]
    X["muadil_kampanyada"] = 0
    X["pencere"] = pencere
    # ust sinir: pencere is gunlerinde tahmin / kampanyasiz <= sinir_kat
    w = X["pencere"] & (X["is_gunu"] == 1)
    gw = X[w].groupby("aday_id")[["tahmin", "taban"]].sum()
    sinir = A.set_index("aday_id")["sinir_kat"].reindex(gw.index)
    olcek = (sinir * gw["taban"] / gw["tahmin"].clip(lower=1e-9)).clip(upper=1.0)
    X["olcek"] = np.where(X["pencere"], X["aday_id"].map(olcek).fillna(1.0), 1.0)
    X["tahmin"] = X["tahmin"] * X["olcek"]
    return X


def aday_hesapla(A):
    """Bir grup aday icin toplamlar (bellek icin parca parca cagrilir)."""
    X = aday_satirlari(A)
    g = X.groupby(["aday_id", "pencere"])[["tahmin", "taban"]].sum().unstack("pencere").fillna(0)
    A["kampanyali_satis"] = A["aday_id"].map(g[("tahmin", True)])
    A["kampanyasiz_satis_pencere"] = A["aday_id"].map(g[("taban", True)])
    A["sinira_takildi"] = A["aday_id"].map(X[X["pencere"]].groupby("aday_id")["olcek"].min() < 0.999).fillna(False)
    return A[["aday_id", "kampanyali_satis", "kampanyasiz_satis_pencere", "sinira_takildi"]].assign(
        sonrasi_7g_kayip=A["aday_id"].map(g[("taban", False)] - g[("tahmin", False)]).fillna(0).to_numpy())


PARCA = 20000
sonuc = pd.concat([aday_hesapla(A.iloc[i:i + PARCA].copy()) for i in range(0, len(A), PARCA)])
A = A.merge(sonuc, on="aday_id", how="left")
A["ek_satis"] = A["kampanyali_satis"] - A["kampanyasiz_satis_pencere"]
A["net_ek_satis"] = A["ek_satis"] - A["sonrasi_7g_kayip"]
A = A.merge(urunler[["Urun", "N_i_kampanyasiz_ay", "S_i_son_stok", "mf_orani_normal", "baz"]], on="Urun", how="left")
A["ay_toplam_tahmin"] = A["N_i_kampanyasiz_ay"] + A["net_ek_satis"]

# Muadil etkisi: A'nin kampanyasi, 03'te anlamli bulunan muadil B'lerin satisini dusuruyorsa (model bunu ogrendiyse)
A["muadil_kaybi"] = 0.0
ciftler = bilgi.get("muadil_ciftleri", {})
if "muadil_kampanyada" in OZ and ciftler:
    kayip_marka = {}
    for b, alar in ciftler.items():
        ub = urunler_tum[urunler_tum["Marka"] == b]
        if ub.empty:
            continue
        X0 = kampanyasiz_satirlar(ub)
        X1 = X0.assign(muadil_kampanyada=1)
        fark = pd.Series(tahmin(X0) - tahmin(X1), index=X0.index).groupby(X0["gun_idx"]).sum()
        fark = fark.reindex(range(len(C)), fill_value=0).to_numpy()
        for a_ in alar:
            kayip_marka[a_] = kayip_marka.get(a_, 0) + fark
    for a_, v in kayip_marka.items():
        cs = np.concatenate([[0.0], np.cumsum(v)])
        sec = A["Marka"] == a_
        bas_i = A.loc[sec, "gun_idx"].to_numpy()
        A.loc[sec, "muadil_kaybi"] = cs[bas_i + A.loc[sec, "sure"].to_numpy()] - cs[bas_i]
    log("Muadil etkisi hesaba katildi: " + ", ".join(f"{a_} kampanyasi -> {b} satisini dusurur"
                                                     for b, alar in ciftler.items() for a_ in alar))
A["net_ek_satis_muadil_dahil"] = A["net_ek_satis"] - A["muadil_kaybi"]
A["kampanya_mf"] = A["kampanyali_satis"] * A["mf_orani"]
A["ek_mf"] = A["kampanya_mf"] - A["kampanyasiz_satis_pencere"] * A["mf_orani_normal"]
A["sure_gecmiste_kac_kez"] = A["sure"].map(ksa).fillna(0).astype(int)   # tum urunlerde bu surede kac kisa kampanya
A["bitis"] = A["baslangic"] + pd.to_timedelta(A["sure"] - 1, unit="D")
A["baslangic_gunu"] = A["baslangic"].dt.day_name(locale=None).map(
    {"Monday": "Pzt", "Tuesday": "Sal", "Wednesday": "Car", "Thursday": "Per", "Friday": "Cum"})

# ----------------------------------------------------------------------------- 6) GUVENILIRLIK
hata = {}
if os.path.exists(f"{OUT}/test_tahminleri_{BOLGE}.csv"):
    T = pd.read_csv(f"{OUT}/test_tahminleri_{BOLGE}.csv")
    a = T.groupby(["Urun", "Ay"])[["AnaMal", "model"]].sum()
    a["e"] = (a["model"] - a["AnaMal"]).abs()
    s = a.groupby(level="Urun")[["e", "AnaMal"]].sum()
    hata = (s["e"] / s["AnaMal"].replace(0, np.nan)).to_dict()
urunler["test_aylik_hata_%"] = (100 * urunler["Urun"].map(hata)).round(1)
mev = {}
if os.path.exists(f"{OUT}/mevsimsellik_sonuc.csv"):
    mev = pd.read_csv(f"{OUT}/mevsimsellik_sonuc.csv").set_index("Marka")["sonuc"].to_dict()
urunler["mevsim_etiketi(03)"] = urunler["Marka"].map(mev)


def isaretler(r):
    i = []
    if r["ilk_satis"] > son_tarih - pd.Timedelta(days=YENI_URUN_GUN) or r["baz_kaynagi"] != "son_8_hafta":
        i.append("yeni/gecmisi kisa urun")
    if r["baz"] < DUSUK_HACIM:
        i.append("dusuk hacim")
    if pd.notna(r["test_aylik_hata_%"]) and r["test_aylik_hata_%"] > 100 * YUKSEK_HATA_ESIGI:
        i.append("yuksek oynaklik")
    if isinstance(r["mevsim_etiketi(03)"], str) and ("duzensiz" in r["mevsim_etiketi(03)"] or "MEVSIMSEL" in r["mevsim_etiketi(03)"]):
        i.append(r["mevsim_etiketi(03)"])
    return "; ".join(i) if i else "iyi"


urunler["guvenilirlik"] = urunler.apply(isaretler, axis=1)
# Hata payi: urunun testteki aylik hatasi (yoksa tum urunlerin medyani), ay uzaklastikca genisler
genel_hata = np.nanmedian(list(hata.values())) if hata else 0.25
h = (urunler["Urun"].map(hata).fillna(genel_hata) * (1 + ARALIK_GENISLEME * max(ufuk - 1, 0))).clip(0.05, 0.9)
urunler["hata_payi_%"] = (100 * h).round(0)
urunler["N_i_alt"] = (urunler["N_i_kampanyasiz_ay"] * (1 - h)).round(0)
urunler["N_i_ust"] = (urunler["N_i_kampanyasiz_ay"] * (1 + h)).round(0)
_h = A["Urun"].map(dict(zip(urunler["Urun"], h)))
A["ay_toplam_alt"] = A["ay_toplam_tahmin"] * (1 - _h)
A["ay_toplam_ust"] = A["ay_toplam_tahmin"] * (1 + _h)
A["senaryo"] = ARG.senaryo + (f" + elle({ARG.elle})" if elle else "")
A = A.merge(urunler[["Urun", "guvenilirlik", "test_aylik_hata_%"]], on="Urun", how="left")
A["liste_notu"] = np.where(A["ozel_kampanya_sayisi"] > 0, "kisa kampanyada denenmis",
                           "sadece normal liste olarak kullanilmis (kisa kampanya etkisi belirsiz)")

# ----------------------------------------------------------------------------- 7) BAREM SECIM PAYLARI
O = pd.read_csv(f"{OUT}/istanbul_ana_tablo_temiz.csv", parse_dates=["SatisTarihi"], low_memory=False,
                usecols=["SatisTarihi", "Urun", "AnaMal", "MF"])
O = O.merge(kg[["Urun", "Tarih", "menu_str"]], left_on=["Urun", "SatisTarihi"], right_on=["Urun", "Tarih"], how="inner")
O["siparis_tipi"] = O["AnaMal"].astype(int).astype(str) + "+" + O["MF"].astype(int).astype(str)
bp = O.groupby(["Urun", "menu_str", "siparis_tipi"]).agg(kutu=("AnaMal", "sum"), mf=("MF", "sum"), siparis=("AnaMal", "size")).reset_index()
bp["kutu_payi_%"] = (100 * bp["kutu"] / bp.groupby(["Urun", "menu_str"])["kutu"].transform("sum")).round(1)
bp = bp.sort_values(["Urun", "menu_str", "kutu"], ascending=[True, True, False])
bp = bp[bp.groupby(["Urun", "menu_str"]).cumcount() < 10]

# ----------------------------------------------------------------------------- 8) KAYDET
kol = ["Urun", "Marka", "menu_str", "baslangic", "baslangic_gunu", "sure", "bitis",
       "kampanyali_satis", "kampanyasiz_satis_pencere", "ek_satis", "sonrasi_7g_kayip", "net_ek_satis",
       "muadil_kaybi", "net_ek_satis_muadil_dahil",
       "N_i_kampanyasiz_ay", "ay_toplam_tahmin", "ay_toplam_alt", "ay_toplam_ust", "S_i_son_stok", "mf_orani", "mf_kaynagi", "kampanya_mf", "ek_mf",
       "ozel_kampanya_sayisi", "liste_notu", "sure_gecmiste_kac_kez", "sinir_kat", "sinira_takildi", "guvenilirlik", "test_aylik_hata_%", "senaryo"]
A = A.sort_values(["Urun", "net_ek_satis_muadil_dahil", "ek_mf"], ascending=[True, False, True])   # esitlikte MF'i az olan once
for c in ["kampanyali_satis", "kampanyasiz_satis_pencere", "ek_satis", "sonrasi_7g_kayip", "net_ek_satis",
          "N_i_kampanyasiz_ay", "ay_toplam_tahmin", "kampanya_mf", "ek_mf", "muadil_kaybi",
          "net_ek_satis_muadil_dahil", "ay_toplam_alt", "ay_toplam_ust"]:
    A[c] = A[c].round(1)
A["mf_orani"] = A["mf_orani"].round(4)
A["baslangic"] = A["baslangic"].dt.date
A["bitis"] = A["bitis"].dt.date
if not ARG.ilac:
    A[kol].to_csv(f"{OUT}/aday_kampanyalar_{HEDEF_AY}_{BOLGE}.csv", index=False, encoding="utf-8-sig")

en_iyi = A.groupby("Urun").head(1).set_index("Urun")
urunler["en_iyi_aday"] = urunler["Urun"].map(
    en_iyi.apply(lambda r: f"{r['menu_str']} | {r['baslangic']} {r['baslangic_gunu']} | {r['sure']} gun", axis=1))
urunler["en_iyi_net_ek_satis"] = urunler["Urun"].map(en_iyi["net_ek_satis"])
uo = urunler[["Urun", "Marka", "baz", "baz_kaynagi", "N_i_kampanyasiz_ay", "N_i_alt", "N_i_ust", "hata_payi_%",
              "seviye_carpani", "ay_carpani", "trend_carpani", "elle_carpan", "S_i_son_stok", "stok_tarihi", "normal_menu",
              "mf_orani_normal", "en_iyi_aday", "en_iyi_net_ek_satis", "guvenilirlik", "test_aylik_hata_%", "mevsim_etiketi(03)"]].copy()
uo["baz"] = uo["baz"].round(2)
uo["N_i_kampanyasiz_ay"] = uo["N_i_kampanyasiz_ay"].round(1)

# ----------------------------------------------------------------------------- 8b) SORGU MODU: secilen ilaclar icin detay
if ARG.ilac:
    gun_ay = C[ay_ici][["Tarih", "gun_idx"]].copy()
    hbas = gun_ay["Tarih"] - pd.to_timedelta(gun_ay["Tarih"].dt.day_of_week, unit="D")
    kisa = ["Oca", "Sub", "Mar", "Nis", "May", "Haz", "Tem", "Agu", "Eyl", "Eki", "Kas", "Ara"][ay_bas.month - 1]
    gun_ay["hafta"] = [f"{max(h, ay_bas).day}-{min(h + pd.Timedelta(days=6), ay_son).day} {kisa}" for h in hbas]
    haftalar = list(dict.fromkeys(gun_ay["hafta"]))
    ad_ay = {1: "Ocak", 2: "Subat", 3: "Mart", 4: "Nisan", 5: "Mayis", 6: "Haziran", 7: "Temmuz", 8: "Agustos",
             9: "Eylul", 10: "Ekim", 11: "Kasim", 12: "Aralik"}[ay_bas.month]
    hafta_kayit, secim_kayit = [], []
    log(f"\n{'=' * 100}\n{ad_ay.upper()} {ay_bas.year} - SECILEN ILACLAR ICIN KAMPANYA SECENEKLERI\n{'=' * 100}")
    for u in urunler.sort_values("N_i_kampanyasiz_ay", ascending=False)["Urun"]:
        ur = urunler.set_index("Urun").loc[u]
        Au = A[A["Urun"] == u].sort_values(["net_ek_satis_muadil_dahil", "ek_mf"], ascending=[False, True])
        log(f"\n### {u}  |  kampanyasiz {ad_ay}: {ur['N_i_kampanyasiz_ay']:,.0f} kutu ({ur['N_i_alt']:,.0f}-{ur['N_i_ust']:,.0f})"
            f"  |  son stok: {ur['S_i_son_stok']:,.0f}"
            f"  |  normal liste: {ur['normal_menu']}  |  guvenilirlik: {ur['guvenilirlik']}"
            + (f" (testte aylik hata %{ur['test_aylik_hata_%']:.0f})" if pd.notna(ur['test_aylik_hata_%']) else ""))
        mk = ur["Marka"]
        log(f"  Kampanya etkisi ust siniri (markanin gecmis kampanyalarina gore, is gunu basina): "
            f"kisa (<=5 gun) x{SINIR_MG.get((mk, 'kisa'), SINIR_M.get(mk, SINIR_G)):.1f} | "
            f"uzun x{SINIR_MG.get((mk, 'uzun'), SINIR_M.get(mk, SINIR_G)):.1f}")
        # En iyi secenekler: ayni liste+baslangic tekrar etmesin diye her (liste, baslangic) icin en iyi sure
        top = Au.groupby(["menu_str", "baslangic"]).head(1).head(ARG.secenek).reset_index(drop=True)
        log(f"  En iyi {len(top)} secenek (net ek satisa gore):")
        log(f"  {'#':>2} {'barem listesi':34s} {'baslangic':>15s} {'sure':>5s} | {'ay toplami':>10s} {'net ek':>8s} {'ek MF':>7s}  not")
        for i, r in top.iterrows():
            not_ = [] if r["ozel_kampanya_sayisi"] > 0 else ["liste kisa kampanyada denenmemis"]
            if r["sure_gecmiste_kac_kez"] < 3:
                not_.append("bu sure gecmiste nadir")
            if r["sinira_takildi"]:
                not_.append(f"model daha yuksek dedi; gecmis kampanyalara gore sinirlandi (x{r['sinir_kat']:.1f})")
            if r["muadil_kaybi"] > 0.5:
                not_.append(f"muadil kaybi -{r['muadil_kaybi']:,.0f}")
            log(f"  {i+1:>2} {r['menu_str'][:34]:34s} {str(r['baslangic']):>11s} {r['baslangic_gunu']} {r['sure']:>4d}g | "
                f"{r['ay_toplam_tahmin']:>10,.0f} {r['net_ek_satis']:>+8,.0f} {r['ek_mf']:>+7,.0f}  {'; '.join(not_)}")
        # Hafta hafta: her hafta baslayan en iyi secenek
        log("  Hangi hafta baslarsa (o hafta baslayan en iyi secenek):")
        Au2 = Au.copy()
        Au2["hafta"] = Au2["baslangic"].map(dict(zip(gun_ay["Tarih"].dt.date, gun_ay["hafta"])))
        hb = Au2.groupby("hafta", sort=False).head(1).set_index("hafta").reindex(haftalar).dropna(subset=["menu_str"])
        for h, r in hb.iterrows():
            log(f"    {h:>10s}: {r['baslangic']} {r['baslangic_gunu']} {int(r['sure'])}g {r['menu_str'][:34]:34s} "
                f"net ek {r['net_ek_satis']:>+8,.0f} | ek MF {r['ek_mf']:>+6,.0f}")
        # Haftalik satis: kampanyasiz vs her haftanin en iyi secenegi
        Xs = aday_satirlari(A[A["aday_id"].isin(hb["aday_id"])].copy())
        taban_u = gun_ay.assign(satis=taban.loc[u].reindex(gun_ay["gun_idx"]).to_numpy())
        senaryo = {"kampanyasiz": taban_u.groupby("hafta", sort=False)["satis"].sum()}
        for h, r in hb.iterrows():
            gx = Xs[Xs["aday_id"] == r["aday_id"]].set_index("gun")["tahmin"]
            t = taban_u.copy()
            t["satis"] = t["gun_idx"].map(gx).fillna(t["satis"])
            senaryo[f"{h} basla"] = t.groupby("hafta", sort=False)["satis"].sum()
        H = pd.DataFrame(senaryo).reindex(haftalar)
        H.loc["AY TOPLAMI"] = H.sum()
        log("  Haftalik satis tahmini (kutu) - sutun: kampanya hangi hafta baslarsa:")
        log("    " + f"{'hafta':>10s} " + " ".join(f"{c:>14s}" for c in H.columns))
        for h, r in H.iterrows():
            log("    " + f"{h:>10s} " + " ".join(f"{v:>14,.0f}" for v in r))
        hafta_kayit.append(H.reset_index().rename(columns={"index": "hafta"}).assign(Urun=u))
        secim_kayit.append(top.assign(sira=range(1, len(top) + 1)))
    if len(urunler) > 1:
        en = A.groupby("Urun").head(1)
        log(f"\nHer ilacin 1 numarali secenegi birlikte yapilirsa: ay toplami {en['ay_toplam_tahmin'].sum():,.0f} kutu "
            f"(kampanyasiz {urunler['N_i_kampanyasiz_ay'].sum():,.0f}), net ek {en['net_ek_satis'].sum():+,.0f}, ek MF {en['ek_mf'].sum():+,.0f}")
        ak = en.sort_values("baslangic")
        cakisan = any(ak["baslangic"].iloc[i + 1] <= ak["bitis"].iloc[i] for i in range(len(ak) - 1))
        if cakisan:
            log("  Not: bu secenekler ayni gunlere denk geliyor. Ayni anda kampanya sinirini (Cmax) LP belirler;"
                " ayni gunlerde iki kampanyanin birbirini etkilemesi verimizde olculemedi (03: belirgin kanibalizasyon yok).")
    slug = ARG.etiket or "_".join(norm(q).replace(" ", "")[:12] for q in ARG.ilac
                    if urunler["Urun"].map(norm).str.contains(norm(q), regex=False).any())
    pd.concat(secim_kayit)[["sira"] + kol].to_csv(f"{OUT}/sorgu_{HEDEF_AY}_{slug}_secenekler.csv", index=False, encoding="utf-8-sig")
    pd.concat(hafta_kayit).round(0).to_csv(f"{OUT}/sorgu_{HEDEF_AY}_{slug}_haftalik.csv", index=False, encoding="utf-8-sig")
    uo.assign(sinir_kisa=uo["Marka"].map(lambda m: SINIR_MG.get((m, "kisa"), SINIR_M.get(m, SINIR_G))).round(2),
              senaryo=ARG.senaryo).to_csv(f"{OUT}/sorgu_{HEDEF_AY}_{slug}_ozet.csv", index=False, encoding="utf-8-sig")
    open(f"{OUT}/sorgu_{HEDEF_AY}_{slug}.txt", "w", encoding="utf-8").write("\n".join(rapor))
    print(f"\nKaydedildi: {OUT}/sorgu_{HEDEF_AY}_{slug}.txt, ..._secenekler.csv, ..._haftalik.csv")
    sys.exit(0)

uo.sort_values("N_i_kampanyasiz_ay", ascending=False).to_csv(f"{OUT}/urun_ozet_{HEDEF_AY}_{BOLGE}.csv", index=False, encoding="utf-8-sig")
bp.to_csv(f"{OUT}/barem_paylari_{BOLGE}.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------------------- 9) RAPOR
log(f"\n=== {HEDEF_AY} OZET ===")
log(f"Toplam kampanyasiz tahmin (tum urunler, N_i toplami): {urunler['N_i_kampanyasiz_ay'].sum():,.0f} kutu")
log(f"Guvenilirlik: " + ", ".join(f"{k}: {v}" for k, v in urunler["guvenilirlik"].value_counts().items()))
log(f"Barem listesi basina aday: {len(menuler)} (urun, liste) cifti; {int((menuler['ozel_kampanya_sayisi'] > 0).sum())} tanesi kisa kampanyada denenmis")

log("\nEn yuksek net ek satisli 15 aday (her urunden en iyisi):")
for u, r in en_iyi.sort_values("net_ek_satis", ascending=False).head(15).iterrows():
    log(f"  {u:20s} {r['menu_str'][:32]:32s} {r['baslangic']} {r['baslangic_gunu']} {r['sure']}g | "
        f"kampanyali {r['kampanyali_satis']:>8,.0f} vs {r['kampanyasiz_satis_pencere']:>8,.0f} | net ek {r['net_ek_satis']:>+8,.0f} | ek MF {r['ek_mf']:>7,.0f} | {r['guvenilirlik']}")

ornek = urunler.sort_values("N_i_kampanyasiz_ay", ascending=False)["Urun"].iloc[0]
log(f"\nOrnek - {ornek}: baslangic gunune gore en iyi net ek satis (her baslangic icin en iyi liste ve sure)")
o = A[A["Urun"] == ornek].sort_values("net_ek_satis", ascending=False).groupby("baslangic").head(1).sort_values("baslangic")
for _, r in o.iterrows():
    log(f"  {r['baslangic']} {r['baslangic_gunu']}: {r['sure']}g {r['menu_str'][:32]:32s} net ek {r['net_ek_satis']:>+8,.0f}")

log("\nLP icin: her urunden en fazla 1 aday secilir (ya da hic); kisitlar Cmax (ayni anda kampanya), S_i (stok), MF butcesi.")
log("Her aday tek basina degerlendirildi. 'sadece normal liste olarak kullanilmis' listelerin kisa kampanya etkisi belirsizdir.")
open(f"{OUT}/tahmin_raporu_{HEDEF_AY}_{BOLGE}.txt", "w", encoding="utf-8").write("\n".join(rapor))
print(f"\nKaydedildi: {OUT}/aday_kampanyalar_{HEDEF_AY}_{BOLGE}.csv, urun_ozet_{HEDEF_AY}_{BOLGE}.csv, barem_paylari_{BOLGE}.csv, tahmin_raporu_{HEDEF_AY}_{BOLGE}.txt")