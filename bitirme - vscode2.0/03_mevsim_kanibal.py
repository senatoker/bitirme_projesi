"""
ADIM 3 - MEVSIMSELLIK VE KANIBALIZASYON TESPITI (marka bazinda)
Once : 01_kampanya_takvimi.py ve 02_veri_hazirla.py
Sonra: python 03_mevsim_kanibal.py
Girdi: cikti/panel_urun_gun_istanbul.csv
Cikti: cikti/mevsimsellik_sonuc.csv, cikti/kanibalizasyon_sonuc.csv, cikti/mevsim_kanibal_raporu.txt
       cikti/mevsim_endeksi_istanbul.csv   marka x takvim ayi endeksi (+ "_PAZAR_" satirlari). 05 pazar endeksini,
                                           04 (veri 2+ yil olunca) marka endeksini kullanir.
       cikti/muadil_etkileri_istanbul.csv  "A kampanyadayken B anlamli dusuyor" ciftleri (04 ve 05 kullanir)
v3: cok yillik veri. Trend aylik zaman ekseninde, mevsim endeksi takvim ayina gore (yillarin ortalamasi) hesaplanir.

Neden marka bazinda? Ayni markanin ambalajlari hep ayni gun kampanyaya giriyor; ambalaj ici ayrim yapilamaz.

MEVSIMSELLIK: Kampanya, tatil ve stoksuzluk etkisini disarida birakmak icin sadece "sakin" gunler kullanilir
  (is gunu + ozel kampanya yok + kampanya sonrasi degil + stoksuzluk dusuk). Her ay icin bu gunlerin
  ortalamasi alinir. Urunun piyasaya girdigi/ciktigi yarim aylar kullanilmaz.
  - Kruskal-Wallis testi: aylar arasi fark gunluk dalgalanmadan buyuk mu?
  - Dogrusal trend ayrilir: surekli artis/azalis "mevsim" sayilmaz. Tek yillik veride kis = Ocak/Subat
    (yil basi) + Aralik (yil sonu); ikisi birlikte yuksekse bu bir U sekli -> trend degil mevsim isareti.

KANIBALIZASYON (3 kanit, birbirinden bagimsiz):
  1) Capraz kampanya etkisi: A ozel kampanyadayken (B degilken) B'nin satisi beklenene gore ne oluyor?
     B'nin o gunku satisi, tum pazarin o gunku hareketine gore duzeltilir (ay basi, Pazartesi gibi ortak etkiler gitsin).
  2) Pazara giris/cikis: A piyasadan cikinca / girince B'nin seviyesi degisti mi? (ornek: CİNVANTİ Nisan'da cikti)
  3) Haftalik pazar payi korelasyonu: A'nin payi artinca B'ninki azaliyor mu?
  + Tibbi bilgi: ayni tedavi grubundaki ciftler ayrica raporlanir (veri sonucundan bagimsiz).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:
    stats = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ayarlar import BOLGE, OUT  # noqa: E402

PANEL = f"{OUT}/panel_urun_gun_{BOLGE}.csv"
MIN_SAKIN_GUN = 8          # bir ayin hesaba girmesi icin gereken sakin gun sayisi
MIN_AY = 9                 # mevsimsellik icin gereken gecerli ay sayisi
MIN_B_HACIM = 3            # kanibalizasyonda etkilenen markanin gunluk ortalama satisi en az bu kadar olmali
FDR = 0.05                 # cok sayida cift test edildigi icin Benjamini-Hochberg duzeltmesi
ESIK_GENLIK = 1.4          # trendden arindirilmis en yuksek ay / en dusuk ay
DUSUK_HACIM = 5            # gunluk ortalamasi bunun altindaki markalarda aylik desen gurultudur
DUZENSIZ_GENLIK = 5        # en yuksek ay en dusugun 5 katindan fazlaysa: duzensiz/toplu alim, mevsim degil
os.makedirs(OUT, exist_ok=True)
rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


# Tibbi bilgi (marka isimlerinin gercek oldugu varsayimiyla; veri sonucuyla birlikte yorumlanir)
TEDAVI_GRUBU = {
    "APİDRA": "Diyabet - hizli etkili insulin", "FİASP": "Diyabet - hizli etkili insulin",
    "INVOKAMET": "Diyabet - metformin kombinasyonu", "JENTADUETO": "Diyabet - metformin kombinasyonu",
    "CİNVANTİ": "Bulanti (IV aprepitant)", "APONVİE": "Bulanti (IV aprepitant)",
    "BİKTARVY": "HIV", "STRİBİLD": "HIV", "RUKOBİA": "HIV", "NORVİRS": "HIV",
    "LEMTRADA": "Multipl skleroz", "PLEGRİDY": "Multipl skleroz",
    "AYVAKİT": "Sistemik mastositoz", "RYDAPT": "Sistemik mastositoz",
    "ALECENSA": "Akciger kanseri (ALK)", "TAGRİSSO": "Akciger kanseri (EGFR)",
    "OXERVATE": "Goz (norotrofik keratit)", "BESİVANCE": "Goz (bakteriyel konjonktivit)",
    "BREO": "Astim/KOAH", "COBENFY": "Sizofreni", "LEQSELVİ": "Alopesi", "NEMLUVİO": "Dermatoloji",
    "ORİAHNN": "Kadin sagligi", "SKYLA": "Kontrasepsiyon", "ZİLRETTA": "Diz osteoartriti",
    "KİMYRSA": "Antibiyotik (cilt enf.)", "CATHFLO": "Kateter acma", "PENTACEL": "Asi",
    "TRİPTODUR": "Erken ergenlik", "ENFAMİL": "Bebek mamasi", "AFİNİTOR": "Onkoloji",
    "GAZYVA": "Onkoloji (lenfoma)", "DANYELZA": "Onkoloji (noroblastom)", "LUTATHERA": "Onkoloji (NET)",
    "VYLOY": "Onkoloji (mide)", "NPLATE": "Hematoloji (ITP)", "UPLİZNA": "Noroloji (NMOSD)",
    "ONPATTRO": "Noroloji (hATTR)", "FİRDAPSE": "Noroloji (LEMS)", "KEVEYİS": "Noroloji (periyodik paralizi)",
    "AMONDYS": "Noroloji (DMD)", "ZTALMY": "Noroloji (epilepsi)", "LAMPİT": "Paraziter (Chagas)",
    "BRİLİNTAS": "Kardiyoloji (antiplatelet)",
}
MUADIL_CIFTLER = [("APİDRA", "FİASP"), ("INVOKAMET", "JENTADUETO"), ("CİNVANTİ", "APONVİE"),
                  ("BİKTARVY", "STRİBİLD"), ("LEMTRADA", "PLEGRİDY"), ("AYVAKİT", "RYDAPT")]
MEVSIM_BEKLENTISI = {"BREO": "kis (solunum yolu)", "KİMYRSA": "yaz olabilir (cilt enfeksiyonu)",
                     "BESİVANCE": "ilkbahar/yaz olabilir (konjonktivit)", "PENTACEL": "asi takvimi"}

p = pd.read_csv(PANEL, parse_dates=["Tarih"])
p = p[p["piyasada"] == 1].copy()
# Urun yasam dongusu: yil icinde giren/cikan ambalajlar
u_ilk_son = p.groupby("Urun")["Tarih"].agg(["min", "max"])
VERI_BAS, VERI_SON = p["Tarih"].min(), p["Tarih"].max()
BAS_ESIK, SON_ESIK = VERI_BAS + pd.Timedelta(days=30), VERI_SON - pd.Timedelta(days=30)   # bunlardan sonra giren / once cikan
tam_yil = set(u_ilk_son[(u_ilk_son["min"] <= BAS_ESIK) & (u_ilk_son["max"] >= SON_ESIK)].index)

# --- Marka x gun. Mevsimsellik ve pay analizleri icin "sabit sepet": markanin yil boyu piyasada olan
#     ambalajlari (yeni ambalaj girdi diye marka toplami artmis gibi gorunmesin). Markanin hic tam-yil
#     ambalaji yoksa tum ambalajlari kullanilir.
sepet = p[p["Urun"].isin(tam_yil) | ~p["Marka"].isin(p.loc[p["Urun"].isin(tam_yil), "Marka"])]
m = (sepet.groupby(["Marka", "Tarih"])
     .agg(AnaMal=("AnaMal", "sum"), ozel=("ozel_kampanya", "max"), sonrasi=("kampanya_sonrasi_7g", "max"),
          stoksuz=("stoksuz_payi_dun", "mean"), is_gunu=("is_gunu", "first"),
          iskonto=("ort_iskonto", "mean"))
     .reset_index())
m["iskonto"] = m["iskonto"].fillna(0)
m["Ay"] = m["Tarih"].dt.to_period("M")        # yil-ay (cok yillik veride Ocak 2025 ve Ocak 2026 ayri)
m["TakvimAy"] = m["Tarih"].dt.month
m["sakin"] = ((m["is_gunu"] == 1) & (m["ozel"] == 0) & (m["sonrasi"] == 0)
              & (m["stoksuz"].fillna(0) < 0.3)).astype(int)
# Markanin piyasada oldugu ilk/son ay yarim olabilir -> o aylari mevsimsellikte kullanma
ilk_son = m.groupby("Marka")["Tarih"].agg(["min", "max"])
m = m.merge(ilk_son, on="Marka")
m["yarim_ay"] = (((m["Ay"] == m["min"].dt.to_period("M")) & (m["min"].dt.day > 3))
                 | ((m["Ay"] == m["max"].dt.to_period("M")) & (m["max"].dt.day < m["max"].dt.days_in_month - 3)))
yasam = {b: ("veri doneminde girdi" if r["min"] > BAS_ESIK else "") +
            (" / veri doneminde cikti" if r["max"] < SON_ESIK else "")
         for b, r in ilk_son.iterrows()}

# ===========================================================================
# 1) MEVSIMSELLIK
# ===========================================================================
log("=== MEVSIMSELLIK (marka bazinda, sadece sakin gunler) ===")
satirlar, endeks_satir = [], []
for b, g in m[(m["sakin"] == 1) & (~m["yarim_ay"])].groupby("Marka"):
    ay = g.groupby("Ay")["AnaMal"].agg(["mean", "size"])
    ay = ay[ay["size"] >= MIN_SAKIN_GUN]
    kayit = {"Marka": b, "tedavi_grubu": TEDAVI_GRUBU.get(b, ""), "yasam_dongusu": yasam.get(b, "").strip(" /"),
             "gecerli_ay": len(ay), "gunluk_ort": round(g["AnaMal"].mean(), 1),
             "tibbi_beklenti": MEVSIM_BEKLENTISI.get(b, "")}
    if len(ay) < MIN_AY or ay["mean"].mean() <= 0:
        kayit["sonuc"] = "yetersiz veri"
        satirlar.append(kayit)
        continue
    x = np.array([a.ordinal for a in ay.index], float)    # zaman ekseni: ay sirasi (yillar boyunca)
    y = np.log(ay["mean"].clip(lower=0.1).to_numpy())
    egim, kesim = np.polyfit(x, y, 1)
    arindirilmis = pd.Series(np.exp(y - (egim * x + kesim)), index=[a.month for a in ay.index])  # trendden arindirilmis
    takvim = arindirilmis.groupby(level=0).mean()          # ayni takvim ayi birden fazla yilda varsa ortalama
    yil_sayisi = arindirilmis.groupby(level=0).size()
    endeks = takvim / takvim.mean()
    for a in endeks.index:
        endeks_satir.append({"Marka": b, "takvim_ay": int(a), "endeks": round(float(endeks[a]), 4), "yil_sayisi": int(yil_sayisi[a])})
    kis = endeks[endeks.index.isin([12, 1, 2])].mean()
    yaz = endeks[endeks.index.isin([6, 7, 8])].mean()
    genlik = endeks.max() / max(endeks.min(), 1e-6)
    p_ay = np.nan
    if stats is not None:
        gruplar = [gg["AnaMal"].to_numpy() for a, gg in g[g["Ay"].isin(ay.index)].groupby("TakvimAy")]
        if len(gruplar) > 2:
            p_ay = stats.kruskal(*gruplar).pvalue
    trend_yillik = np.exp(egim * 12) - 1
    if g["AnaMal"].mean() < DUSUK_HACIM:
        sonuc = "dusuk hacim - aylik desen guvenilir degil"
    elif genlik > DUZENSIZ_GENLIK:
        sonuc = "duzensiz/toplu alim - mevsim degil"
    elif not (p_ay < 0.01 if not np.isnan(p_ay) else True) or genlik < ESIK_GENLIK:
        sonuc = "mevsimsel degil"
    elif kis >= 1.15 and kis >= yaz:
        sonuc = "MEVSIMSEL ADAY - kis"
    elif yaz >= 1.15:
        sonuc = "MEVSIMSEL ADAY - yaz"
    else:
        sonuc = "aylar arasi fark var, belirli bir mevsim deseni yok"
    if abs(trend_yillik) > 0.4 and sonuc == "mevsimsel degil":
        sonuc = "trend var (surekli " + ("artis" if trend_yillik > 0 else "azalis") + "), mevsim degil"
    kayit.update({"ay_farki_p": round(p_ay, 4) if not np.isnan(p_ay) else None,
                  "trend_yillik_%": round(100 * trend_yillik), "genlik": round(genlik, 2),
                  "kis_endeksi": round(kis, 2), "yaz_endeksi": round(yaz, 2),
                  "zirve_ay": int(endeks.idxmax()), "dip_ay": int(endeks.idxmin()), "sonuc": sonuc,
                  **{f"ay{a:02d}": round(endeks.get(a, np.nan), 2) for a in range(1, 13)}})
    satirlar.append(kayit)
mev = pd.DataFrame(satirlar).sort_values(["sonuc", "genlik"], ascending=[True, False])
mev.to_csv(f"{OUT}/mevsimsellik_sonuc.csv", index=False, encoding="utf-8-sig")
log(mev["sonuc"].value_counts().to_string())
yil_say = m["Tarih"].dt.year.nunique()
log(f"Veri: {VERI_BAS.date()} .. {VERI_SON.date()} ({m['Ay'].nunique()} ay). "
    + ("Tek yil: mevsim ile trend tam ayrilamaz; ilac bazinda mevsim endeksi modele eklenmez (2+ yil gerekir)."
       if m["Ay"].nunique() < 24 else "2+ yil: ilac bazinda mevsim endeksi 04'te denenecek."))
# Pazar geneli aylik desen (gunluk 20+ kutu satan markalarin medyani): tum markalari ortak etkileyen mevsim
ay_kol = [f"ay{a:02d}" for a in range(1, 13)]
buyuk = mev[(mev["gunluk_ort"] >= 20) & mev["ay01"].notna()] if "ay01" in mev else mev.iloc[0:0]
if len(buyuk):
    pazar_endeks = buyuk[ay_kol].median()
    log(f"\nPazar geneli aylik endeks ({len(buyuk)} buyuk marka medyani; 1.00 = ortalama ay):")
    log("  " + " ".join(f"{a[2:]}:{v:.2f}" for a, v in pazar_endeks.items()))
    for a, v in pazar_endeks.dropna().items():
        ys = [r["yil_sayisi"] for r in endeks_satir if r["takvim_ay"] == int(a[2:]) and r["Marka"] != "_PAZAR_"]
        endeks_satir.append({"Marka": "_PAZAR_", "takvim_ay": int(a[2:]), "endeks": round(float(v), 4),
                             "yil_sayisi": int(min(ys)) if ys else 0})
me = pd.DataFrame(endeks_satir, columns=["Marka", "takvim_ay", "endeks", "yil_sayisi"])
me = me.merge(mev[["Marka", "sonuc"]], on="Marka", how="left").fillna({"sonuc": "pazar geneli"})
me.to_csv(f"{OUT}/mevsim_endeksi_{BOLGE}.csv", index=False, encoding="utf-8-sig")
log("\nAdaylar ve dikkat cekenler:")
goster = mev[mev["sonuc"].str.contains("ADAY|trend|fark var") | (mev["tibbi_beklenti"] != "")]
for _, r in goster.iterrows():
    log(f"  {r['Marka']:12s} {r['sonuc']:52s} kis={r.get('kis_endeksi')} yaz={r.get('yaz_endeksi')}"
        f" genlik={r.get('genlik')} trend=%{r.get('trend_yillik_%')} | tibbi beklenti: {r['tibbi_beklenti'] or '-'}"
        f"{' | ' + r['yasam_dongusu'] if r['yasam_dongusu'] else ''}")

# ===========================================================================
# 2) KANIBALIZASYON
# ===========================================================================
log("\n=== KANIBALIZASYON (marka ciftleri) ===")
# Pazara gore duzeltilmis gunluk seviye: B'nin o ayki sakin-gun ortalamasina orani / o gun tum markalarin medyan orani
m["ay_ort"] = m.groupby(["Marka", "Ay"])["AnaMal"].transform(
    lambda s: s[m.loc[s.index, "sakin"] == 1].mean())
isg = m[(m["is_gunu"] == 1) & (m["ay_ort"] > 0)].copy()
isg["oran"] = isg["AnaMal"] / isg["ay_ort"]
# Pazar hareketi sadece o gun ozel kampanyada / kampanya sonrasinda olmayan markalardan hesaplanir;
# yoksa cok markanin ayni gun kampanya yaptigi gunlerde kampanyasiz markalar dusmus gibi gorunur.
_temiz = isg[(isg["ozel"] == 0) & (isg["sonrasi"] == 0)]
isg["pazar"] = isg["Tarih"].map(_temiz.groupby("Tarih")["oran"].median())
isg["goreli"] = isg["oran"] / isg["pazar"]
G = isg.pivot(index="Tarih", columns="Marka", values="goreli")
O = isg.pivot(index="Tarih", columns="Marka", values="ozel").fillna(0)
S = isg.pivot(index="Tarih", columns="Marka", values="sonrasi").fillna(0)

# Haftalik pazar payi degisimi
hf = m.assign(Hafta=m["Tarih"].dt.to_period("W")).groupby(["Hafta", "Marka"])["AnaMal"].sum().unstack().fillna(0)
pay = hf.div(hf.sum(axis=1), axis=0)
pay_deg = pay.diff()

markalar = sorted(set(G.columns))
sonuc = []
for a, b in itertools.permutations(markalar, 2):
    kayit = {"A": a, "B": b, "grup_A": TEDAVI_GRUBU.get(a, ""), "grup_B": TEDAVI_GRUBU.get(b, ""),
             "tibbi_muadil": (a, b) in MUADIL_CIFTLER or (b, a) in MUADIL_CIFTLER}
    # 1) A ozel kampanyadayken B (kendisi ozel/sonrasi degilken)
    temiz_b = (O[b] == 0) & (S[b] == 0) & G[b].notna()
    t1 = G.loc[temiz_b & (O[a] == 1), b]
    t0 = G.loc[temiz_b & (O[a] == 0), b]
    kayit["A_kampanyada_gun"] = len(t1)
    if len(t1) >= 5 and len(t0) >= 20:
        kayit["B_degisim_%"] = round(100 * (t1.mean() / t0.mean() - 1), 1)
        if stats is not None:
            kayit["B_degisim_p"] = round(stats.mannwhitneyu(t1, t0).pvalue, 4)
    # 3) haftalik pay korelasyonu (yalnizca a<b icin bir kez)
    if a < b and a in pay_deg and b in pay_deg:
        kayit["haftalik_pay_korelasyonu"] = round(pay_deg[a].corr(pay_deg[b]), 3)
    sonuc.append(kayit)
kan = pd.DataFrame(sonuc)

# 2) Pazara giris / cikis olaylari
olaylar = []
for b, r in ilk_son.iterrows():
    if r["max"] < SON_ESIK:
        olaylar.append((b, "cikis", r["max"]))
    if r["min"] > BAS_ESIK:
        olaylar.append((b, "giris", r["min"]))
# Ayni hafta icinde gerceklesen olaylar birbirinden ayrilamaz -> birlikte raporlanir
def es_zamanli(a, T):
    return sorted({x for x, _, t in olaylar if x != a and abs((t - T).days) <= 7})
olay_tarihleri = {}
for x, _, t in olaylar:
    olay_tarihleri.setdefault(x, []).append(t)
# Ambalaj duzeyindeki giris/cikislar da markanin kendi olayidir (ornek: AQVESME'de ambalaj degisimi)
u2m = p.drop_duplicates("Urun").set_index("Urun")["Marka"]
for u, r in u_ilk_son.iterrows():
    if r["min"] > BAS_ESIK:
        olay_tarihleri.setdefault(u2m[u], []).append(r["min"])
    if r["max"] < SON_ESIK:
        olay_tarihleri.setdefault(u2m[u], []).append(r["max"])
yil_icinde_giren = {b for b, r in ilk_son.iterrows() if r["min"] > BAS_ESIK}
# B'nin kendi kampanya durumu olaydan once/sonra degisti mi? (ornek: RYDAPT Aralik'ta kampanyasiz kaldi)
tum_g = m[m["is_gunu"] == 1]
sakin_g = m[m["sakin"] == 1]
olay_sonuc = []
for a, tur, T in olaylar:
    once = sakin_g[(sakin_g["Tarih"] >= T - pd.Timedelta(weeks=8)) & (sakin_g["Tarih"] < T)]
    sonra = sakin_g[(sakin_g["Tarih"] > T) & (sakin_g["Tarih"] <= T + pd.Timedelta(weeks=8))]
    if once["Tarih"].nunique() < 15 or sonra["Tarih"].nunique() < 15:
        continue
    # B'nin pazar payi (gunluk ortalama bazinda) once/sonra
    ort_once = once.groupby("Marka")["AnaMal"].mean()
    ort_sonra = sonra.groupby("Marka")["AnaMal"].mean()
    ortak = [b for b in ort_once.index.intersection(ort_sonra.index) if b != a]
    pay_once = ort_once[ortak] / ort_once[ortak].sum()
    pay_sonra = ort_sonra[ortak] / ort_sonra[ortak].sum()
    deg = (pay_sonra / pay_once - 1).replace([np.inf, -np.inf], np.nan).dropna()
    tipik = deg.abs().median()
    diger = es_zamanli(a, T)
    k_once = tum_g[(tum_g["Tarih"] >= T - pd.Timedelta(weeks=8)) & (tum_g["Tarih"] < T)].groupby("Marka")[["ozel", "iskonto"]].mean()
    k_sonra = tum_g[(tum_g["Tarih"] > T) & (tum_g["Tarih"] <= T + pd.Timedelta(weeks=8))].groupby("Marka")[["ozel", "iskonto"]].mean()
    for b, v in deg.items():
        kendi_olayi = any(abs((t - T).days) <= 56 for t in olay_tarihleri.get(b, []))
        if b in k_once.index and b in k_sonra.index:
            kendi_olayi = kendi_olayi or (abs(k_sonra.loc[b, "ozel"] - k_once.loc[b, "ozel"]) > 0.15
                                          or abs(k_sonra.loc[b, "iskonto"] - k_once.loc[b, "iskonto"]) > 0.02)
        olay_sonuc.append({"A": a, "olay": tur, "olay_tarihi": T.date(), "B": b,
                           "B_pay_degisimi_%": round(100 * v, 1), "tipik_degisim_%": round(100 * tipik, 1),
                           "B_kendi_giris_cikisi_var": kendi_olayi,
                           "ayni_hafta_baska_olay": ", ".join(diger)})
olay = pd.DataFrame(olay_sonuc)
if len(olay):
    kan = kan.merge(olay[["A", "B", "olay", "olay_tarihi", "B_pay_degisimi_%", "tipik_degisim_%",
                          "B_kendi_giris_cikisi_var", "ayni_hafta_baska_olay"]], on=["A", "B"], how="left")

# Cok sayida cift test edildigi icin p degerlerini Benjamini-Hochberg ile duzelt (tesadufi "anlamli" ciftleri ele)
hacim = m[m["sakin"] == 1].groupby("Marka")["AnaMal"].mean()
kan["B_gunluk_ort"] = kan["B"].map(hacim).round(1)
if "B_degisim_p" in kan:
    gecerli = kan["B_degisim_p"].notna() & (kan["B_gunluk_ort"] >= MIN_B_HACIM)
    pv = kan.loc[gecerli, "B_degisim_p"].to_numpy()
    sira = np.argsort(pv)
    q = np.empty_like(pv)
    if len(pv):
        adj = pv[sira] * len(pv) / np.arange(1, len(pv) + 1)
        q[sira] = np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
    kan.loc[gecerli, "B_degisim_q"] = q.round(4)
# Mevsimsel / trendli / dusuk hacimli / duzensiz markalarda giris-cikis karsilastirmasi yaniltici
mevsimli = set(mev.loc[mev["sonuc"].str.contains("ADAY|trend|fark var|dusuk hacim|duzensiz"), "Marka"])
# Ayni hafta birden fazla urun ciktiysa ve bunlardan biri B'nin tibbi muadiliyse, etkiyi ona yaz
def muadil_mi(x, y):
    return (x, y) in MUADIL_CIFTLER or (y, x) in MUADIL_CIFTLER
if "ayni_hafta_baska_olay" in kan:
    baskasina_ait = kan.apply(lambda r: isinstance(r["ayni_hafta_baska_olay"], str) and not muadil_mi(r["A"], r["B"])
                              and any(muadil_mi(x.strip(), r["B"]) for x in r["ayni_hafta_baska_olay"].split(",")), axis=1)
else:
    baskasina_ait = pd.Series(False, index=kan.index)

# Hacim tutarliligi: B'nin kazandigi/kaybettigi kutu, A'nin satabilecegi miktardan cok buyuk olamaz
# (gunde 1 kutu satan bir urun ciktiginda baska bir urun gunde 8 kutu kazanamaz).
kan["A_gunluk_ort"] = kan["A"].map(hacim).round(1)
if "B_pay_degisimi_%" in kan:
    b_kutu_degisim = (kan["B_gunluk_ort"] * kan["B_pay_degisimi_%"] / 100).abs()
    hacim_tutarli = b_kutu_degisim <= 1.5 * kan["A_gunluk_ort"].fillna(0)
else:
    hacim_tutarli = pd.Series(True, index=kan.index)

# Aday kurali: tibbi muadil VEYA (A kampanyadayken B anlamli dustu) VEYA (A cikinca B tipik degisimin 3 kati artti / girince dustu)
k1 = ((kan.get("B_degisim_%", pd.Series(np.nan, index=kan.index)) <= -15)
      & (kan.get("B_degisim_q", pd.Series(1.0, index=kan.index)).fillna(1) < FDR))
k2 = pd.Series(False, index=kan.index)
if "olay" in kan:
    k2 = ((((kan["olay"] == "cikis") & (kan["B_pay_degisimi_%"] > 3 * kan["tipik_degisim_%"]) & (kan["B_pay_degisimi_%"] > 20))
           | ((kan["olay"] == "giris") & (kan["B_pay_degisimi_%"] < -3 * kan["tipik_degisim_%"]) & (kan["B_pay_degisimi_%"] < -20)))
          & (kan["B_kendi_giris_cikisi_var"] != True) & (~kan["B"].isin(mevsimli))
          & (kan["B_gunluk_ort"] >= MIN_B_HACIM) & (~baskasina_ait)
          & (~kan["B"].isin(yil_icinde_giren))              # yeni urun buyurken pay artar; kanibalizasyon degil
          & hacim_tutarli)
kan["veri_kaniti"] = np.select([k1 & k2, k1, k2], ["kampanya + giris/cikis", "kampanya", "giris/cikis"], "")
kan["aday"] = kan["tibbi_muadil"] | (kan["veri_kaniti"] != "")
kan = kan.sort_values(["aday", "tibbi_muadil", "B_degisim_%"], ascending=[False, False, True])
kan.to_csv(f"{OUT}/kanibalizasyon_sonuc.csv", index=False, encoding="utf-8-sig")
# Modelde kullanilabilecek olanlar: kampanya kaniti olan ciftler (A kampanyadayken B anlamli dustu)
me_k = kan[k1.reindex(kan.index).fillna(False)][["A", "B", "B_degisim_%", "B_degisim_q", "A_kampanyada_gun", "tibbi_muadil"]]
me_k.to_csv(f"{OUT}/muadil_etkileri_{BOLGE}.csv", index=False, encoding="utf-8-sig")

log("\nTibbi muadil ciftler (veri ne diyor?):")
for a, b in MUADIL_CIFTLER:
    for x, y in [(a, b), (b, a)]:
        r = kan[(kan["A"] == x) & (kan["B"] == y)]
        if r.empty:
            log(f"  {x} -> {y}: veride yok (marka Istanbul'da satilmamis olabilir)")
            continue
        r = r.iloc[0]
        parca = [f"{x} kampanyadayken {y}: " + (f"%{r['B_degisim_%']:+.0f} (duzeltilmis p={r.get('B_degisim_q', np.nan)}, {int(r['A_kampanyada_gun'])} gun)"
                                               if pd.notna(r.get("B_degisim_%", np.nan)) else f"yeterli gun yok ({int(r['A_kampanyada_gun'])} gun)")]
        if pd.notna(r.get("olay", np.nan)):
            ek = f"; ayni hafta: {r['ayni_hafta_baska_olay']}" if r.get("ayni_hafta_baska_olay") else ""
            parca.append(f"{x} {r['olay']} sonrasi {y} payi %{r['B_pay_degisimi_%']:+.0f} (tipik ±%{r['tipik_degisim_%']:.0f}{ek})")
        log("  " + " | ".join(parca))
pk = kan.dropna(subset=["haftalik_pay_korelasyonu"]) if "haftalik_pay_korelasyonu" in kan else kan.iloc[0:0]
for a, b in MUADIL_CIFTLER:
    r = pk[((pk["A"] == a) & (pk["B"] == b)) | ((pk["A"] == b) & (pk["B"] == a))]
    if not r.empty:
        log(f"  {a}-{b} haftalik pay korelasyonu: {r['haftalik_pay_korelasyonu'].iloc[0]:+.2f} (negatif = biri artinca digeri azaliyor)")

veri = kan[(kan["veri_kaniti"] != "") & (~kan["tibbi_muadil"])]
log(f"\nTibbi muadil olmayan ama veride kanibalizasyon isareti veren cift: {len(veri)}")
for _, r in veri.head(15).iterrows():
    deg = f"%{r['B_degisim_%']:+.0f}" if pd.notna(r.get("B_degisim_%", np.nan)) else "-"
    pdeg = f"%{r['B_pay_degisimi_%']:+.0f}" if pd.notna(r.get("B_pay_degisimi_%", np.nan)) else "-"
    ek = f" (ayni hafta baska olay: {r['ayni_hafta_baska_olay']})" if isinstance(r.get("ayni_hafta_baska_olay"), str) and r["ayni_hafta_baska_olay"] else ""
    log(f"  {r['A']} -> {r['B']}: kanit={r['veri_kaniti']} | A kampanyadayken B {deg} | giris/cikis sonrasi B payi {pdeg}{ek}")
# Ayni gunlerde kampanya yapan birden fazla A ayni sonucu verir -> bunu belirt
if len(veri):
    gr = veri.groupby(["B", "B_degisim_%"])["A"].apply(list)
    for (b, d), alar in gr.items():
        if len(alar) > 1 and pd.notna(d):
            log(f"  Not: {', '.join(alar)} kampanyalari {b} icin ayni gunlere denk geliyor; hangisinin etkiledigi ayirt edilemez.")
log(f"\nModelde denenecek kampanya-kanibalizasyon cifti (muadil_etkileri dosyasi): {len(me_k)}"
    + ("".join(f"\n  {r['A']} kampanyadayken {r['B']} %{r['B_degisim_%']:+.0f} (q={r['B_degisim_q']})" for _, r in me_k.iterrows())))
log("NOT: Gozlemsel veride 'isaret' kesin kanit degildir. p degerleri cok sayida cift test edildigi")
log("     icin duzeltildi (Benjamini-Hochberg). Tibbi gerekcesi olmayan ciftlere yine de temkinli yaklasin.")

with open(f"{OUT}/mevsim_kanibal_raporu.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(rapor))
print(f"\nRapor: {OUT}/mevsim_kanibal_raporu.txt")