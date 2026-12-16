"""
ADIM 1 - KAMPANYA TAKVIMI TEMIZLEME
Girdi : ham_veri/*kampanya-baremleri*.csv  (; ayracli, bozuk tirnakli baslik)
Cikti : cikti/kampanya_gunluk.csv   -> Urun x Gun basina aktif barem menusu + ozellikler
        cikti/izinli_baremler.csv   -> Urun basina gecmiste kullanilmis (izinli) baremler
        cikti/kampanya_olaylari.csv -> kisa (<=10 gun) kampanya pencereleri
Kullanim: python 01_kampanya_takvimi.py   (dosyayi/dosyalari ham_veri/ icinde kendisi bulur)
v3: ham_veri'de birden fazla barem dosyasi varsa (ornek her yil icin ayri) hepsi birlestirilir.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ayarlar import HAM, OUT  # noqa: E402

_aday = sorted(f for f in glob.glob(os.path.join(HAM, "**", "*kampanya-baremleri*"), recursive=True) if os.path.isfile(f))
DOSYALAR = sys.argv[1:] if len(sys.argv) > 1 else _aday
if not DOSYALAR:
    sys.exit("Kampanya barem dosyasi bulunamadi: ham_veri/ klasorune koyun.")
KISA_ESIK = 10  # bu kadar gun veya daha kisa pencere = "kisa kampanya olayi"
os.makedirs(OUT, exist_ok=True)


# --- 1) Oku (baslik satiri tek tirnakli alan oldugu icin elle ayristiriyoruz)
def barem_oku(yol):
    for enc in ("utf-8-sig", "cp1254"):
        try:
            with open(yol, encoding=enc) as f:
                satirlar = [l.rstrip("\r\n").split(";") for l in f if l.strip()]
            break
        except UnicodeDecodeError:
            continue
    basliklar = [h.strip().strip('"') for h in satirlar[0]]
    return pd.DataFrame(satirlar[1:], columns=basliklar)


parcalar = []
for yol in DOSYALAR:
    d = barem_oku(yol)
    print(f"Okunan dosya: {yol} ({len(d)} satir)")
    parcalar.append(d)
ham = pd.concat(parcalar, ignore_index=True)
ham["Bas"] = pd.to_datetime(ham["BaslangicTarihi"]).dt.normalize()
ham["Bit"] = pd.to_datetime(ham["BitisTarihi"]).dt.normalize()


def menu_cikar(r):
    """8 kademeyi (AnaMal,MF) ciftlerine cevir, bos/eksik olanlari at, AnaMal'a gore sirala."""
    t = set()
    for i in range(1, 9):
        a = r["AnaMal" if i == 1 else f"AnaMal{i}"]
        m = r["MF" if i == 1 else f"MF{i}"]
        if str(a).strip() and str(m).strip():
            t.add((int(a), int(m)))
    return tuple(sorted(t))


ham["menu"] = ham.apply(menu_cikar, axis=1)
ham["sure"] = (ham["Bit"] - ham["Bas"]).dt.days + 1
n0 = len(ham)
kamp = ham.drop_duplicates(["Urun", "Bas", "Bit", "menu"])[["Marka", "Urun", "Bas", "Bit", "sure", "menu"]]
print(f"Ham satir: {n0}, tekrar silindikten sonra: {len(kamp)}, urun: {kamp.Urun.nunique()}, marka: {kamp.Marka.nunique()}")

# --- 2) Gunluk takvim: her urun-gun icin aktif menu
#  Kural: o gun gecerli satirlardan EN KISA sureli olan baskindir (kisa kampanya aylik listeyi ezer).
#  En kisa sureli birden fazla FARKLI menu varsa kademeler birlestirilir ve 'cakisma'=1 isaretlenir.
uzun = kamp.loc[kamp.index.repeat(kamp["sure"])].copy()
uzun["Tarih"] = uzun["Bas"] + pd.to_timedelta(uzun.groupby(level=0).cumcount(), unit="D")
uzun = uzun.sort_values(["Urun", "Tarih", "sure"])
min_sure = uzun.groupby(["Urun", "Tarih"])["sure"].transform("min")
baskin = uzun[uzun["sure"] == min_sure]


def birlestir(g):
    menuler = set(g["menu"])
    birlesik = tuple(sorted(set().union(*menuler)))
    return pd.Series({"Marka": g["Marka"].iloc[0], "menu": birlesik,
                      "pencere_sure": int(g["sure"].iloc[0]),
                      "pencere_bas": g["Bas"].iloc[0],
                      "cakisma": int(len(menuler) > 1)})


gunluk = baskin.groupby(["Urun", "Tarih"]).apply(birlestir).reset_index()

# --- 3) Menu ozellikleri (modelin kampanyayi "gorecegi" sayisal temsil)
def ozellik(menu):
    a = np.array([x[0] for x in menu], float)
    m = np.array([x[1] for x in menu], float)
    oran = m / (a + m)                          # kademede bedava kutu payi (efektif iskonto)
    return pd.Series({
        "kademe_sayisi": len(menu),
        "min_esik": a.min(),                     # kampanyaya girmek icin min alim
        "max_esik": a.max(),
        "giris_iskonto": oran[np.argmin(a)],     # en dusuk kademenin iskontosu
        "max_iskonto": oran.max(),               # en comert kademe
        "ort_iskonto": oran.mean(),
    })


gunluk = pd.concat([gunluk, gunluk["menu"].apply(ozellik)], axis=1)
gunluk["kisa_kampanya"] = (gunluk["pencere_sure"] <= KISA_ESIK).astype(int)
gunluk["pencere_gun_no"] = (gunluk["Tarih"] - gunluk["pencere_bas"]).dt.days + 1

# Urunun "standart" menusu = yil icinde en cok gun aktif olan menu
std = gunluk.groupby(["Urun", "menu"]).size().rename("n").reset_index()
std = std.sort_values("n").drop_duplicates("Urun", keep="last").set_index("Urun")["menu"]
gunluk["standart_menu"] = gunluk["Urun"].map(std)
gunluk["menu_standarttan_farkli"] = (gunluk["menu"] != gunluk["standart_menu"]).astype(int)
gunluk["menu_str"] = gunluk["menu"].apply(lambda m: " | ".join(f"{a}+{f}" for a, f in m))

# "Ozel kampanya" tanimi: (a) 10 gunden kisa pencere, VEYA (b) o ayin ana listesinden farkli menu.
#  Ayin ana listesi = o ay icindeki en uzun pencerenin menusu. Boylece kalici liste degisiklikleri
#  (ornek BREO'nun Subat'tan itibaren yeni listesi) ozel kampanya sayilmaz, yeni normal kabul edilir.
gunluk["Ay"] = gunluk["Tarih"].dt.to_period("M")
ana_idx = gunluk.groupby(["Urun", "Ay"])["pencere_sure"].idxmax()
ayin_menusu = gunluk.loc[ana_idx, ["Urun", "Ay", "menu"]].rename(columns={"menu": "ayin_menusu"})
gunluk = gunluk.merge(ayin_menusu, on=["Urun", "Ay"], how="left")
gunluk["ozel_kampanya"] = ((gunluk["kisa_kampanya"] == 1) | (gunluk["menu"] != gunluk["ayin_menusu"])).astype(int)
gunluk = gunluk.drop(columns=["Ay", "ayin_menusu"])
gunluk.drop(columns=["menu", "standart_menu"]).to_csv(f"{OUT}/kampanya_gunluk.csv", index=False)

# --- 4) Izinli baremler (gecmiste kullanilmis her kademe, kac gun aktif oldugu ile)
izin = (gunluk.explode("menu").assign(AnaMal=lambda x: x["menu"].str[0], MF=lambda x: x["menu"].str[1])
        .groupby(["Marka", "Urun", "AnaMal", "MF"]).agg(aktif_gun=("Tarih", "nunique"),
                                                       ilk=("Tarih", "min"), son=("Tarih", "max"))
        .reset_index())
izin["mf_gecersiz_suphe"] = (izin["MF"] >= izin["AnaMal"]).astype(int)
izin.to_csv(f"{OUT}/izinli_baremler.csv", index=False)

# --- 5) Kisa kampanya olaylari (LP'nin karar verdigi turden pencereler)
olay = kamp[kamp["sure"] <= KISA_ESIK].copy()
olay["menu_str"] = olay["menu"].apply(lambda m: " | ".join(f"{a}+{f}" for a, f in m))
olay["bas_gunu"] = olay["Bas"].dt.day_name()
olay["donem"] = pd.cut(olay["Bas"].dt.day, [0, 10, 20, 31], labels=["P1", "P2", "P3"])
olay["standart_menuyle_ayni"] = olay.apply(lambda r: int(r["menu"] == std.get(r["Urun"])), axis=1)
olay.drop(columns="menu").to_csv(f"{OUT}/kampanya_olaylari.csv", index=False)

# --- 6) Ozet rapor
print("\n=== MARKA OZETI ===")
oz = gunluk.groupby("Marka").agg(
    kampanyali_gun=("Tarih", "nunique"),
    farkli_menu=("menu_str", "nunique"),
    standart_disi_gun=("menu_standarttan_farkli", "sum"),
    kisa_kampanya_gun=("kisa_kampanya", "sum"),
    cakisma_gun=("cakisma", "sum"),
    ozel_kampanya_gun=("ozel_kampanya", "sum"),
).sort_values("farkli_menu", ascending=False)
print(oz.to_string())
oz.to_csv(f"{OUT}/kampanya_marka_ozet.csv")
yil_gun = (kamp["Bit"].max() - kamp["Bas"].min()).days + 1
print(f"\nKampanyasiz gun bulunan urun sayisi: {(gunluk.groupby('Urun').Tarih.nunique() < yil_gun).sum()} / {gunluk.Urun.nunique()}")
print(f"Kisa kampanya olayi (marka-pencere): {olay.drop_duplicates(['Marka','Bas','Bit']).shape[0]}")
print(f"MF >= AnaMal olan supheli kademe: {izin['mf_gecersiz_suphe'].sum()}")