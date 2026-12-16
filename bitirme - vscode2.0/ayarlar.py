"""
ORTAK AYARLAR - butun adimlar buradan okur. Bir ayari degistirmek icin sadece bu dosyayi duzenleyin.
"""
import os

import pandas as pd

KLASOR = os.path.dirname(os.path.abspath(__file__))
HAM = "ham_veri"                 # ham dosyalarin klasoru (alt klasorler dahil taranir)
OUT = "cikti"                    # butun ciktilar
IL_FILTRESI = "İstanbul"         # proje Istanbul ozelinde; None = Turkiye geneli
BOLGE = "istanbul" if IL_FILTRESI == "İstanbul" else (IL_FILTRESI or "turkiye").lower().replace(" ", "_")
TEKRAR_KURALI = "yarila"         # disa aktarim kopyalari: "yarila" | "tekille" | "hepsini_tut"

# Her yil ayni gune denk gelen tatiller (otomatik eklenir)
SABIT_TATIL = ["01-01", "04-23", "05-01", "05-19", "07-15", "08-30", "10-29"]
SABIT_ARIFE = ["10-28"]          # 29 Ekim arifesi (yarim gun)
TATIL_DOSYASI = os.path.join(KLASOR, "tatiller.csv")   # dini bayramlar: her yil icin elle eklenir


def tatiller(yillar):
    """Verilen yillar icin (resmi_tatil, arife, dini_bayrami_eksik_yillar) dondurur."""
    yillar = sorted({int(y) for y in yillar})
    resmi = [f"{y}-{md}" for y in yillar for md in SABIT_TATIL]
    arife = [f"{y}-{md}" for y in yillar for md in SABIT_ARIFE]
    eksik = list(yillar)
    if os.path.exists(TATIL_DOSYASI):
        t = pd.read_csv(TATIL_DOSYASI, comment="#", parse_dates=["tarih"])
        resmi += list(t.loc[t["tur"] == "bayram", "tarih"].dt.strftime("%Y-%m-%d"))
        arife += list(t.loc[t["tur"] == "arife", "tarih"].dt.strftime("%Y-%m-%d"))
        girilen = set(t.loc[t["tur"] == "bayram", "tarih"].dt.year)
        eksik = [y for y in yillar if y not in girilen]
    return pd.DatetimeIndex(sorted(set(resmi))), pd.DatetimeIndex(sorted(set(arife))), eksik