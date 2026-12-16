"""
TESHIS - ham dosyalardaki 3 supheyi kontrol eder, sonucu cikti/teshis_raporu.txt'ye yazar.
  1) Aylik cikis dosyalari birbiriyle ortusuyor mu? (ornek: 03 dosyasinda Subat tarihleri var)
  2) Birebir tekrar eden satirlar (~%40) gercek siparis mi, disa aktarim kopyasi mi?
  3) Stok dosyalari aylik degil gunluk mu?
Kullanim: python 00_teshis.py
"""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HAM, OUT = "ham_veri", "cikti"
os.makedirs(OUT, exist_ok=True)
rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


def bul(desen):
    d = [f for f in glob.glob(os.path.join(HAM, "**", f"*{desen}*"), recursive=True)
         if os.path.isfile(f) and f.lower().endswith((".csv", ".xlsx", ".xls"))]
    secili = {}
    for f in sorted(d, key=len):   # ayni ay icin kopya varsa adi en kisa olani al
        secili.setdefault(re.search(r"(\d{4}-\d{2})", os.path.basename(f)).group(1), f)
    return [secili[k] for k in sorted(secili)]


def oku(yol):
    if yol.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(yol, dtype=str)
    else:
        with open(yol, encoding="utf-8-sig") as f:
            ilk = f.readline()
        ayrac = max([";", ",", "\t"], key=ilk.count)
        df = pd.read_csv(yol, sep=ayrac, dtype=str, encoding="utf-8-sig")
    df.columns = [re.sub(r'["\s]', "", c) for c in df.columns]
    return df


cik = bul("depo-cikislari")
stk = bul("depo-stoklari")

# --- 1) Ortusme: her dosyada Donem x SatisTarihi ayi capraz tablosu
log("=== 1) DOSYA ICI AY DAGILIMI (satir sayisi) ===")
ozet, kucuk = [], {}
for yol in cik:
    df = oku(yol)
    ad = re.search(r"(\d{4}-\d{2})", os.path.basename(yol)).group(1)
    df["satis_ay"] = df["SatisTarihi"].str[:7]
    df["donem_ay"] = df["Donem"].str[:7]
    ct = df.groupby(["donem_ay", "satis_ay"]).size()
    log(f"\n{ad}  (toplam {len(df):,})")
    for (d, s), n in ct.items():
        if n >= 1:
            log(f"   Donem={d}  SatisAyi={s}  -> {n:,} satir ({100*n/len(df):.1f}%)")
    # 2) tekrar grubu buyuklukleri
    g = df.groupby(list(df.columns.drop(["satis_ay", "donem_ay"])), dropna=False).size()
    dag = g.value_counts().sort_index()
    log("   Ayni satirin kac kez gectigi: " + ", ".join(f"{k}x: {v:,} grup" for k, v in dag.head(6).items()))
    if ad in ("2025-01", "2025-02", "2025-03"):
        kucuk[ad] = df
    del df

# Ortusen gunlerde iki dosya ayni satirlari mi iceriyor? (Ocak-Subat, Subat-Mart)
log("\n=== 1b) KOMSU DOSYALAR AYNI SATIRLARI MI ICERIYOR? ===")
for a, b in [("2025-01", "2025-02"), ("2025-02", "2025-03")]:
    if a in kucuk and b in kucuk:
        A, B = kucuk[a], kucuk[b]
        ortak_gun = set(A["SatisTarihi"]) & set(B["SatisTarihi"])
        if not ortak_gun:
            log(f"{a} ile {b}: ortak satis gunu yok")
            continue
        kol = ["KurumID", "SatisTarihi", "Urun", "AnaMal", "MF"]
        a_s = A[A["SatisTarihi"].isin(ortak_gun)][kol]
        b_s = B[B["SatisTarihi"].isin(ortak_gun)][kol]
        eslesen = a_s.merge(b_s.drop_duplicates(), on=kol, how="inner")
        log(f"{a} ile {b}: ortak gun {len(ortak_gun)} | {a} dosyasinda bu gunlerde {len(a_s):,} satir, "
            f"{b} dosyasinda {len(b_s):,} satir | {a} satirlarinin %{100*len(eslesen)/max(len(a_s),1):.0f}'i {b}'de de var")

# --- 3) Stok dosyalari gunluk mu?
log("\n=== 3) STOK DOSYASI TARIH YAPISI ===")
for yol in stk[:2]:
    s = oku(yol)
    gunler = s["StokKapanisTarihi"].str[:10].value_counts().sort_index()
    log(f"{os.path.basename(yol)}: {gunler.size} farkli tarih ({gunler.index.min()} .. {gunler.index.max()}), "
        f"tarih basina ~{int(gunler.median()):,} satir")
    ornek = s[(s["Urun"] == s["Urun"].iloc[0]) & (s["EczaDeposuSubesi"] == s["EczaDeposuSubesi"].iloc[0])]
    log("   Ornek (tek sube, tek urun) ilk 8 gun stok: " +
        ", ".join(f"{r.StokKapanisTarihi[:10]}={r.StokAdedi}" for r in ornek.head(8).itertuples()))

with open(f"{OUT}/teshis_raporu.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(rapor))
print(f"\nRapor: {OUT}/teshis_raporu.txt")