"""
TEK KOMUTLA GUNCELLEME
  python guncelle.py              yeni ham dosyalari isle, analizleri ve modeli yenile
  python guncelle.py --zorla      yeni model eskisinden kotu olsa bile yenisini kullan

Ne yapar:
  1) 01 kampanya takvimi -> 02 veri hazirlama (sadece yeni ham dosyalari okur) -> 03 mevsim/kanibalizasyon -> 04 model
  2) Guvenlik kontrolu: yeni modelin kayan test hatasi
       - test aylari ayniysa (yeni veri yoksa) eski modelle karsilastirilir,
       - yeni aylar geldiyse ayni testte basit yontemle karsilastirilir,
     belirgin kotuyse eski model geri yuklenir (--zorla ile atlanir).
  3) cikti/dogruluk_gecmisi_istanbul.csv dosyasina bir satir ekler (veri arttikca dogruluk nasil degisiyor).
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
from ayarlar import BOLGE, OUT  # noqa: E402

TOLERANS = 0.01          # yeni model eskisinden en fazla 1 puan kotu olabilir
ADIMLAR = ["01_kampanya_takvimi.py", "02_veri_hazirla.py", "03_mevsim_kanibal.py", "04_model.py"]
ZORLA = "--zorla" in sys.argv


def yaz(*a):
    print(*a, flush=True)


def calistir(betik):
    yaz(f"\n{'=' * 70}\n>>> {betik}\n{'=' * 70}")
    r = subprocess.run([sys.executable, os.path.join(KLASOR, betik)], text=True)
    if r.returncode != 0:
        yaz(f"\nHATA: {betik} basarisiz oldu (kod {r.returncode}). Guncelleme durduruldu; mevcut model degismedi.")
        sys.exit(1)


MODEL = os.path.join(OUT, f"model_{BOLGE}.json")
BILGI = os.path.join(OUT, f"model_bilgi_{BOLGE}.json")
YEDEK = os.path.join(OUT, "onceki_model")
GECMIS = os.path.join(OUT, f"dogruluk_gecmisi_{BOLGE}.csv")

# Onceki modeli yedekle
eski = None
if os.path.exists(MODEL) and os.path.exists(BILGI):
    os.makedirs(YEDEK, exist_ok=True)
    shutil.copy2(MODEL, YEDEK)
    shutil.copy2(BILGI, YEDEK)
    eski = json.load(open(BILGI, encoding="utf-8"))

for b in ADIMLAR:
    calistir(b)

yeni = json.load(open(BILGI, encoding="utf-8"))
w_yeni = yeni["test_aylik_wape"]["model"]
w_basit = yeni["test_aylik_wape"].get("basit", float("nan"))
karar, neden = "yeni model kullaniliyor", ""
if eski is not None and eski.get("test_aylari") == yeni.get("test_aylari"):
    w_eski = eski["test_aylik_wape"]["model"]
    neden = f"ayni test aylari: yeni %{100*w_yeni:.1f} vs eski %{100*w_eski:.1f}"
    kotu = w_yeni > w_eski + TOLERANS
else:
    neden = f"yeni test aylari {yeni.get('test_aylari', ['?'])[0]}..{yeni.get('test_aylari', ['?'])[-1]}: model %{100*w_yeni:.1f} vs basit yontem %{100*w_basit:.1f}"
    kotu = w_yeni > w_basit + TOLERANS
if kotu and eski is not None and not ZORLA:
    shutil.copy2(os.path.join(YEDEK, os.path.basename(MODEL)), MODEL)
    shutil.copy2(os.path.join(YEDEK, os.path.basename(BILGI)), BILGI)
    karar = "YENI MODEL REDDEDILDI, eski model geri yuklendi (zorlamak icin: python guncelle.py --zorla)"
elif kotu:
    karar = "yeni model kullaniliyor (UYARI: beklenenden kotu" + (", --zorla" if ZORLA else "") + ")"

ilk = not os.path.exists(GECMIS)
with open(GECMIS, "a", encoding="utf-8-sig") as f:
    if ilk:
        f.write("guncelleme_zamani,veri_son_tarih,test_aylari,model_aylik_wape_%,basit_aylik_wape_%,mevsim_ozelligi,muadil_ozelligi,karar\n")
    f.write(f"{datetime.now():%Y-%m-%d %H:%M},{yeni['egitim_son_tarih']},{yeni['test_aylari'][0]}..{yeni['test_aylari'][-1]},"
            f"{100*w_yeni:.1f},{100*w_basit:.1f},{yeni.get('mevsim_ofset', False)},"
            f"{'muadil_kampanyada' in yeni['ozellikler']},\"{karar}\"\n")

yaz(f"\n{'=' * 70}\nGUNCELLEME BITTI\n  Veri sonu: {yeni['egitim_son_tarih']}\n  {neden}\n  Karar: {karar}"
    f"\n  Dogruluk gecmisi: {GECMIS}\n{'=' * 70}")