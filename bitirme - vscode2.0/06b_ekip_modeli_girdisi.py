"""
EKIP MILP'I (Progress Report II, Gurobi) ICIN GIRDI URETICI
ML ciktisindan (05) ekibin modelinin bekledigi JSON'u uretir: S, N, D ve her barem icin gunluk U.
  python 06b_ekip_modeli_girdisi.py --ay 2026-01 --ilac biktarvy lampit gazyva --cmax 2 --lmin 2 --lmax 5
Ekip kodunda kullanim:
  import json; data = json.load(open("cikti/ekip_girdisi_2026-01.json", encoding="utf-8")); result = solve(data)

Nasil hesaplanir (her urun icin):
  S = N + son bilinen Istanbul depo stogu (normal talep ay icindeki duzenli stok girisiyle karsilanir; aksi halde
      son stok cogu urunde aylik normal talepten kucuk oldugu icin model cozumsuz olur). --ham-stok: S = son stok
  N = kampanyasiz ay satisi (ML)
  Barem listesi = urunun en iyi ML adayinin listesi (gecmiste kullanilmis); her barem k = a+f
  U[k][d] = (kampanya gunu beklenen satis) x (eczanelerin bu listede k baremine giden kutu payi) / a_k
            kampanya gunu satisi = en iyi adayin kampanyali satisi / pencerenin is gunu sayisi; hafta sonu/tatil ~0
  D = en iyi adayin kampanyali satisi (aylik kampanyali ucretli satis ust siniri)
DIKKAT (ekip modeliyle ilgili, raporda belirtilmeli):
  - Ekip amaci kampanyali TOPLAM ucretli kutuyu buyutur; bunun bir kismi kampanyasiz da satilacakti (N ile cift sayim).
  - Ayni listedeki baremler ayri ayri acilabildigi icin U'lar toplanir; payla bolerek bu fazlalik sinirlandi.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
from ayarlar import BOLGE, OUT, tatiller  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ay", required=True)
ap.add_argument("--ilac", nargs="*", default=None)
ap.add_argument("--cmax", type=int, default=2)
ap.add_argument("--lmin", type=int, default=2)
ap.add_argument("--lmax", type=int, default=5)
ap.add_argument("--mf-butce", type=float, default=None)
ap.add_argument("--ham-stok", action="store_true",
                help="S = son stok (ay ici giris yok). Varsayilan: S = N + son stok (normal talep duzenli girisle karsilanir)")
A_ = ap.parse_args()


def norm(x):
    tr = str.maketrans("İIıiŞşĞğÜüÖöÇç", "IIIISSGGUUOOCC")
    return " ".join(str(x).translate(tr).upper().split())


ad = os.path.join(OUT, f"aday_kampanyalar_{A_.ay}_{BOLGE}.csv")
if not os.path.exists(ad):
    sys.exit(f"Once: python 05_tahmin_tablosu.py --ay {A_.ay}")
A = pd.read_csv(ad, parse_dates=["baslangic", "bitis"])
bp = pd.read_csv(os.path.join(OUT, f"barem_paylari_{BOLGE}.csv"))
if A_.ilac:
    A = A[np.any([A["Urun"].map(norm).str.contains(norm(q), regex=False) for q in A_.ilac], axis=0)]
ay_bas = pd.Timestamp(f"{A_.ay}-01")
gunler = pd.date_range(ay_bas, ay_bas + pd.offsets.MonthEnd(0))
resmi, arife, _ = tatiller([ay_bas.year])
tatil_gun = [i + 1 for i, d in enumerate(gunler) if d.dayofweek >= 5 or d in resmi]
is_gunu = [i + 1 for i in range(len(gunler)) if i + 1 not in tatil_gun]
data = {"days": len(gunler), "weekend_days": tatil_gun, "last_business_day": max(is_gunu),
        "Cmax": A_.cmax, "Lmin": A_.lmin, "Lmax": A_.lmax, "B": A_.mf_butce, "medicines": {},
        "_not": f"{A_.ay} icin ML'den uretildi; weekend_days hafta sonu + resmi tatilleri icerir (baslangic yasak)."}
for u, g in A.groupby("Urun"):
    best = g.sort_values("net_ek_satis", ascending=False).iloc[0]
    pen_is = sum(1 for d in pd.date_range(best["baslangic"], best["bitis"]) if d.dayofweek < 5 and d not in resmi) or 1
    gunluk = best["kampanyali_satis"] / pen_is
    pay = bp[(bp["Urun"] == u) & (bp["menu_str"] == best["menu_str"])].set_index("siparis_tipi")["kutu_payi_%"] / 100
    tiers = {}
    for t in best["menu_str"].split(" | "):
        a, f = map(int, t.split("+"))
        p = float(pay.get(t, 0.0))
        u_is = gunluk * p / a
        tiers[t] = {"a": a, "f": f, "U": [round(u_is if (i + 1) in is_gunu else 0.0, 2) for i in range(len(gunler))]}
    son = float(best["S_i_son_stok"]) if pd.notna(best["S_i_son_stok"]) else 1e9
    data["medicines"][u] = {"S": round(son if A_.ham_stok else son + float(best["N_i_kampanyasiz_ay"]), 1),
                            "N": round(float(best["N_i_kampanyasiz_ay"]), 1),
                            "D": round(float(best["kampanyali_satis"]), 1), "tiers": tiers}
yol = os.path.join(OUT, f"ekip_girdisi_{A_.ay}.json")
json.dump(data, open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(data['medicines'])} urun yazildi: {yol}")