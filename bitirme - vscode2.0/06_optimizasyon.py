"""
ADIM 6 - KAMPANYA PLANI OPTIMIZASYONU (aday secimli MILP)
Once : 05_tahmin_tablosu.py (yoksa bu betik kendisi calistirir)
Sonra: python 06_optimizasyon.py --ay 2026-01 --cmax 3
       python 06_optimizasyon.py --ay 2026-01 --cmax 2 --mf-butce 5000 --lambda-mf 0.5 --ilac biktarvy lampit
Cozucu: SciPy HiGHS (ucretsiz, ek kurulum yok). --cozucu gurobi ile Gurobi (lisans gerekir).

MODEL (ekip MILP'inin aday seciminde yeniden formulasyonu; Progress Report II kurallari korunur)
  Aday c = (urun i, gecmiste kullanilmis barem listesi m, baslangic gunu, sure). ML her aday icin gun gun
  kampanyali / kampanyasiz satisi, kampanya sonrasi 7 gunluk kaybi ve MF'yi onceden hesapladi (05).
  Karar   : z_c = 1 -> aday c uygulanir
  Amac    : max  sum_c z_c * (net_ek_satis_c - lambda * ek_MF_c)
            (net ek satis = kampanyali - kampanyasiz - kampanya sonrasi kayip - muadil kaybi; lambda = 1 MF kutusunun
             kac ucretli kutuya bedel sayildigi; 0 = MF'yi sadece butceyle sinirla)
  Kisitlar:
   (1) her urune ayda en fazla 1 kampanya              sum_{c in i} z_c <= 1
   (2) ayni gun en fazla Cmax kampanya                  sum_{c aktif d} z_c <= Cmax   her gun d
   (3) MF butcesi (istege bagli)                         sum_c z_c * ek_MF_c <= B
   (4) stok (istege bagli)                               sum_{c in i} z_c (ek satis_c + ek MF_c) <= S_i
       (normal talep duzenli girisle karsilanir; --stok-yenilenmez ile ekip kurali: N_i(1+mf_i) + ... <= S_i)
   (5) sure Lmin..Lmax, (6) hafta sonu / tatil / arife / ayin son is gunu baslamaz, (7) kampanya tek blok:
       adaylarin tanimiyla saglanir (05 sadece bu kurallara uyan adaylari uretir)
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
from ayarlar import BOLGE, OUT, tatiller  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ay", required=True, help="planlanacak ay, ornek 2026-01")
ap.add_argument("--cmax", type=int, default=3, help="ayni gun en fazla kac kampanya")
ap.add_argument("--mf-butce", type=float, default=None, help="kampanyalarin getirdigi EK bedava kutu ust siniri (bos = sinirsiz)")
ap.add_argument("--lambda-mf", type=float, default=0.0, help="1 ek MF kutusunun maliyeti (ucretli kutu cinsinden)")
ap.add_argument("--lmin", type=int, default=1)
ap.add_argument("--lmax", type=int, default=31)
ap.add_argument("--ilac", nargs="*", default=None, help="sadece bu ilaclar (bos = hepsi)")
ap.add_argument("--stok-kisiti", action="store_true",
                help="kampanyanin EK ihtiyaci (ek satis + ek MF) son stoku asamaz (normal talep duzenli stok girisiyle karsilanir)")
ap.add_argument("--stok-yenilenmez", action="store_true",
                help="--stok-kisiti ile: ay icinde hic stok girisi olmaz -> N(1+mf) + ek <= son stok (ekip MILP'indeki kural)")
ap.add_argument("--guvenilmezleri-cikar", action="store_true", help="yeni/gecmisi kisa ve dusuk hacimli urunlere kampanya onerme")
ap.add_argument("--senaryo", choices=["sabit", "trend"], default="sabit")
ap.add_argument("--cozucu", choices=["highs", "gurobi"], default="highs")
ap.add_argument("--etiket", default="", help="cikti dosya adi eki")
ap.add_argument("--zaman-siniri", type=float, default=60, help="saniye")
A_ = ap.parse_args()
AY = A_.ay
ET = A_.etiket or BOLGE
rapor = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.append(s)


def norm(x):
    tr = str.maketrans("İIıiŞşĞğÜüÖöÇç", "IIIISSGGUUOOCC")
    return " ".join(str(x).translate(tr).upper().split())


# ----------------------------------------------------------------------------- 1) ADAYLAR (05'ten)
aday_yol = os.path.join(OUT, f"aday_kampanyalar_{AY}_{BOLGE}.csv")
ozet_yol = os.path.join(OUT, f"urun_ozet_{AY}_{BOLGE}.csv")
guncel = os.path.exists(aday_yol) and os.path.exists(ozet_yol)
if guncel:
    s0 = pd.read_csv(aday_yol, usecols=["senaryo"], nrows=1)["senaryo"].iloc[0]
    guncel = str(s0).startswith(A_.senaryo) and os.path.getmtime(aday_yol) > os.path.getmtime(os.path.join(OUT, f"model_{BOLGE}.json"))
if not guncel:
    log(f"Aday tablosu yok ya da eski -> 05 calistiriliyor ({AY}, senaryo {A_.senaryo})...")
    r = subprocess.run([sys.executable, os.path.join(KLASOR, "05_tahmin_tablosu.py"), "--ay", AY, "--senaryo", A_.senaryo],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("05 basarisiz:\n" + r.stdout[-2000:] + r.stderr[-2000:])
A = pd.read_csv(aday_yol, parse_dates=["baslangic", "bitis"])
U = pd.read_csv(ozet_yol)
if A_.ilac:
    sec = pd.Series(False, index=A.index)
    for q in A_.ilac:
        sec |= A["Urun"].map(norm).str.contains(norm(q), regex=False)
    A, U = A[sec], U[U["Urun"].isin(A.loc[sec, "Urun"])]
    if A.empty:
        sys.exit("Secilen ilaclar icin aday yok.")

ay_bas = pd.Timestamp(f"{AY}-01")
ay_son = ay_bas + pd.offsets.MonthEnd(0)
gunler = pd.date_range(ay_bas, ay_son)
tum = len(A)
A = A[(A["sure"] >= A_.lmin) & (A["sure"] <= A_.lmax)]
A["deger"] = A["net_ek_satis_muadil_dahil"] - A_.lambda_mf * A["ek_mf"]
if A_.guvenilmezleri_cikar:
    A = A[~A["guvenilirlik"].astype(str).str.contains("yeni|dusuk hacim")]
A = A[A["deger"] > 0].reset_index(drop=True)          # deger getirmeyen aday hic secilmez
log(f"=== {AY} KAMPANYA PLANI OPTIMIZASYONU ===")
log(f"Kisitlar: Cmax={A_.cmax} | sure {A_.lmin}-{A_.lmax} gun | MF butcesi={A_.mf_butce if A_.mf_butce is not None else 'yok'} "
    f"| lambda(MF)={A_.lambda_mf} | stok kisiti={('yok' if not A_.stok_kisiti else ('var, ay ici giris yok' if A_.stok_yenilenmez else 'var (ek ihtiyac <= son stok)'))} | senaryo={A_.senaryo}")
log(f"Aday: {tum:,} -> deger getiren ve kurallara uyan {len(A):,} ({A['Urun'].nunique()} urun)")

# ----------------------------------------------------------------------------- 2) MILP
n = len(A)
plan = A.iloc[0:0].copy()
durum = "aday yok"
if n:
    from scipy.optimize import LinearConstraint, milp
    from scipy.sparse import csr_matrix, lil_matrix
    satir, alt, ust, adlar = [], [], [], []
    urunler = sorted(A["Urun"].unique())
    M = lil_matrix((len(urunler) + len(gunler) + 1 + len(urunler), n))
    r = 0
    for u in urunler:                                                 # (1) urun basina en fazla 1
        M[r, np.where(A["Urun"].to_numpy() == u)[0]] = 1
        alt.append(-np.inf), ust.append(1), adlar.append(("urun", u))
        r += 1
    bas, bit = A["baslangic"].to_numpy(), A["bitis"].to_numpy()
    for d in gunler:                                                  # (2) Cmax
        aktif = np.where((bas <= np.datetime64(d)) & (bit >= np.datetime64(d)))[0]
        M[r, aktif] = 1
        alt.append(-np.inf), ust.append(A_.cmax), adlar.append(("gun", d))
        r += 1
    if A_.mf_butce is not None:                                       # (3) MF butcesi
        M[r, :] = A["ek_mf"].to_numpy()
        alt.append(-np.inf), ust.append(A_.mf_butce), adlar.append(("mf", None))
        r += 1
    if A_.stok_kisiti:                                                # (4) stok
        mfn = U.set_index("Urun")["mf_orani_normal"]
        for u in urunler:
            idx = np.where(A["Urun"].to_numpy() == u)[0]
            Ni, Si = A["N_i_kampanyasiz_ay"].iloc[idx[0]], A["S_i_son_stok"].iloc[idx[0]]
            if pd.isna(Si):
                bos = np.inf
            elif A_.stok_yenilenmez:
                bos = max(0.0, Si - Ni * (1 + mfn.get(u, 0.0)))
            else:
                bos = Si
            M[r, idx] = (A["ek_satis"].iloc[idx] + A["ek_mf"].iloc[idx]).to_numpy()
            alt.append(-np.inf), ust.append(bos), adlar.append(("stok", u))
            r += 1
    M = csr_matrix(M[:r])
    c = -A["deger"].to_numpy()
    if A_.cozucu == "gurobi":
        import gurobipy as gp
        from gurobipy import GRB
        g = gp.Model("kampanya_plani")
        g.Params.OutputFlag = 0
        g.Params.TimeLimit = A_.zaman_siniri
        z = g.addMVar(n, vtype=GRB.BINARY)
        g.setObjective(-c @ z, GRB.MAXIMIZE)
        ub = np.array(ust, dtype=float)
        g.addConstr(M @ z <= np.where(np.isinf(ub), 1e12, ub))
        g.optimize()
        sec = z.X > 0.5 if g.SolCount else np.zeros(n, bool)
        durum = {GRB.OPTIMAL: "optimal"}.get(g.Status, f"gurobi durum {g.Status}")
    else:
        res = milp(c, constraints=LinearConstraint(M, np.array(alt), np.array(ust)), integrality=np.ones(n),
                   bounds=(0, 1), options={"time_limit": A_.zaman_siniri, "disp": False})
        sec = (res.x > 0.5) if res.x is not None else np.zeros(n, bool)
        durum = "optimal" if res.status == 0 else res.message
    plan = A[sec].sort_values("baslangic").copy()
    # kisit kullanimi
    kullanim = M @ sec.astype(float)
    dolu_gun = [adlar[i][1] for i in range(r) if adlar[i][0] == "gun" and kullanim[i] >= A_.cmax - 1e-9]
    mf_kul = float(plan["ek_mf"].sum())

log(f"Cozum: {durum} | secilen kampanya: {len(plan)}")

# ----------------------------------------------------------------------------- 3) SONUC
N_top = U["N_i_kampanyasiz_ay"].sum()
log(f"\nKampanyasiz ay toplami (secilen urunler): {N_top:,.0f} kutu")
if len(plan):
    log(f"Plan ile ay toplami: {N_top + plan['net_ek_satis'].sum():,.0f} kutu | net ek satis {plan['net_ek_satis'].sum():+,.0f} "
        f"| ek MF {plan['ek_mf'].sum():+,.0f} | toplam kampanya MF'i {plan['kampanya_mf'].sum():,.0f}")
    ust_sinir = A.groupby("Urun")["deger"].max().sum()
    log(f"Kisitsiz ust sinir (her urun kendi en iyi adayini yapsa): deger {ust_sinir:,.0f} -> plan {plan['deger'].sum():,.0f} "
        f"(kisitlarin bedeli %{100*(1 - plan['deger'].sum()/max(ust_sinir, 1e-9)):.0f})")
    log("\nKAMPANYA PLANI:")
    for _, p in plan.iterrows():
        log(f"  {p['Urun']:20s} {p['menu_str'][:30]:30s} {p['baslangic']:%d.%m} {p['baslangic_gunu']} -> {p['bitis']:%d.%m} "
            f"({int(p['sure'])}g) | net ek {p['net_ek_satis']:+,.0f} | ek MF {p['ek_mf']:+,.0f} | {p['guvenilirlik']}")
    if dolu_gun:
        log(f"\nCmax dolu gunler ({len(dolu_gun)}): " + ", ".join(f"{d:%d.%m}" for d in dolu_gun[:15]) + (" ..." if len(dolu_gun) > 15 else ""))
    if A_.mf_butce is not None:
        log(f"MF butcesi kullanimi: {mf_kul:,.0f} / {A_.mf_butce:,.0f}")
secilmeyen = sorted(set(A["Urun"]) - set(plan["Urun"]))
if secilmeyen:
    log(f"\nKampanya degeri olup secilmeyen urunler ({len(secilmeyen)}; Cmax / butce / stok yuzunden): "
        + ", ".join(secilmeyen[:20]) + (" ..." if len(secilmeyen) > 20 else ""))
degersiz = sorted(set(U["Urun"]) - set(A["Urun"]))
if degersiz:
    log(f"Hic deger getiren kampanyasi olmayan urunler ({len(degersiz)}): " + ", ".join(degersiz[:20]) + (" ..." if len(degersiz) > 20 else ""))

# Haftalik plan (kampanya penceresi satisi pencerenin is gunlerine esit dagitildi)
resmi, arife, _ = tatiller([ay_bas.year])
isg = pd.Series([(d.dayofweek < 5) and (d not in resmi) for d in gunler], index=gunler)
hafta_no = {d: (d.day - 1) // 7 + 1 for d in gunler}
hs = []
for _, p in plan.iterrows():
    pg = [d for d in pd.date_range(p["baslangic"], p["bitis"]) if isg.get(d, False)] or list(pd.date_range(p["baslangic"], p["bitis"]))
    for d in pg:
        hs.append({"Hafta": hafta_no[d], "Urun": p["Urun"], "Barem_listesi": p["menu_str"], "Aktif_is_gunu": 1,
                   "Kampanyali_satis": p["kampanyali_satis"] / len(pg), "Ek_satis": p["ek_satis"] / len(pg),
                   "Kampanya_MF": p["kampanya_mf"] / len(pg)})
H = (pd.DataFrame(hs).groupby(["Hafta", "Urun", "Barem_listesi"], as_index=False).sum().round(0)
     if hs else pd.DataFrame(columns=["Hafta", "Urun", "Barem_listesi", "Aktif_is_gunu", "Kampanyali_satis", "Ek_satis", "Kampanya_MF"]))
if len(H):
    log("\nHAFTALIK KAMPANYA PLANI (hafta 1 = ayin 1-7'si):")
    log(H.to_string(index=False))

# Gunluk takvim: hangi gun kac kampanya aktif
takvim = pd.DataFrame({"Tarih": gunler, "aktif_kampanya": [int(((plan["baslangic"] <= d) & (plan["bitis"] >= d)).sum()) for d in gunler]})

kol = ["Urun", "Marka", "menu_str", "baslangic", "baslangic_gunu", "bitis", "sure", "kampanyali_satis", "kampanyasiz_satis_pencere",
       "ek_satis", "sonrasi_7g_kayip", "muadil_kaybi", "net_ek_satis", "ek_mf", "kampanya_mf", "N_i_kampanyasiz_ay", "ay_toplam_tahmin",
       "ay_toplam_alt", "ay_toplam_ust", "S_i_son_stok", "guvenilirlik"]
pl = plan[kol].copy()
pl["baslangic"], pl["bitis"] = pl["baslangic"].dt.date, pl["bitis"].dt.date
pl.to_csv(os.path.join(OUT, f"plan_{AY}_{ET}.csv"), index=False, encoding="utf-8-sig")
H.to_csv(os.path.join(OUT, f"plan_haftalik_{AY}_{ET}.csv"), index=False, encoding="utf-8-sig")
takvim.to_csv(os.path.join(OUT, f"plan_takvim_{AY}_{ET}.csv"), index=False, encoding="utf-8-sig")
ozet = {"ay": AY, "durum": str(durum), "kampanya_sayisi": int(len(plan)), "kampanyasiz_toplam": float(N_top),
        "net_ek_satis": float(plan["net_ek_satis"].sum()), "ek_mf": float(plan["ek_mf"].sum()),
        "kampanya_mf": float(plan["kampanya_mf"].sum()), "secilmeyen": secilmeyen, "degersiz": degersiz,
        "parametreler": vars(A_)}
json.dump(ozet, open(os.path.join(OUT, f"plan_ozet_{AY}_{ET}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
open(os.path.join(OUT, f"plan_raporu_{AY}_{ET}.txt"), "w", encoding="utf-8").write("\n".join(rapor))
print(f"\nKaydedildi: {OUT}/plan_{AY}_{ET}.csv, plan_haftalik_..., plan_takvim_..., plan_raporu_...")