"""
04b_teshis_sicrama.py  -  Model hatalarinin nereden geldigini ve 12-14 Agustos sicramasini inceler.

Okur : cikti/test_tahminleri_istanbul.csv, cikti/istanbul_ana_tablo_temiz.csv
Yazar: cikti/teshis_sicrama_istanbul.txt
"""
import pandas as pd
import numpy as np

BOLGE = "istanbul"
OUT = "cikti"
SICRAMA_BAS, SICRAMA_BIT = "2025-08-12", "2025-08-14"
INCELE = ["BİKTARVY", "LAMPİT"]              # sicrama yapan markalar
KARSILASTIR_BAS, KARSILASTIR_BIT = "2025-06-01", "2025-07-31"   # "normal" donem

satirlar = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); satirlar.append(s)

T = pd.read_csv(f"{OUT}/test_tahminleri_{BOLGE}.csv", parse_dates=["Tarih"])
A = pd.read_csv(f"{OUT}/istanbul_ana_tablo_temiz.csv", parse_dates=["SatisTarihi"], low_memory=False)
H = "AnaMal"

# ---------------------------------------------------------------- 1) Hata nereden geliyor
log("=== 1) HER AY MODEL HATASININ EN BUYUK KAYNAKLARI (urun-ay toplami) ===")
um = T.groupby(["Ay", "Urun"])[[H, "model", "basit"]].sum()
um["model_hata"] = (um["model"] - um[H])
um["basit_hata"] = (um["basit"] - um[H])
for ay, g in um.groupby(level="Ay"):
    top = g.reindex(g["model_hata"].abs().sort_values(ascending=False).index).head(5)
    toplam = g["model_hata"].abs().sum()
    log(f"\n{ay}: toplam mutlak hata {toplam:,.0f} kutu (ay satisi {g[H].sum():,.0f})")
    for (_, u), r in top.iterrows():
        log(f"  {u:22s} gercek {r[H]:>9,.0f} | model {r['model']:>9,.0f} ({r['model_hata']:+,.0f}) "
            f"| basit {r['basit']:>9,.0f} ({r['basit_hata']:+,.0f}) | hatanin %{100*abs(r['model_hata'])/toplam:.0f}'i")

# ---------------------------------------------------------------- 2) Haftalik seyir
log("\n=== 2) SICRAYAN MARKALARIN HAFTALIK SEYRI (gercek / model / basit) ===")
for m in INCELE:
    g = T[T["Marka"] == m].copy()
    if g.empty: continue
    g["Hafta"] = g["Tarih"].dt.to_period("W-SUN").dt.start_time
    w = g.groupby("Hafta")[[H, "model", "basit"]].sum()
    log(f"\n{m}:")
    for h, r in w.iterrows():
        k = "  <-- kampanya" if g.loc[g["Hafta"] == h, "ozel_kampanya"].max() == 1 else ""
        log(f"  {h:%Y-%m-%d}  gercek {r[H]:>8,.0f} | model {r['model']:>8,.0f} | basit {r['basit']:>8,.0f}{k}")

# ---------------------------------------------------------------- 3) Sicrama kimden geldi
log(f"\n=== 3) {SICRAMA_BAS}..{SICRAMA_BIT} SICRAMASININ ANATOMISI (normal donem: {KARSILASTIR_BAS}..{KARSILASTIR_BIT} hafta ici, ozel kampanya disi) ===")
A["isg"] = A["SatisTarihi"].dt.day_of_week < 5
for m in INCELE:
    a = A[A["Marka"] == m]
    s = a[(a["SatisTarihi"] >= SICRAMA_BAS) & (a["SatisTarihi"] <= SICRAMA_BIT)]
    n = a[(a["SatisTarihi"] >= KARSILASTIR_BAS) & (a["SatisTarihi"] <= KARSILASTIR_BIT) & a["isg"] & (a["OzelKampanya"] == 0)]
    if s.empty or n.empty: continue
    sg, ng = s["SatisTarihi"].nunique(), n["SatisTarihi"].nunique()
    log(f"\n{m}:")
    log(f"  gunluk satis       : sicrama {s[H].sum()/sg:>9,.0f} | normal {n[H].sum()/ng:>9,.0f}  (x{(s[H].sum()/sg)/(n[H].sum()/ng):.1f})")
    log(f"  gunluk siparis     : sicrama {len(s)/sg:>9,.0f} | normal {len(n)/ng:>9,.0f}")
    log(f"  gunluk farkli eczane: sicrama {s.groupby('SatisTarihi')['KurumID'].nunique().mean():>8,.0f} | normal {n.groupby('SatisTarihi')['KurumID'].nunique().mean():>9,.0f}")
    log(f"  ort. siparis (kutu): sicrama {s[H].mean():>9,.1f} | normal {n[H].mean():>9,.1f}")
    ec = s.groupby("KurumID")[H].sum().sort_values(ascending=False)
    def gun_top(x, k):   # her gun en buyuk k eczanenin o gunku payi, gunlerin ortalamasi
        return x.groupby("SatisTarihi").apply(lambda g: g.groupby("KurumID")[H].sum().nlargest(k).sum() / g[H].sum()).mean()
    log(f"  bir gunde en buyuk 3 eczanenin payi: sicrama %{100*gun_top(s,3):.0f} | normal %{100*gun_top(n,3):.0f}")
    log(f"  en buyuk 5 siparis (kutu): " + ", ".join(f"{v:,.0f}" for v in s[H].nlargest(5)))
    yeni = ~ec.index.isin(n["KurumID"].unique())
    log(f"  normal donemde hic almamis eczanelerden gelen pay: %{100*ec[yeni].sum()/ec.sum():.0f} ({yeni.sum()} eczane)")
    sb = s.groupby("EczaDeposuSubesi")[H].sum() / s[H].sum()
    nb = n.groupby("EczaDeposuSubesi")[H].sum() / n[H].sum()
    sub = pd.DataFrame({"sicrama_%": 100*sb, "normal_%": 100*nb}).fillna(0).sort_values("sicrama_%", ascending=False).head(5)
    log("  depo subesi paylari (ilk 5):")
    for b, r in sub.iterrows():
        log(f"    {str(b)[:35]:35s} sicrama %{r['sicrama_%']:4.0f} | normal %{r['normal_%']:4.0f}")
    bar = (s["AnaMal"].astype(int).astype(str) + "+" + s["MF"].astype(int).astype(str)).value_counts(normalize=True).head(5)
    log("  en sik secilen barem (AnaMal+MF) sicramada: " + ", ".join(f"{k} %{100*v:.0f}" for k, v in bar.items()))
    # ayni gun ayni eczane ayni satir cok tekrar ediyor mu (cift sayim izi)
    t = s.groupby(["KurumID", "SatisTarihi", "EczaDeposuSubesi", "AnaMal", "MF"]).size()
    tn = n.groupby(["KurumID", "SatisTarihi", "EczaDeposuSubesi", "AnaMal", "MF"]).size()
    log(f"  ayni eczane-gun-sube-barem tekrar orani: sicrama %{100*(t>1).mean():.0f} | normal %{100*(tn>1).mean():.0f}")

# ---------------------------------------------------------------- 4) Sonrasinda dusus var mi (stok yapma)
log("\n=== 4) SICRAMADAN SONRA SATIS DUSTU MU? (is gunu ortalamasi) ===")
d = A[A["isg"]].groupby(["Marka", "SatisTarihi"])[H].sum().reset_index()
for m in INCELE:
    x = d[d["Marka"] == m].set_index("SatisTarihi")[H]
    once = x[KARSILASTIR_BAS:KARSILASTIR_BIT].mean()
    p = [("sicramadan sonraki 2 hafta", "2025-08-15", "2025-08-28"),
         ("sonraki 2-4 hafta", "2025-08-29", "2025-09-11"),
         ("sonraki 4-8 hafta", "2025-09-12", "2025-10-09")]
    log(f"  {m:10s} normal {once:,.0f}/gun | " + " | ".join(f"{ad}: {x[b:e].mean():,.0f} (x{x[b:e].mean()/once:.2f})" for ad, b, e in p))

# ---------------------------------------------------------------- 5) Butun pazar ayni gunlerde sicradi mi
log(f"\n=== 5) {SICRAMA_BAS}..{SICRAMA_BIT} GUNLERINDE HANGI MARKALAR SICRADI? (gercek / basit tahmin) ===")
w = T[(T["Tarih"] >= SICRAMA_BAS) & (T["Tarih"] <= SICRAMA_BIT)].groupby("Marka").agg(
    gercek=(H, "sum"), basit=("basit", "sum"), ozel=("ozel_kampanya", "max"))
w = w[w["basit"] >= 30]
w["oran"] = w["gercek"] / w["basit"]
for mk, r in w.sort_values("oran", ascending=False).head(12).iterrows():
    log(f"  {mk:12s} x{r['oran']:.2f}  (gercek {r['gercek']:>8,.0f}, basit {r['basit']:>8,.0f}){'  ozel kampanya' if r['ozel'] else ''}")
log(f"  kampanyasiz markalarin toplami: x{w.loc[w['ozel']==0,'gercek'].sum()/w.loc[w['ozel']==0,'basit'].sum():.2f}")

# ---------------------------------------------------------------- 6) Eylul'de model neden basitin yarisina dustu
log("\n=== 6) BIKTARVY TABS 15 AGU - 30 EYL: MODELI NE ASAGI CEKIYOR? (is gunleri) ===")
P = pd.read_csv(f"{OUT}/panel_urun_gun_{BOLGE}.csv", parse_dates=["Tarih"], low_memory=False)
u = "BİKTARVY TABS"
x = T[(T["Urun"] == u) & (T["Tarih"] >= "2025-08-15") & (T["Tarih"] <= "2025-09-30")].merge(
    P[P["Urun"] == u][["Tarih", "stok_dun", "stoklu_sube_dun", "stoksuz_payi_dun", "stoksuz_payi_7g", "kampanya_sonrasi_7g"]],
    on="Tarih", how="left")
x = x[x["Tarih"].dt.day_of_week < 5]
log("  tarih       gercek   model   basit  model/basit | stok_dun  stoklu_sube  stoksuz_payi_dun  stoksuz_7g  kamp_sonrasi")
for _, r in x.iterrows():
    log(f"  {r['Tarih']:%Y-%m-%d} {r[H]:>7,.0f} {r['model']:>7,.0f} {r['basit']:>7,.0f}   x{r['model']/max(r['basit'],1):.2f}     "
        f"| {r['stok_dun']:>8,.0f} {r['stoklu_sube_dun']:>8.0f}      {r['stoksuz_payi_dun']:>8.2f}        {r['stoksuz_payi_7g']:>6.2f}      {r['kampanya_sonrasi_7g']:>3.0f}")

# ---------------------------------------------------------------- 7) Buyuk kampanya haftalarinda diger markalar dustu mu
log("\n=== 7) KAMPANYASIZ MARKALARIN HAFTALIK GERCEK/BASIT ORANI (eczane butcesi etkisi var mi?) ===")
T["Hafta"] = T["Tarih"].dt.to_period("W-SUN").dt.start_time
mh = T.groupby(["Hafta", "Marka"]).agg(g=(H, "sum"), b=("basit", "sum"), oz=("ozel_kampanya", "max")).reset_index()
kamp = mh[mh["oz"] == 1].assign(ek=lambda d: d["g"] - d["b"]).groupby("Hafta")["ek"].sum()
dig = mh[mh["oz"] == 0].groupby("Hafta")[["g", "b"]].sum()
dig["oran"] = dig["g"] / dig["b"]
for h, r in dig.iterrows():
    ek = kamp.get(h, 0)
    log(f"  {h:%Y-%m-%d}  kampanyasiz markalar x{r['oran']:.2f} | o hafta kampanyali markalarin ek satisi {ek:>+9,.0f}")
c = pd.concat([dig["oran"], kamp.rename("ek")], axis=1).fillna(0)
log(f"  korelasyon (ek kampanya satisi vs diger markalarin orani): {c['oran'].corr(c['ek']):+.2f}  "
    "(belirgin negatif = buyuk kampanya haftalarinda eczaneler diger ilaclardan kisiyor olabilir)")

open(f"{OUT}/teshis_sicrama_{BOLGE}.txt", "w", encoding="utf-8").write("\n".join(satirlar))
print(f"\nKaydedildi: {OUT}/teshis_sicrama_{BOLGE}.txt")