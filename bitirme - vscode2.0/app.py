"""
MF KAMPANYA PLANLAMA - ARAYUZ
Calistirma (proje klasorunde):  streamlit run app.py
Tarayicida otomatik acilir (acilmazsa: http://localhost:8501).
"""
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
from ayarlar import BOLGE, OUT  # noqa: E402

st.set_page_config(page_title="MF Kampanya Planlama", page_icon="💊", layout="wide")
BILGI = os.path.join(OUT, f"model_bilgi_{BOLGE}.json")
PANEL = os.path.join(OUT, f"panel_urun_gun_{BOLGE}.csv")


def calistir(betik, *arg):
    r = subprocess.run([sys.executable, os.path.join(KLASOR, betik), *arg], capture_output=True, text=True)
    return r.returncode, r.stdout + ("\n" + r.stderr if r.stderr else "")


@st.cache_data
def urun_listesi(degisim):
    p = pd.read_csv(PANEL, usecols=["Marka", "Urun", "Tarih", "AnaMal"], parse_dates=["Tarih"])
    son = p["Tarih"].max()
    aktif = p[(p["Tarih"] > son - pd.Timedelta(days=30)) & (p["AnaMal"] > 0)]
    return sorted(aktif["Marka"].unique()), sorted(aktif["Urun"].unique()), son


def oku(yol):
    return pd.read_csv(yol) if os.path.exists(yol) else None


# ----------------------------------------------------------------------------- KENAR CUBUGU
st.sidebar.title("💊 MF Kampanya Planlama")
st.sidebar.caption(f"Bolge: {BOLGE.title()}")
if not os.path.exists(BILGI) or not os.path.exists(PANEL):
    st.sidebar.error("Model henuz egitilmemis.")
    st.title("Kurulum")
    st.write("ham_veri klasorune depo cikis, depo stok ve kampanya barem dosyalarini koyup asagidaki butona basin.")
    if st.button("Veriyi isle ve modeli egit"):
        with st.spinner("Calisiyor (ilk seferde birkac dakika surebilir)..."):
            kod, cikti = calistir("guncelle.py")
        st.code(cikti[-5000:])
        st.rerun() if kod == 0 else st.error("Hata olustu, cikti yukarida.")
    st.stop()

bilgi = json.load(open(BILGI, encoding="utf-8"))
markalar, urunler, veri_son = urun_listesi(os.path.getmtime(PANEL))
st.sidebar.metric("Veri sonu", str(veri_son.date()))
st.sidebar.metric("Model aylik hata (son 6 ay testi)", f"%{100*bilgi['test_aylik_wape']['model']:.1f}")
st.sidebar.caption(f"Karsilastirma: basit yontemin hatasi %{100*bilgi['test_aylik_wape'].get('basit', float('nan')):.1f} (dusuk = iyi)")
if bilgi.get("aykiri_kampanyalar"):
    st.sidebar.caption("Egitimde kullanilmayan aykiri kampanyalar: " + "; ".join(bilgi["aykiri_kampanyalar"]))
st.sidebar.divider()
st.sidebar.subheader("Veri guncelleme")
st.sidebar.caption("Yeni aylarin dosyalarini ham_veri klasorune koyun, sonra:")
if st.sidebar.button("🔄 Veriyi guncelle"):
    with st.spinner("01 → 02 → 03 → 04 calisiyor..."):
        kod, cikti = calistir("guncelle.py")
    st.session_state["guncelleme_log"] = cikti
    st.cache_data.clear()
    st.rerun()
if "guncelleme_log" in st.session_state:
    with st.sidebar.expander("Son guncelleme ciktisi"):
        st.code(st.session_state["guncelleme_log"][-3000:])
g = oku(os.path.join(OUT, f"dogruluk_gecmisi_{BOLGE}.csv"))
if g is not None:
    with st.sidebar.expander("Dogruluk gecmisi"):
        st.dataframe(g[["veri_son_tarih", "model_aylik_wape_%", "basit_aylik_wape_%", "karar"]], hide_index=True)

# ----------------------------------------------------------------------------- SEKMELER
sek1, sekP, sek2, sek3 = st.tabs(["🔍 Ilac sorgula", "🗓️ Kampanya plani (optimizasyon)",
                                  "📋 Aday kampanyalar (LP girdisi)", "📈 Analizler"])
aylar = [str(p) for p in pd.period_range(veri_son.to_period("M") + 1, periods=24, freq="M")]

with sek1:
    c1, c2, c3 = st.columns([1, 3, 1])
    ay = c1.selectbox("Planlanacak ay", aylar, index=0)
    sec = c2.multiselect("Ilac (marka secince tum ambalajlari gelir)", markalar + urunler, default=markalar[:1])
    senaryo = c3.radio("Senaryo", ["sabit", "trend"], horizontal=True,
                       help="sabit: 2025 sonu seviyesi devam eder. trend: 03'te bulunan surekli artis/azalis surer (yilda en fazla ±%30).")
    c4, c5 = st.columns([3, 1])
    elle = c4.text_input("Elle carpan (istege bagli)", placeholder="ornek: BİKTARVY=1.2, LAMPİT=0.9",
                         help="Sirketin kendi beklentisi: marka satisini bu oranda carpar.")
    secenek = c5.slider("Ilac basina secenek", 3, 10, 5)
    if st.button("Tahmin et", type="primary", disabled=not sec):
        arg = ["--ay", ay, "--ilac", *sec, "--senaryo", senaryo, "--secenek", str(secenek), "--etiket", "app"]
        if elle.strip():
            arg += ["--elle", elle.replace(" ", "")]
        with st.spinner("Hesaplaniyor..."):
            kod, cikti = calistir("05_tahmin_tablosu.py", *arg)
        st.session_state["sorgu"] = (kod, cikti, ay)
    if "sorgu" in st.session_state:
        kod, cikti, ay_s = st.session_state["sorgu"]
        if kod != 0:
            st.error("Hesaplama basarisiz:")
            st.code(cikti[-3000:])
        else:
            for satir in cikti.splitlines():
                if satir.startswith(("NOT:", "UYARI", "BULUNAMADI")):
                    st.warning(satir)
                elif satir.startswith("Seviye:"):
                    st.caption(satir)
            oz = oku(os.path.join(OUT, f"sorgu_{ay_s}_app_ozet.csv"))
            se = oku(os.path.join(OUT, f"sorgu_{ay_s}_app_secenekler.csv"))
            hf = oku(os.path.join(OUT, f"sorgu_{ay_s}_app_haftalik.csv"))
            for _, u in oz.sort_values("N_i_kampanyasiz_ay", ascending=False).iterrows():
                st.subheader(u["Urun"])
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(f"Kampanyasiz {ay_s} satisi", f"{u['N_i_kampanyasiz_ay']:,.0f}",
                          help=f"Aralik: {u['N_i_alt']:,.0f} - {u['N_i_ust']:,.0f} kutu")
                m1.caption(f"aralik {u['N_i_alt']:,.0f} - {u['N_i_ust']:,.0f}")
                m2.metric("Son stok", f"{u['S_i_son_stok']:,.0f}")
                m3.metric("Guvenilirlik", u["guvenilirlik"] if len(str(u["guvenilirlik"])) < 22 else "dikkat",
                          help=str(u["guvenilirlik"]))
                m4.metric("Kampanya etkisi ust siniri", f"x{u['sinir_kisa']:.1f}",
                          help="Markanin gecmis kisa kampanyalarinda is gunu basina satis normalin kac katina cikti (medyan)")
                s_u = se[se["Urun"] == u["Urun"]].copy()
                s_u["not"] = [" | ".join(x for x in [("" if ln == "kisa kampanyada denenmis" else ln),
                                                       ("gecmise gore sinirlandi" if st_ else "")] if x)
                              for ln, st_ in zip(s_u["liste_notu"], s_u["sinira_takildi"])]
                for c_ in ["ay_toplam_tahmin", "ay_toplam_alt", "ay_toplam_ust", "net_ek_satis", "ek_mf", "muadil_kaybi"]:
                    s_u[c_] = s_u[c_].round(0).astype(int)
                st.dataframe(s_u[["sira", "menu_str", "baslangic", "baslangic_gunu", "sure", "ay_toplam_tahmin",
                                  "ay_toplam_alt", "ay_toplam_ust", "net_ek_satis", "ek_mf", "muadil_kaybi", "not"]]
                             .rename(columns={"sira": "#", "menu_str": "barem listesi", "baslangic_gunu": "gun", "sure": "sure (gun)",
                                              "ay_toplam_tahmin": "ay toplami", "ay_toplam_alt": "alt", "ay_toplam_ust": "ust",
                                              "net_ek_satis": "net ek satis", "ek_mf": "ek MF", "muadil_kaybi": "muadil kaybi"}),
                             hide_index=True)
                h = hf[hf["Urun"] == u["Urun"]].drop(columns="Urun").set_index("hafta").round(0).astype(int)
                st.caption("Haftalik satis: sutunlar kampanyanin hangi hafta basladigini gosterir")
                st.bar_chart(h.drop(index="AY TOPLAMI", errors="ignore"), stack=False, height=260)
                with st.expander("Haftalik tablo"):
                    st.dataframe(h)
                st.divider()
            st.download_button("Secenekleri indir (CSV)", se.to_csv(index=False).encode("utf-8-sig"),
                               f"secenekler_{ay_s}.csv", "text/csv")
            with st.expander("Tam metin ciktisi"):
                st.code(cikti)

with sekP:
    st.write("Tum (ya da secilen) ilaclar icin, kisitlara uyan ve toplam net ek satisi en buyuk kampanya plani. "
             "Her ilaca ayda en fazla bir kampanya; adaylar ML'in hesapladigi gecmiste kullanilmis barem listeleri ve surelerdir.")
    p1, p2, p3, p4 = st.columns(4)
    ayP = p1.selectbox("Ay", aylar, index=0, key="ayP")
    cmax = p2.number_input("Ayni gun en fazla kampanya (Cmax)", 1, 50, 3)
    lmin, lmax = p3.slider("Kampanya suresi (gun)", 1, 15, (1, 10))
    senP = p4.radio("Senaryo", ["sabit", "trend"], horizontal=True, key="senP")
    q1, q2, q3 = st.columns(3)
    butce_var = q1.checkbox("Ek MF butcesi siniri")
    butce = q1.number_input("Ek MF butcesi (kutu)", 0.0, 1e9, 5000.0, step=500.0, disabled=not butce_var)
    lam = q2.number_input("1 bedava kutunun maliyeti (ucretli kutu cinsinden, λ)", 0.0, 10.0, 0.0, step=0.1,
                          help="0: MF sadece butceyle sinirlanir. 1: bir bedava kutu bir ucretli kutu kadar maliyetli sayilir.")
    stok = q3.radio("Stok kisiti", ["yok", "ek ihtiyac <= son stok", "ay ici stok girisi yok"],
                    help="Son stok sadece veri sonundaki depo stogudur. 'ay ici stok girisi yok' cok kisitlayicidir (ekip modelindeki kural).")
    r1, r2 = st.columns([3, 1])
    ilacP = r1.multiselect("Sadece bu ilaclar (bos = hepsi)", markalar + urunler, key="ilacP")
    guv = r2.checkbox("Yeni / dusuk hacimli urunleri dahil etme", value=True)
    nl = r2.checkbox("Sadece liste degisikligi olan kampanyalar", value=False,
                     help="Isaretlenirse, urunun normal barem listesiyle yapilan kisa kampanyalar (ornek LAMPIT'in tum "
                          "kampanyalari) adaylardan cikarilir.")
    if st.button("Plani olustur", type="primary"):
        arg = ["--ay", ayP, "--cmax", str(cmax), "--lmin", str(lmin), "--lmax", str(lmax), "--lambda-mf", str(lam),
               "--senaryo", senP, "--etiket", "app"]
        if butce_var:
            arg += ["--mf-butce", str(butce)]
        if stok != "yok":
            arg += ["--stok-kisiti"] + (["--stok-yenilenmez"] if stok == "ay ici stok girisi yok" else [])
        if guv:
            arg += ["--guvenilmezleri-cikar"]
        if nl:
            arg += ["--normal-listeyi-cikar"]
        if ilacP:
            arg += ["--ilac", *ilacP]
        with st.spinner("Adaylar hesaplanip optimizasyon cozuluyor (ilk seferde 05 de calisir)..."):
            kod, cikti = calistir("06_optimizasyon.py", *arg)
        st.session_state["plan"] = (kod, cikti, ayP)
    if "plan" in st.session_state:
        kod, cikti, aP = st.session_state["plan"]
        if kod != 0:
            st.error("Basarisiz:")
            st.code(cikti[-3000:])
        else:
            oz = json.load(open(os.path.join(OUT, f"plan_ozet_{aP}_app.json"), encoding="utf-8"))
            pl = oku(os.path.join(OUT, f"plan_{aP}_app.csv"))
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Kampanya sayisi", oz["kampanya_sayisi"])
            m2.metric("Kampanyasiz ay toplami", f"{oz['kampanyasiz_toplam']:,.0f}")
            m3.metric("Planla ay toplami", f"{oz['kampanyasiz_toplam'] + oz['net_ek_satis']:,.0f}",
                      delta=f"{oz['net_ek_satis']:+,.0f} net ek satis")
            m4.metric("Ek MF (bedava kutu)", f"{oz['ek_mf']:+,.0f}")
            m5.metric("Cozum", oz["durum"])
            if len(pl):
                st.subheader("Plan")
                for c_ in ["net_ek_satis", "ek_mf", "ay_toplam_tahmin", "ay_toplam_alt", "ay_toplam_ust"]:
                    pl[c_] = pl[c_].round(0).astype(int)
                st.dataframe(pl[["Urun", "menu_str", "baslangic", "baslangic_gunu", "bitis", "sure", "net_ek_satis", "ek_mf",
                                 "ay_toplam_tahmin", "ay_toplam_alt", "ay_toplam_ust", "guvenilirlik"]]
                             .rename(columns={"menu_str": "barem listesi", "baslangic_gunu": "gun", "sure": "sure (gun)",
                                              "net_ek_satis": "net ek satis", "ek_mf": "ek MF", "ay_toplam_tahmin": "ay toplami",
                                              "ay_toplam_alt": "alt", "ay_toplam_ust": "ust"}), hide_index=True)
                tk = oku(os.path.join(OUT, f"plan_takvim_{aP}_app.csv"))
                st.caption(f"Gun gun aktif kampanya sayisi (Cmax = {cmax})")
                st.bar_chart(tk.set_index("Tarih")["aktif_kampanya"], height=200)
                hf = oku(os.path.join(OUT, f"plan_haftalik_{aP}_app.csv"))
                with st.expander("Haftalik plan (kampanya penceresi satisi is gunlerine esit dagitildi)"):
                    st.dataframe(hf, hide_index=True)
                st.download_button("Plani indir (CSV)", pl.to_csv(index=False).encode("utf-8-sig"), f"plan_{aP}.csv", "text/csv")
            if oz.get("secilmeyen"):
                st.info("Kampanyasi deger getirip kisitlar yuzunden secilmeyen: " + ", ".join(oz["secilmeyen"]))
            with st.expander("Optimizasyon raporu"):
                st.code(cikti)
    with st.expander("Ekip MILP'i (Gurobi) icin girdi dosyasi"):
        st.caption("ML ciktisindan ekibin Progress Report II modelinin bekledigi JSON'u (S, N, D, U) uretir.")
        if st.button("JSON uret"):
            arg = ["--ay", ayP, "--cmax", str(cmax), "--lmin", str(max(lmin, 1)), "--lmax", str(lmax)]
            if ilacP:
                arg += ["--ilac", *ilacP]
            if butce_var:
                arg += ["--mf-butce", str(butce)]
            kod, cikti = calistir("06b_ekip_modeli_girdisi.py", *arg)
            yolj = os.path.join(OUT, f"ekip_girdisi_{ayP}.json")
            if kod == 0 and os.path.exists(yolj):
                st.download_button("JSON indir", open(yolj, "rb").read(), os.path.basename(yolj), "application/json")
            else:
                st.code(cikti)

with sek2:
    st.write("Tum urunler icin aday kampanya tablosu (LP girdisi). Her urunden en fazla bir aday secilir; "
             "ayni anda kampanya siniri, stok ve MF butcesi LP'nin kisitlaridir.")
    ay2 = st.selectbox("Ay", aylar, index=0, key="ay2")
    senaryo2 = st.radio("Senaryo", ["sabit", "trend"], horizontal=True, key="sen2")
    if st.button("LP tablosunu uret", type="primary"):
        with st.spinner("Tum urunler hesaplaniyor (biraz surebilir)..."):
            kod, cikti = calistir("05_tahmin_tablosu.py", "--ay", ay2, "--senaryo", senaryo2)
        if kod != 0:
            st.error("Basarisiz")
            st.code(cikti[-3000:])
        else:
            st.session_state["lp"] = ay2
    if "lp" in st.session_state:
        a2 = st.session_state["lp"]
        uo = oku(os.path.join(OUT, f"urun_ozet_{a2}_{BOLGE}.csv"))
        ad = os.path.join(OUT, f"aday_kampanyalar_{a2}_{BOLGE}.csv")
        st.subheader(f"{a2} urun ozeti")
        st.dataframe(uo, hide_index=True)
        if os.path.exists(ad):
            st.download_button("Aday kampanya tablosunu indir (LP girdisi, CSV)", open(ad, "rb").read(),
                               os.path.basename(ad), "text/csv")
            st.download_button("Urun ozetini indir (N_i, S_i)", uo.to_csv(index=False).encode("utf-8-sig"),
                               f"urun_ozet_{a2}.csv", "text/csv")

with sek3:
    for ad, yol in [("Model test raporu", f"model_raporu_{BOLGE}.txt"),
                    ("Mevsimsellik ve kanibalizasyon", "mevsim_kanibal_raporu.txt"),
                    ("Veri kalite raporu", f"kalite_raporu_{BOLGE}.txt")]:
        y = os.path.join(OUT, yol)
        if os.path.exists(y):
            with st.expander(ad):
                st.code(open(y, encoding="utf-8").read())
    me = oku(os.path.join(OUT, f"mevsim_endeksi_{BOLGE}.csv"))
    if me is not None and (me["Marka"] == "_PAZAR_").any():
        st.subheader("Pazar geneli aylik endeks")
        st.bar_chart(me[me["Marka"] == "_PAZAR_"].set_index("takvim_ay")["endeks"], height=220)