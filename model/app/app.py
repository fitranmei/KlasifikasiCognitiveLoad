"""Dasbor penelusuran hasil klasifikasi beban kognitif batch 10 (Iterasi 2).

    .venv\\Scripts\\python.exe -m streamlit run app.py

Keempat tab menggunakan hasil pengujian partisipan dalam paket app_data/.
Pilihan partisipan dan kejadian berada pada tab Simulasi. Tab Penjelasan model
mengikuti kejadian yang dipilih di sana.

Bahasa antarmuka ditujukan bagi pembaca awam: Tahap 1 ditampilkan sebagai pertanyaan
"sedang mengerjakan soal?" dan Tahap 2 sebagai "bebannya berlebih?". Skor dan ambang
selalu ditampilkan di bawah kartu, dan rincian metrik tersedia pada tab Detail teknis.
"""
import altair as alt
import pandas as pd
import streamlit as st

from verify_data import ACTIVE_S2, CLASSES, decide, DEFAULT, ZERO_FRACTION, PackageError, load_package

st.set_page_config(page_title="Sistem Simulasi Klasifikasi Beban Kognitif", layout="wide")

BLUE, BLUE_DARK, INK, MUTED, LINE, GREY = "#1F5FBF", "#174A96", "#1B2230", "#6B7480", "#D9DEE5", "#9AA3AF"
TITLE = {"Zero": "Zero Load", "NonOverload": "Non-Overload", "Overload": "Overload"}
FEATURE = {
    "rmssd_ms": "RMSSD", "sdnn_ms": "SDNN", "rmssd_baseline_ratio": "Rasio RMSSD terhadap baseline",
    "blink_rate_per_minute": "Frekuensi kedipan", "ear_left_mean": "EAR kiri, rata-rata",
    "ear_left_std": "EAR kiri, simpangan", "ear_right_mean": "EAR kanan, rata-rata",
    "ear_right_std": "EAR kanan, simpangan", "iris_size_estimate_mean": "Ukuran iris, rata-rata",
    "iris_size_estimate_std": "Ukuran iris, simpangan", "head_pitch_mean": "Pitch kepala, rata-rata",
    "head_pitch_std": "Pitch kepala, simpangan", "head_yaw_mean": "Yaw kepala, rata-rata",
    "head_yaw_std": "Yaw kepala, simpangan",
}
GROUP = {"rmssd_ms": "HRV", "sdnn_ms": "HRV", "rmssd_baseline_ratio": "HRV",
         **{k: "Mata" for k in FEATURE if k.startswith(("blink", "ear", "iris"))},
         **{k: "Kepala" for k in FEATURE if k.startswith("head")}}
STEPS = ["Potongan rekaman", "Sedang mengerjakan soal?", "Bebannya berlebih?", "Kenyataan"]
OVERLOAD_RATING = 7

st.markdown(f"""
<style>
  .block-container {{padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1440px;}}
  html, body, [class*="css"] {{font-variant-numeric: tabular-nums;}}
  [data-testid="stHeading"] h1, h1 {{font-size: 2rem !important; font-weight: 600 !important; letter-spacing: 0 !important; padding: 0 0 0.25rem 0 !important; color: {BLUE_DARK} !important;}}
  [data-testid="stHeading"] h3, h3 {{font-size: 1.15rem !important; font-weight: 500 !important; letter-spacing: 0 !important;}}
  [data-baseweb="tab-list"] button p {{font-size: 0.95rem;}}
  .sub {{color: {MUTED}; font-size: 0.95rem; max-width: 560px; line-height: 1.5;}}
  .note {{color: {MUTED}; font-size: 0.85rem;}}
  .stat {{border: 1px solid {LINE}; border-radius: 12px; padding: 16px 20px; background: #FFFFFF; height: 100%;}}
  .stat .k {{color: {MUTED}; font-size: 0.85rem; margin-bottom: 4px;}}
  .stat .v {{color: {INK}; font-size: 1.6rem; font-weight: 500; line-height: 1.2;}}
  .stat .s {{color: {MUTED}; font-size: 0.8rem; margin-top: 4px;}}
  .rec {{display: grid; grid-template-columns: 120px 1fr 72px; align-items: center; gap: 12px; margin: 12px 0;}}
  .rec .n {{color: {INK}; font-size: 0.92rem;}}
  .rec .bar {{background: #E8ECF1; border-radius: 4px; height: 8px;}}
  .rec .bar div {{background: {BLUE}; border-radius: 4px; height: 8px;}}
  .rec .c {{color: {MUTED}; font-size: 0.85rem; text-align: right;}}
  .head {{display: flex; align-items: baseline; gap: 12px; margin: 4px 0 12px 0;}}
  .head .t {{font-size: 1.15rem; font-weight: 500; color: {INK};}}
  .head .m {{color: {MUTED}; font-size: 0.9rem;}}
  .card {{border: 1px solid {LINE}; border-radius: 12px; padding: 16px; background: #FFFFFF; min-height: 212px;}}
  .card.now {{border-color: {BLUE}; box-shadow: inset 0 0 0 1px {BLUE};}}
  .card .ct {{color: {MUTED}; font-size: 0.85rem; margin-bottom: 8px;}}
  .card.now .ct {{color: {BLUE_DARK}; font-weight: 500;}}
  .card .big {{color: {INK}; font-size: 1.45rem; font-weight: 500; line-height: 1.2; margin-bottom: 12px;}}
  .card.todo .big, .card.skip .big {{color: #B8BFC8;}}
  .card .row {{display: flex; justify-content: space-between; gap: 8px; border-top: 1px solid #EEF1F4; padding: 6px 0; font-size: 0.85rem; color: {MUTED};}}
  .card .row b {{color: {INK}; font-weight: 500;}}
  .card .row b.ok {{color: #2E7D4F;}}
  .card .row b.bad {{color: #B3261E;}}
  .mini {{position: relative; background: #E8ECF1; border-radius: 4px; height: 8px; margin: 12px 0 4px 0;}}
  .mini .fill {{background: {BLUE}; border-radius: 4px; height: 8px;}}
  .mini .mark {{position: absolute; top: -4px; height: 16px; border-left: 2px solid {INK};}}
  .fig {{color: {INK}; font-size: 2rem; font-weight: 500; line-height: 1.1; margin-top: 16px;}}
  [data-testid="stTable"] table {{font-size: 0.9rem;}}
  [data-testid="stTable"] td {{text-align: right;}}
</style>
""", unsafe_allow_html=True)


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def pct_pair(a, b):
    """Dua persentase tanpa desimal; desimal ditambah bila pembulatan membuat keduanya tampak sama."""
    for d in (0, 1, 2, 3):
        if pct(a, d) != pct(b, d):
            return pct(a, d), pct(b, d)
    return pct(a, 3), pct(b, 3)


def stat(col, label, value, sub=""):
    col.markdown(f'<div class="stat"><div class="k">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def feat(name):
    kind, base = name.split(":", 1)
    label = FEATURE.get(base, base)
    return f"Δ {label}" if kind == "dlt" else label


def bars(s, title, up, down, height=None):
    s = s[s != 0].sort_values(key=abs, ascending=False).head(10)
    df = pd.DataFrame({"Indikator": [feat(i) for i in s.index], "Kontribusi": s.to_numpy()})
    df["Arah"] = df.Kontribusi.map(lambda v: up if v > 0 else down)
    ch = alt.Chart(df).mark_bar(height=16).encode(
        x=alt.X("Kontribusi:Q", title=title, axis=alt.Axis(labelExpr="replace(format(datum.value, '.2~f'), '.', ',')")),
        y=alt.Y("Indikator:N", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
        color=alt.Color("Arah:N", scale=alt.Scale(domain=[up, down], range=[BLUE, GREY]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=0, columns=1)),
        tooltip=["Indikator", alt.Tooltip("Kontribusi:Q", format=".4f")])
    return ch.properties(height=height or 30 * len(df) + 70)


header = st.container()
tab_sim, tab_sum, tab_int, tab_eval = st.tabs(
    ["Simulasi", "Hasil keseluruhan", "Penjelasan model", "Detail teknis"])


@st.cache_data
def data(stamp):
    """Periksa ulang bila manifes atau salah satu berkas paket berubah."""
    return load_package()


try:
    D = data(tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(DEFAULT.iterdir())))
except (PackageError, OSError, KeyError, ValueError, TypeError) as e:
    st.error(f"Paket data tidak dapat dimuat: {e}. Periksa paket dengan verify_data.py.")
    st.stop()

U, W, M, P = D["units"], D["windows"], D["metrics"], D["participants"]
N_PART, N_SEG, N_EP = U.participant.nunique(), int((U.kind == "segmen").sum()), int((U.kind == "episode").sum())

# ---------------------------------------------------------------- pilihan
FILTERS = ("f_true", "f_pred", "f_ok")
for k in FILTERS:
    st.session_state.setdefault(k, "Semua")
inv = {v: k for k, v in TITLE.items()}

EXAMPLES = {  # judul singkat: (partisipan, kejadian, keterangan)
    TITLE["Zero"]: ("P15", "J01", "Zero Load yang dikenali"),
    TITLE["NonOverload"]: ("P16", "E07", "Non-Overload yang dikenali"),
    TITLE["Overload"]: ("P01", "E09", "Overload yang dikenali"),
    "Dikira jeda": ("P06", "E02", "soal yang dikira jeda"),
    "Terlewat": ("P06", "E13", "Overload yang terlewat"),
}
EXAMPLES = {k: v for k, v in EXAMPLES.items() if ((U.participant == v[0]) & (U.unit == v[1])).any()}

def clear_filters():
    for k in FILTERS:
        st.session_state[k] = "Semua"


def pick_example():
    ex = st.session_state.get("ex_pick")
    if ex:
        clear_filters()
        st.session_state.step = 0
        st.session_state.part, st.session_state.unit = EXAMPLES[ex][:2]


def manual_pick():
    st.session_state.ex_pick = None


def set_step(value):
    st.session_state.step = value


with header:
    st.title("Sistem Simulasi Klasifikasi Beban Kognitif")
    html(f'<div class="sub">Telusuri cara model menilai jeda dan beban kerja pada {len(U)} kejadian dari '
         f'{N_PART} partisipan, menggunakan hasil pengujian batch 10.</div>')

with tab_sim, st.container(border=True):
    c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
    part = c1.selectbox("Partisipan", sorted(U.participant.unique()), key="part", on_change=manual_pick)
    cand = U[U.participant == part]
    if st.session_state.f_true != "Semua":
        cand = cand[cand.true == inv[st.session_state.f_true]]
    if st.session_state.f_pred != "Semua":
        cand = cand[cand.pred == inv[st.session_state.f_pred]]
    if st.session_state.f_ok != "Semua":
        cand = cand[cand.correct == (st.session_state.f_ok == "Tepat")]
    if cand.empty:
        unit = None
        c2.selectbox("Kejadian", ["-"], disabled=True, key="unit_none")
    else:
        labels = {r.unit: f"{r.unit} · {'jeda' if r.kind == 'segmen' else 'soal'}" for r in cand.itertuples()}
        unit = c2.selectbox("Kejadian", list(labels), format_func=labels.get, key="unit", on_change=manual_pick)
    with c3.popover("Saring kejadian", width="stretch"):
        opts = ["Semua"] + [TITLE[c] for c in CLASSES]
        st.selectbox("Kenyataan", opts, key="f_true")
        st.selectbox("Tebakan model", opts, key="f_pred")
        st.selectbox("Ketepatan", ["Semua", "Tepat", "Keliru"], key="f_ok")
        st.button("Hapus filter", on_click=clear_filters, width="stretch")

    # simulasi kembali ke langkah pertama saat kejadian berganti
    if st.session_state.get("sel") != (part, unit):
        st.session_state.sel, st.session_state.step = (part, unit), 0
    step = st.session_state.step

    r = None if unit is None else U[(U.participant == part) & (U.unit == unit)].iloc[0]
    if r is not None:
        scores = W[(W.participant == part) & (W.unit == unit)]
        marked = scores.score >= scores.threshold
        if (not marked.equals(scores.flag_zero) or
                decide(marked.mean(), r.prob_overload, r.s2_threshold) != r.pred):
            st.error("Skor dan keputusan berbeda. Periksa paket data.")
            st.stop()
    zero = r is not None and r.frac_flag >= ZERO_FRACTION
    if step == 0:
        nxt = "Berikutnya: sedang mengerjakan soal?"
    elif step == 1:
        nxt = "Berikutnya: lewati pertanyaan kedua" if zero else "Berikutnya: bebannya berlebih?"
    elif step == 2:
        nxt = "Berikutnya: bandingkan dengan kenyataan"
    else:
        nxt = "Simulasi selesai"
    b1, b2 = st.columns([3, 1])
    b1.button(nxt, key="next", type="primary", width="stretch", on_click=set_step, args=(step + 1,),
              disabled=unit is None or step == len(STEPS) - 1)
    b2.button("Ulangi", key="reset", width="stretch", on_click=set_step, args=(0,), disabled=unit is None)
    if unit is None:
        st.info("Tidak ada kejadian yang cocok dengan penyaring")



# ---------------------------------------------------------------- simulasi
def card(i, title, big, rows="", extra=""):
    state = "now" if i == step else ("todo" if i > step else "")
    if i == 2 and zero and step >= 2:
        state = "skip"
    if i > step:
        big, rows, extra = "Belum", "", ""
    return (f'<div class="card {state}"><div class="ct">{i + 1}. {title}</div><div class="big">{big}</div>'
            f'{rows}{extra}</div>')


def row(k, v, cls=""):
    return f'<div class="row"><span>{k}</span><b class="{cls}">{v}</b></div>'


with tab_sim:
    if r is None:
        st.info("Pilih kejadian atau hapus penyaring")
    else:
        w = W[(W.participant == part) & (W.unit == unit)].sort_values("order")
        n_flag, n = int(w.flag_zero.sum()), len(w)
        keep = n - n_flag
        episode = r.kind == "episode"

        # tombol contoh berada pada baris sendiri agar kelimanya tidak terpotong pada layar sempit
        ex = st.session_state.get("ex_pick")
        html(f'<div class="head"><span class="t">{part} · {unit}</span><span class="m">'
             f'{n} potongan rekaman'
             f'{" · contoh " + EXAMPLES[ex][2] if ex and step == 3 else ""}</span></div>')
        st.segmented_control("Contoh", list(EXAMPLES), key="ex_pick", on_change=pick_example,
                             label_visibility="collapsed", width="content")

        thr2 = float(r.s2_threshold)
        p_s, t_s = pct_pair(r.prob_overload, thr2)
        cards = [
            card(0, STEPS[0], f"{n} potongan", row("Panjang tiap potongan", "15 detik")
                 + row("Terlihat seperti jeda", n_flag) + row("Terlihat mengerjakan soal", keep)),
            card(1, STEPS[1], "Tidak (Zero Load)" if zero else "Ya",
                 row("Terlihat seperti jeda", pct(r.frac_flag, 0)) + row("Dianggap jeda mulai", "50%")),
            card(2, STEPS[2], "Dilewati" if zero else TITLE[r.pred],
                 row("Hasil tahap pertama", TITLE["Zero"]) if zero else
                 row("Skor Overload", p_s) + row(f"Batas {part}", t_s),
                 "" if zero else f'<div class="mini"><div class="fill" style="width:{100 * r.prob_overload:.1f}%">'
                                 f'</div><div class="mark" style="left:{100 * thr2:.1f}%"></div></div>'),
            card(3, STEPS[3], TITLE[r.true],
                 (row("Nilai kesulitan dari partisipan", f"{int(r.rating)} dari 10") if episode else
                  row("Catatan sesi", "tidak mengerjakan soal"))
                 + row("Tebakan model", TITLE[r.pred])
                 + row("Hasil", "Tepat" if r.true == r.pred else "Keliru", "ok" if r.true == r.pred else "bad")),
        ]
        for col, c in zip(st.columns(4), cards):
            col.markdown(c, unsafe_allow_html=True)
        detail = [f"Ambang Tahap 1 {num(w.threshold.iloc[0])}", f"{n_flag} dari {n} potongan ditandai jeda"]
        if step >= 2:
            if zero:
                detail.append("Tahap kedua dilewati")
            else:
                detail.extend([f"{keep} potongan diteruskan", f"skor akhir {num(r.prob_overload)}",
                               f"ambang Tahap 2 {num(thr2)}"])
                if episode:
                    detail.append(f"skor episode lengkap {num(r.prob_overload_full)}")
        if step == 3:
            detail.append(f"label acuan {TITLE[r.true]}, prediksi {TITLE[r.pred]}")
        html('<div class="note" style="margin-top:8px">' + " · ".join(detail) + "</div>")

        st.write("")
        with st.container(border=True):
            g1, g2 = st.columns([3, 1], gap="large", vertical_alignment="center")
            thr1 = float(w.threshold.iloc[0])
            # garis diputus pada celah waktu agar potongan yang tersaring tidak tampak tersambung
            w = w.assign(Status=w.flag_zero.map({True: "Terlihat seperti jeda", False: "Terlihat mengerjakan soal"}),
                         run=(w.t_rel_s.diff() > 5.5).cumsum())
            line = alt.Chart(w).mark_line(color=GREY, strokeWidth=1.5).encode(
                x=alt.X("t_rel_s:Q", title="Detik sejak awal kejadian", axis=alt.Axis(tickCount=8, format="d")),
                detail="run:N",
                y=alt.Y("score:Q", title="Kemiripan dengan jeda", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", tickCount=5)))
            pts = alt.Chart(w).mark_circle(size=64, opacity=1).encode(
                x="t_rel_s:Q", y="score:Q",
                color=alt.Color("Status:N", scale=alt.Scale(domain=["Terlihat seperti jeda", "Terlihat mengerjakan soal"],
                                                            range=[BLUE, GREY]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("order:Q", title="Potongan ke-"), alt.Tooltip("t_rel_s:Q", title="Detik"),
                         alt.Tooltip("score:Q", title="Kemiripan", format=".1%")])
            rule = alt.Chart(pd.DataFrame({"y": [thr1]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="y:Q")
            with g1:
                st.altair_chart((line + pts + rule).properties(height=240), width="stretch", key="s1_chart")
            with g2:
                html(f'<div class="head"><span class="t">Kemiripan dengan jeda</span></div>'
                     f'<div class="note">Setiap titik adalah satu potongan 15 detik. Titik biru mencapai atau melampaui '
                     f'garis batas {pct(thr1, 0)}, sehingga dihitung sebagai jeda.</div>'
                     f'<div class="fig">{n_flag} dari {n}</div><div class="note">potongan terlihat seperti jeda</div>')

# ---------------------------------------------------------------- hasil keseluruhan
with tab_sum:
    n_all, n_ok = len(U), int(U.correct.sum())
    n_major = int((U.true == "NonOverload").sum())
    c = st.columns(3)
    stat(c[0], "Kejadian yang dinilai", n_all, f"{N_SEG} jeda dan {N_EP} soal dari {N_PART} partisipan")
    stat(c[1], "Tebakan model tepat", f"{n_ok} dari {n_all}", pct(n_ok / n_all, 0))
    stat(c[2], "Bila selalu menebak Non-Overload", f"{n_major} dari {n_all}", "tidak pernah mengenali Zero Load atau Overload")

    st.write("")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Yang dikenali model")
        recs = []
        for k in CLASSES:
            sub = U[U.true == k]
            hit = int((sub.pred == k).sum())
            recs.append(f'<div class="rec"><div class="n">{TITLE[k]}</div>'
                        f'<div class="bar"><div style="width:{100 * hit / len(sub):.1f}%"></div></div>'
                        f'<div class="c">{hit} dari {len(sub)}</div></div>')
        html("".join(recs))
        st.write("")
        html('<div class="note"><i>Zero Load</i> menandai jeda tanpa tugas aktif di CodeArrange. Saat mengerjakan soal, nilai kesulitan '
             '1–6 termasuk <i>Non-Overload</i> dan 7–10 termasuk <i>Overload</i>.</div>')
    with right:
        st.subheader("Kenyataan dan tebakan model")
        cm = D["confusion"].melt(id_vars="true", var_name="pred", value_name="n")
        cm["Kenyataan"], cm["Tebakan"] = cm.true.map(TITLE), cm.pred.map(TITLE)
        order = [TITLE[c] for c in CLASSES]
        base = alt.Chart(cm).encode(
            x=alt.X("Tebakan:N", sort=order, axis=alt.Axis(labelAngle=0, title="Tebakan model", orient="top")),
            y=alt.Y("Kenyataan:N", sort=order, title="Kenyataan"))
        heat = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
            color=alt.Color("n:Q", scale=alt.Scale(range=["#F3F5F8", BLUE_DARK]), legend=None))
        text = base.mark_text(fontSize=15).encode(
            text="n:Q", color=alt.condition(alt.datum.n > 40, alt.value("#FFFFFF"), alt.value(INK)))
        st.altair_chart((heat + text).properties(height=260), width="stretch")

    st.divider()
    a1, a2, _ = st.columns([1, 1, 2])
    a = a1.selectbox("Baris: kenyataan", order, key="cell_true")
    b = a2.selectbox("Kolom: tebakan model", order, key="cell_pred")
    hit = U[(U.true == inv[a]) & (U.pred == inv[b])]
    html(f"**{len(hit)} kejadian**")
    st.dataframe(pd.DataFrame({
        "Partisipan": hit.participant, "Kejadian": hit.unit, "Potongan": hit.n_windows,
        "Terlihat jeda (%)": 100 * hit.frac_flag,
        "Skor Overload": ["Dilewati" if item.pred == "Zero" else num(item.prob_overload)
                          for item in hit.itertuples()],
        "Nilai kesulitan": ["—" if pd.isna(value) else str(int(value)) for value in hit.rating]}),
        hide_index=True, width="stretch", height=260,
        column_config={"Terlihat jeda (%)": st.column_config.NumberColumn(format="%.0f")})


# ---------------------------------------------------------------- penjelasan model


with tab_int:
    if r is None:
        st.info("Pilih kejadian pada tab Simulasi atau hapus penyaring")
    else:
        w = W[(W.participant == part) & (W.unit == unit)].sort_values("order")
        html(f'<div class="note">Kejadian dari tab Simulasi: {part} · {unit}. Indikator yang paling memengaruhi '
             'jawaban model. Ini alasan model, bukan penyebab beban kognitif.</div>')
        st.write("")
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader(f"Pertanyaan 1 · {part} · {unit}")
            k = st.select_slider("Potongan ke-", options=list(w.order), key=f"win_{part}_{unit}")
            wid = w[w.order == k].window.iloc[0]
            phi = D["shap_stage1_phi"].set_index("window").loc[wid]
            sc = w[w.order == k].iloc[0]
            html(f'<div class="note">Kemiripan dengan jeda {pct(sc.score, 0)}, batas {pct(sc.threshold, 0)}'
                 f' · skor {num(sc.score)}, ambang {num(sc.threshold)}, TreeSHAP Tahap 1</div>')
            st.altair_chart(bars(phi, "Pengaruh terhadap kemiripan dengan jeda",
                                 "Mendorong ke Zero Load", "Menjauhkan dari Zero Load"), width="stretch")
        with right:
            st.subheader(f"Pertanyaan 2 · {part} · {unit}")
            if r.kind == "segmen":
                st.info("Atribusi tahap kedua hanya tersedia untuk episode pengerjaan soal.")
            else:
                phi2 = D["shap_stage2_phi"].set_index(["participant", "unit"]).loc[(part, unit), ACTIVE_S2]
                if zero:
                    st.caption("Tahap kedua dilewati pada keputusan akhir. Grafik ini menjelaskan evaluasi terpisah.")
                st.caption("Rata-rata kontribusi pada episode lengkap sebelum penyaringan dan kalibrasi. "
                           "Jumlah kontribusi ini tidak sama dengan skor akhir.")
                st.altair_chart(bars(phi2, "Pengaruh terhadap skor Overload",
                                     "Mendorong ke Overload", "Menjauhkan dari Overload"), width="stretch")

    st.divider()
    st.subheader("Seluruh partisipan")
    q_name = {"Tahap 1": "Pertanyaan 1 (jeda)", "Tahap 2": "Pertanyaan 2 (beban)"}
    st.caption("Orientasi kepala hanya membantu mengenali jeda pada tahap pertama. "
               "Tahap kedua menggunakan perubahan tujuh indikator mata, perubahan RMSSD dan SDNN, "
               "serta rasio RMSSD terhadap nilai awal.")
    colors = {"Mata": BLUE_DARK, "Kepala": "#5683C2", "HRV": "#32796F"}
    c1, c2 = st.columns(2, gap="large")
    for col, (stage, key) in zip((c1, c2), (("Tahap 1", "shap_stage1_summary"), ("Tahap 2", "shap_stage2_summary"))):
        s = D[key]
        groups = s.feature.map(lambda f: GROUP[f.split(":", 1)[1]])
        totals = s.share.groupby(groups).sum()
        labels = [label for label in colors if label in totals.index]
        chart_data = pd.DataFrame({"Kelompok": labels, "Porsi": totals.loc[labels].to_numpy()})
        ch = alt.Chart(chart_data).mark_bar(height=18).encode(
            x=alt.X("Porsi:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5),
                    title="Porsi kontribusi rata-rata"),
            y=alt.Y("Kelompok:N", title=None, sort=labels),
            color=alt.Color("Kelompok:N", scale=alt.Scale(domain=labels, range=[colors[k] for k in labels]),
                            legend=None),
            tooltip=["Kelompok", alt.Tooltip("Porsi:Q", format=".2%")])
        col.markdown(f"**{q_name[stage]}**")
        col.altair_chart(ch.properties(height=190), width="stretch")
        col.caption(" · ".join(f"{k} {pct(totals[k], 2)}" for k in labels))
        s = s.head(8)
        col.table(pd.DataFrame({"Indikator": s.feature.map(feat), "Porsi": s.share.map(lambda v: pct(v, 1)),
                                "Arah sama pada": [f"{a} dari {b} partisipan" for a, b in
                                                   zip(s.same_direction, s.n_participants)]}).set_index("Indikator"))

# ---------------------------------------------------------------- detail teknis
with tab_eval:
    t1, t2, t3 = st.tabs(["Tahap 1", "Tahap 2", "Tiga kelas"])
    s1, s2, tc, ci = M["stage1"], M["stage2"], M["three_class"], M["ci_three_class"]
    with t1:
        c = st.columns(4)
        stat(c[0], "ROC-AUC per window", num(s1["auc"]), f"IK 95% {num(s1['auc_ci']['lo'])}–{num(s1['auc_ci']['hi'])}")
        stat(c[1], "Recall jeda per window", num(s1["recall_zero_window"]), f"{int((W.y_zero == 1).sum())} window jeda")
        stat(c[2], "Window kerja ditandai jeda", pct(s1["false_zero_window"]), f"dari {int((W.y_zero == 0).sum())} window")
        stat(c[3], "Window dievaluasi", len(W), f"{N_PART} partisipan")
        html('<div class="note">Kelas positif adalah Zero Load, unit pengamatan adalah window.</div>')
    with t2:
        c = st.columns(5)
        stat(c[0], "ROC-AUC per episode", num(s2["auc"]), f"IK 95% {num(s2['auc_ci']['lo'])}–{num(s2['auc_ci']['hi'])}")
        stat(c[1], "Recall Overload", num(s2["recall"]), f"{s2['tp']} dari {s2['positives']} episode")
        stat(c[2], "Precision Overload", num(s2["precision"]), f"{s2['tp']} dari {s2['tp'] + s2['fp']} alarm")
        stat(c[3], "Alarm palsu", pct(s2["false_alarm_rate"]), f"{s2['fp']} dari {s2['fp'] + s2['tn']} episode Non-Overload")
        stat(c[4], "Balanced accuracy", num(s2["balanced_accuracy"]), f"{s2['episodes']} episode")
        html('<div class="note">Kelas positif adalah Overload. Seluruh window episode dinilai tanpa penyaringan Tahap 1.</div>')
    with t3:
        c = st.columns(3)
        stat(c[0], "Macro-F1", num(tc["macro_f1"]), f"IK 95% {num(ci['macro_f1']['lo'])}–{num(ci['macro_f1']['hi'])}")
        stat(c[1], "Akurasi", num(tc["accuracy"]), f"{tc['units']} unit")
        stat(c[2], "Balanced accuracy", num(tc["balanced_accuracy_3c"]), "tiga kelas")
        st.write("")
        rows = []
        for k in CLASSES:
            ci_k = ci.get(f"recall_{k}")
            rows.append({"Kelas": TITLE[k], "Unit": tc[f"n_{k}"], "Precision": num(tc[f"precision_{k}"]),
                         "Recall": num(tc[f"recall_{k}"]),
                         "IK 95% recall": f"{num(ci_k['lo'])}–{num(ci_k['hi'])}" if ci_k else "",
                         "F1": num(tc[f"f1_{k}"])})
        st.table(pd.DataFrame(rows).set_index("Kelas"))
        html(f'<div class="note">Acuan sederhana: tebakan kelas terbanyak (Non-Overload) menghasilkan macro-F1 '
             f'{num(M["majority"]["macro_f1"])} dan akurasi {num(M["majority"]["accuracy"])}. '
             'Interval kepercayaan dihitung dengan bootstrap per partisipan.</div>')
