"""Perbandingan parameter pohon pada data, fitur, dan pembagian partisipan yang sama.

Bagian:
  lopo   : ROC-AUC tiap konfigurasi, satu partisipan disisihkan bergantian (17 putaran).
  sistem : seluruh sistem dua tahap dengan nested LOPO, untuk beberapa jumlah pohon.
  laporan: tabel dan grafik dari kedua bagian di atas.

Ini analisis sensitivitas SETELAH model akhir ditetapkan. Hasilnya tidak dipakai untuk mengganti model.
Contoh: python eksperimen.py lopo --dataset FOLDER_DATASET
"""
import argparse
import os
import pickle
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE), str(HERE.parent)])  # agar proses paralel menemukan modul

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import pipeline as pl
from common import (SEED, ExtraTreesClassifier, LGBMClassifier, RandomForestClassifier, XGBClassifier, build_units,
                    cluster_bootstrap, history_reference, load_stage1_pool, load_v4, safe_auc, three_class, top50,
                    window_history)
from konfigurasi import BATCH, JUMLAH_POHON, NAMA, POHON_DALAM, RESMI, SKENARIO_HUTAN, SKENARIO_POHON, VARIASI, lengkap

VARIAN = "dlt|window"  # varian tahap kedua yang terpilih pada seluruh 17 putaran model akhir
N_BOOT = 2000


# Membuat model
def buat(cfg, tahap, y=None, unit="window"):
    """Pembobotan kelas sama dengan model akhir. Hanya parameter pohonnya yang berubah."""
    c = lengkap(cfg, tahap)
    kw = dict(n_estimators=c["n"], n_jobs=1, random_state=SEED)
    if unit == "episode":  # contoh pelatihan per episode jauh lebih sedikit
        c["leaf"] = 1 if c["model"] == "xgb" else 5
    if c["model"] in ("rf", "et"):
        kelas = RandomForestClassifier if c["model"] == "rf" else ExtraTreesClassifier
        if tahap == 1:
            kw["class_weight"] = "balanced_subsample" if c["model"] == "rf" else "balanced"
        return kelas(max_depth=c["depth"], min_samples_leaf=c["leaf"], max_features=c["mf"], **kw)
    kw.update(learning_rate=c["lr"], subsample=c["sub"], colsample_bytree=c["col"], reg_lambda=c["lam"])
    if c["model"] == "xgb":
        if tahap == 1:
            kw["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))
        return XGBClassifier(max_depth=c["depth"], min_child_weight=c["leaf"], tree_method="hist", eval_metric="logloss", **kw)
    if tahap == 1:
        kw["class_weight"] = "balanced"
    return LGBMClassifier(num_leaves=c["leaves"], min_child_samples=c["leaf"], subsample_freq=1, verbose=-1, **kw)


def skor_bertahap(model, X, jumlah):
    """Skor memakai n pohon pertama. Satu pelatihan cukup untuk semua jumlah pohon."""
    if isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)):
        kum = np.cumsum([p.predict_proba(X)[:, 1] for p in model.estimators_], axis=0)
        return {n: kum[n - 1] / n for n in jumlah}
    if isinstance(model, XGBClassifier):
        return {n: model.predict_proba(X, iteration_range=(0, n))[:, 1] for n in jumlah}
    return {n: model.predict_proba(X, num_iteration=n)[:, 1] for n in jumlah}


# Data
def siapkan(dataset):
    """Langkah penyiapan sama dengan main() pada pipeline.py."""
    df, meta, _ = load_v4(dataset)
    orang = sorted(meta.participant_id.unique())
    pool, _ = load_stage1_pool(dataset, df)
    hist, _ = window_history(dataset, pool)
    refs, _ = history_reference(dataset, df, meta)
    z = pool[pool[pl.ZD] & pool.participant_id.isin(orang)].copy()
    z["episode_id"], z["unit_id"] = z.zfb_run, z.zcore_seg
    zm = pool[pool.zfb & pool.participant_id.isin(orang)].groupby("zfb_run").agg(
        participant_id=("participant_id", "first"), session_id=("session_id", "first"), t=("window_start_dt", "min"))
    zm["start_ms"] = (zm.t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(milliseconds=1)
    refs = pd.concat([refs, history_reference(dataset, df, zm)[0]])
    return dict(df=df, meta=meta, pool=pool, hist=hist, refs=refs, z=z, orang=orang,
                semua=sorted(pool.participant_id.unique()))


# Bagian 1: LOPO per konfigurasi
def kunci(cfg):
    return tuple(sorted((k, str(v)) for k, v in cfg.items()))


def latih_lopo(tahap, data, cfg, jumlah):
    n = max(jumlah) if jumlah else lengkap(cfg, tahap)["n"]
    if tahap == 1:
        X, y, Xh, idx = data
        skor = skor_bertahap(buat({**cfg, "n": n}, 1, y).fit(X, y), Xh, jumlah or [n])
        return {k: pd.Series(s, index=idx) for k, s in skor.items()}
    X, y, w, Xh, idx = data
    skor = skor_bertahap(buat({**cfg, "n": n}, 2).fit(X, y, sample_weight=w), Xh, jumlah or [n])
    return {k: pd.Series(s, index=idx).groupby(level=0).agg(top50) for k, s in skor.items()}


def data_lopo(d, p):
    X, y, Xh, idx = pl.s1_xy(d["pool"], d["hist"], [q for q in d["semua"] if q != p], [p])
    fit, held, Xf, Xg = pl.s2_data(d["df"], None, d["refs"], [q for q in d["orang"] if q != p], [p])
    kol = [pl.D_NAMES.index(n) for n in pl.INPUTS["dlt"]]
    y2 = fit.y.to_numpy(int)
    w = pl.episode_balanced_window_weights(fit, y2, clip_max=5.0)
    return (X, y, Xh, idx), (Xf[:, kol], y2, w, Xg[:, kol], held.unit_id.to_numpy())


def bagian_lopo(d, cache, n_jobs):
    data = dict(zip(d["orang"], Parallel(n_jobs=n_jobs)(delayed(data_lopo)(d, p) for p in d["orang"])))
    kerja = {}
    for t in (1, 2):
        for c in RESMI[t]:
            kerja[(t, "pohon", kunci(c))] = (c, JUMLAH_POHON)
        for daftar in list(VARIASI.values()) + [[c for _, _, c in BATCH]]:
            for c in daftar:
                kerja[(t, "nilai", kunci(lengkap(c, t)))] = (c, None)
    tugas = [(k, p) for k in kerja for p in d["orang"]]
    print(len(kerja), "konfigurasi,", len(tugas), "pelatihan", flush=True)
    keluar = Parallel(n_jobs=n_jobs, verbose=2)(
        delayed(latih_lopo)(k[0], data[p][k[0] - 1], *kerja[k]) for k, p in tugas)
    hasil = {}
    for (k, p), r in zip(tugas, keluar):
        for n, s in r.items():
            hasil.setdefault((*k, n), []).append(s)
    lab, bag = d["pool"].set_index("window_id"), {}
    for k, s in hasil.items():
        s = pd.concat(s)
        if k[0] == 1:
            s = s[(lab.loc[s.index, "in_v4"] | lab.loc[s.index, pl.ZD]).to_numpy(bool)]
            y, o = lab.loc[s.index, pl.ZD].astype(int), lab.loc[s.index, "participant_id"]
        else:
            y, o = d["meta"].loc[s.index, "y"].astype(int), d["meta"].loc[s.index, "participant_id"]
        bag[k] = pd.DataFrame(dict(y=y.to_numpy(), skor=s.to_numpy(), participant_id=o.to_numpy()), index=s.index)
        assert len(bag[k]) == (1759 if k[0] == 1 else 126)
    pickle.dump(bag, open(cache / "lopo.pkl", "wb"))


# Bagian 2: sistem dua tahap lengkap
class HasilSiap:
    """Pengganti Parallel: pelatihan sudah selesai, pipeline tinggal memilih, mengalibrasi, dan menggabungkan."""

    def __init__(self, hasil):
        self.hasil = hasil

    def __call__(self, tugas):
        assert len(list(tugas)) == len(self.hasil)
        return self.hasil


def jumlah_skenario(cfg, tahap, skenario):
    if isinstance(skenario, tuple):
        return skenario[1] if cfg["model"] in ("rf", "et") else lengkap(cfg, tahap)["n"]
    return skenario if isinstance(skenario, int) else lengkap(cfg, tahap)["n"]


def latih_s1(pool, hist, latih, uji, daftar, skenario):
    X, y, Xh, idx = pl.s1_xy(pool, hist, latih, uji)
    keluar = {s: {} for s in skenario}
    for c, asli in zip(daftar, pl.R3_TREEC):
        ns = sorted({jumlah_skenario(c, 1, s) for s in skenario})
        skor = skor_bertahap(buat({**c, "n": ns[-1]}, 1, y).fit(X, y), Xh, ns)
        for s in skenario:
            keluar[s][pl.s1_key(asli)] = pd.Series(skor[jumlah_skenario(c, 1, s)], index=idx)
    return keluar


def latih_s2(df, z, refs, tanda, latih, uji, daftar, skenario):
    fit, held, Xf, Xh = pl.s2_data(df, z, refs, latih, uji)
    v4 = held.window_id.isin(df.window_id).to_numpy()
    keluar = {s: ({}, {}) for s in skenario}

    def nilai(model, varian, mask, ns):
        inp, unit = varian.split("|")
        X, ids = Xh[mask][:, [pl.D_NAMES.index(n) for n in pl.INPUTS[inp]]], held.unit_id.to_numpy()[mask]
        if len(X) == 0:
            return {n: pd.Series(dtype=float) for n in ns}
        if unit == "window":
            return {n: pd.Series(s, index=ids).groupby(level=0).agg(top50) for n, s in skor_bertahap(model, X, ns).items()}
        T = pl.ep_table(X, ids, pl.INPUTS[inp])
        return {n: pd.Series(s, index=T.index) for n, s in skor_bertahap(model, T.to_numpy(float), ns).items()}

    for v in pl.VARIANTS:
        for c, k in zip(daftar, pl.T2_KEYS):
            ns = sorted({jumlah_skenario(c, 2, s) for s in skenario})
            with patch.object(pl, "make_s2", lambda _, unit: buat({**c, "n": ns[-1]}, 2, unit=unit)):
                model = pl.s2_train(fit, Xf, v, c)[0]
            penuh = nilai(model, v, v4, ns)
            for s in skenario:
                n = jumlah_skenario(c, 2, s)
                keluar[s][0][(v, k)] = penuh[n]
                if tanda is not None:
                    pakai = ~held.window_id.map(tanda[s]).fillna(False).to_numpy(bool)
                    keluar[s][1][(v, k)] = nilai(model, v, pakai, [n])[n]
    return keluar


def bagian_sistem(d, cache, n_jobs, nama, daftar, skenario):
    orang, semua = d["orang"], d["semua"]
    luar = [(p, None) for p in orang] + [(p, q) for p in orang for q in orang if q != p]
    r1 = Parallel(n_jobs=n_jobs, verbose=2)(delayed(latih_s1)(
        d["pool"], d["hist"], [r for r in semua if r not in (p, q)], [q or p], daftar[1], skenario) for p, q in luar)
    s1 = {}
    for s in skenario:
        with patch.object(pl, "Parallel", lambda **_: HasilSiap([r[s] for r in r1])):
            s1[s] = pl.stage1(d["pool"], d["hist"], orang)[0]
    tanda = {s: t.set_index("window_id").flag_zero for s, t in s1.items()}
    r2 = Parallel(n_jobs=n_jobs, verbose=2)(delayed(latih_s2)(
        d["df"], None if q else d["z"], d["refs"], None if q else tanda,
        [r for r in orang if r not in (p, q)], [q or p], daftar[2], skenario) for p, q in luar)
    unit, keluar = build_units(d["df"], d["pool"], pl.ZD, orang), {}
    for s in skenario:
        with patch.object(pl, "Parallel", lambda **_: HasilSiap([r[s] for r in r2])):
            s2, _, prob, prm = pl.stage2(d["df"], d["meta"], d["z"], d["refs"], tanda[s], orang)
        keluar[s] = (s1[s][s1[s].evaluated], s2, pl.end_to_end(unit, tanda[s], prob, prm, orang))
    pickle.dump(keluar, open(cache / f"sistem_{nama}.pkl", "wb"))


# Bagian 3: laporan
def ci(f, fn):
    r = cluster_bootstrap(f, fn, n_boot=N_BOOT)
    return r["lo"], r["hi"]


def banding(a, b):
    """ROC-AUC a, dan selisihnya terhadap b pada partisipan yang sama (bootstrap per partisipan)."""
    f = a.assign(acuan=b.skor.reindex(a.index))
    lo, hi = ci(f, lambda h: safe_auc(h.y, h.skor) - safe_auc(h.y, h.acuan))
    auc, dasar = safe_auc(f.y, f.skor), safe_auc(f.y, f.acuan)
    return dict(roc_auc=auc, acuan=dasar, selisih=auc - dasar, selisih_bawah=lo, selisih_atas=hi)


def teks(c):
    return dict(model=NAMA[c["model"]], jumlah_pohon=c["n"], kedalaman_maks=c.get("depth", "") if c.get("depth", "") is not None
                else "tanpa batas", daun_maks=c.get("leaves", ""), minimum_daun=c["leaf"], fitur_per_pemisahan=c.get("mf", ""),
                learning_rate=c.get("lr", ""), sampel_per_pohon=c.get("sub", ""), kolom_per_pohon=c.get("col", ""),
                l2=c.get("lam", ""))


def bagian_laporan(cache, hasil, n_jobs):
    bag = pickle.load(open(cache / "lopo.pkl", "rb"))
    pohon, variasi, batch = [], [], []
    for t in (1, 2):
        nilai = lambda c: bag[(t, "nilai", kunci(lengkap(c, t)), lengkap(c, t)["n"])]
        for c in RESMI[t]:
            acuan = lengkap(c, t)["n"]
            for n in JUMLAH_POHON:
                pohon.append((dict(tahap=t, **teks({**lengkap(c, t), "n": n}), acuan_pohon=acuan),
                              bag[(t, "pohon", kunci(c), n)], bag[(t, "pohon", kunci(c), acuan)]))
        for nama, daftar in VARIASI.items():
            variasi += [(dict(tahap=t, parameter=nama, **teks(lengkap(c, t))), nilai(c), nilai(dict(model=c["model"])))
                        for c in daftar]
        batch += [(dict(tahap=t, batch=b, keterangan=k, **teks(lengkap(c, t))), nilai(c), nilai(dict(model=c["model"])))
                  for b, k, c in BATCH]
    for nama, baris in (("jumlah_pohon", pohon), ("variasi_parameter", variasi), ("parameter_tiap_batch", batch)):
        r = Parallel(n_jobs=n_jobs)(delayed(banding)(a, b) for _, a, b in baris)
        pd.DataFrame([{**m, **x} for (m, _, _), x in zip(baris, r)]).round(4).to_csv(hasil / f"{nama}.csv", index=False)

    sistem = {}
    for f in sorted(cache.glob("sistem_*.pkl")):
        sistem.update({("pohon dalam" if "dalam" in f.name else s): v for s, v in pickle.load(open(f, "rb")).items()})
    baris = []
    dasar = sistem["resmi"][2].set_index("unit_id")
    for s, (s1, s2, e) in sistem.items():
        m = three_class(e.true, e.pred)
        f = e.assign(acuan=dasar.pred.reindex(e.unit_id).to_numpy())
        lo, hi = ci(f, lambda h: three_class(h.true, h.pred)["macro_f1"] - three_class(h.true, h.acuan)["macro_f1"])
        nama = f"RF dan ET {s[1]}" if isinstance(s, tuple) else f"semua {s}" if isinstance(s, int) else s
        baris.append(dict(skenario=nama, auc_tahap_1=safe_auc(s1.y_zero, s1.score), auc_tahap_2=safe_auc(s2.y, s2.prob),
                          macro_f1=m["macro_f1"], unit_tepat=int((e.true == e.pred).sum()),
                          zero_dikenali=int(((e.true == "Zero") & (e.pred == "Zero")).sum()),
                          non_overload_dikenali=int(((e.true == "NonOverload") & (e.pred == "NonOverload")).sum()),
                          overload_dikenali=int(((e.true == "Overload") & (e.pred == "Overload")).sum()),
                          keputusan_berubah=int((f.pred != f.acuan).sum()),
                          selisih_f1=m["macro_f1"] - three_class(dasar.true, dasar.pred)["macro_f1"],
                          selisih_bawah=lo, selisih_atas=hi))
    pd.DataFrame(baris).round(4).to_csv(hasil / "sistem_lengkap.csv", index=False)
    grafik(hasil)


def grafik(hasil):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.read_csv(hasil / "jumlah_pohon.csv")
    warna = {"Random Forest": "#144F71", "Extra Trees": "#5B8FB0", "XGBoost": "#B5501B", "LightGBM": "#E8955F"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for a, tahap, judul in zip(ax, (1, 2), ("Tahap pertama: mengenali jeda", "Tahap kedua: menilai kesulitan")):
        for m, g in t[t.tahap == tahap].groupby("model", sort=False):
            r = g.groupby("jumlah_pohon").roc_auc.mean()  # rata-rata dua konfigurasi pada keluarga yang sama
            a.plot(r.index, r.values, marker="o", ms=4, lw=2, color=warna[m], label=m)
        a.axvline(300, color="#888", lw=1, ls="--")
        a.set(xscale="log", title=judul, xlabel="Jumlah pohon (skala log)", ylabel="ROC-AUC")
        a.set_xticks(JUMLAH_POHON, [f"{n:,}".replace(",", ".") for n in JUMLAH_POHON], fontsize=8)
        a.minorticks_off()
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#DDE6EB", lw=.8)
    ax[0].legend(frameon=False, fontsize=9)
    fig.savefig(hasil / "grafik_jumlah_pohon.png", dpi=200)


def main():
    ap = argparse.ArgumentParser(description="Perbandingan parameter pohon")
    ap.add_argument("bagian", choices=("lopo", "sistem", "hutan", "dalam", "laporan"))
    ap.add_argument("--dataset", type=Path, default=pl.DATASET)
    ap.add_argument("--cache", type=Path, default=HERE.parent / "outputs" / "perbandingan_parameter",
                    help="Skor per partisipan, tidak ikut diunggah")
    ap.add_argument("--n-jobs", type=int, default=-2)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    (HERE / "hasil").mkdir(exist_ok=True)
    if a.bagian == "laporan":
        return bagian_laporan(a.cache, HERE / "hasil", a.n_jobs)
    d = siapkan(a.dataset)
    if a.bagian == "lopo":
        bagian_lopo(d, a.cache, a.n_jobs)
    elif a.bagian == "sistem":
        bagian_sistem(d, a.cache, a.n_jobs, "pohon", RESMI, ["resmi", *SKENARIO_POHON])
    elif a.bagian == "hutan":
        bagian_sistem(d, a.cache, a.n_jobs, "hutan", RESMI, ["resmi", *SKENARIO_HUTAN])
    else:
        bagian_sistem(d, a.cache, a.n_jobs, "dalam", {1: POHON_DALAM, 2: POHON_DALAM}, ["dalam"])


if __name__ == "__main__":
    main()
