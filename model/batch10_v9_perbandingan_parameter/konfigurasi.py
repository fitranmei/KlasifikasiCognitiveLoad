# n = jumlah pohon, depth = kedalaman maksimum, leaves = jumlah daun maksimum,
# leaf = minimum contoh per daun (XGBoost: min_child_weight), mf = proporsi fitur per pemisahan,
# lr = learning rate, sub/col = proporsi baris/kolom per pohon, lam = regularisasi L2.
_HUTAN = dict(n=300, leaf=20, mf="sqrt")
_BOOST = dict(lr=0.05, sub=0.8, col=0.8)
DASAR = {
    1: dict(rf=dict(_HUTAN, depth=5), et=dict(_HUTAN, depth=5),
            xgb=dict(_BOOST, n=300, depth=1, leaf=5, lam=1.0), lgbm=dict(_BOOST, n=300, leaves=2, leaf=20, lam=0.0)),
    2: dict(rf=dict(_HUTAN, depth=3), et=dict(_HUTAN, depth=3),
            xgb=dict(_BOOST, n=200, depth=1, leaf=5, lam=1.0), lgbm=dict(_BOOST, n=200, leaves=2, leaf=30, lam=0.0)),
}
NAMA = dict(rf="Random Forest", et="Extra Trees", xgb="XGBoost", lgbm="LightGBM")

RESMI = {t: [dict(model=m, depth=d) for m in ("rf", "et") for d in ((3, 5) if t == 1 else (2, 3))]
            + [dict(model="xgb", depth=d) for d in (1, 2)] + [dict(model="lgbm", leaves=n) for n in (2, 4)]
         for t in (1, 2)}

JUMLAH_POHON = (10, 25, 50, 100, 200, 300, 500, 1000, 2000)

VARIASI = {
    "kedalaman": [dict(model=m, depth=d) for m in ("rf", "et") for d in (2, 3, 4, 5, 8, 12, None)]
                 + [dict(model="xgb", depth=d) for d in (1, 2, 3, 4, 6)]
                 + [dict(model="lgbm", leaves=n) for n in (2, 4, 8, 15, 31)],
    "minimum_daun": [dict(model=m, leaf=n) for m in ("rf", "et") for n in (1, 5, 10, 20, 40)]
                    + [dict(model="xgb", leaf=n) for n in (1, 5, 10, 20)]
                    + [dict(model="lgbm", leaf=n) for n in (5, 10, 20, 30, 40)],
    "fitur_per_pemisahan": [dict(model=m, mf=f) for m in ("rf", "et") for f in ("sqrt", 0.5, 0.8, 1.0)],
    "learning_rate": [dict(model=m, lr=v) for m in ("xgb", "lgbm") for v in (0.01, 0.03, 0.05, 0.1, 0.3)],
    "sampel_per_pohon": [dict(model=m, sub=v, col=v) for m in ("xgb", "lgbm") for v in (0.6, 0.8, 1.0)],
}

# (batch, keterangan, parameter). Untuk batch yang memakai pencarian, diambil nilai awal pencariannya.
BATCH = [
    ("1", "notebook awal", dict(model="rf", n=100, depth=5, leaf=1)),
    ("1", "notebook awal", dict(model="xgb", n=100, depth=4, lr=0.05, leaf=1)),
    ("2", "nilai awal pencarian", dict(model="rf", n=300, depth=None, leaf=1)),
    ("2", "nilai awal pencarian", dict(model="et", n=300, depth=None, leaf=1)),
    ("2", "nilai awal pencarian", dict(model="xgb", n=300, depth=3, lr=0.03, leaf=1, sub=1.0, col=1.0)),
    ("3", "nilai awal pencarian", dict(model="xgb", n=200, depth=3, lr=0.05, leaf=10, lam=10.0)),
    ("4", "nilai awal pencarian", dict(model="rf", n=400, depth=None, leaf=5, mf=0.8)),
    ("4", "nilai awal pencarian", dict(model="et", n=400, depth=None, leaf=5, mf=0.8)),
    ("4", "nilai awal pencarian", dict(model="xgb", n=400, depth=3, lr=0.05, leaf=10, lam=10.0, sub=1.0, col=1.0)),
    ("5", "nilai tetap", dict(model="et", n=200, depth=None, leaf=5, mf=0.8)),
    ("6", "tiga kelas", dict(model="et", n=200, depth=None, leaf=5, mf=0.8)),
    ("6", "dua kelas", dict(model="et", n=100, depth=4, leaf=8, mf=0.7)),
    ("7", "per episode", dict(model="et", n=300, depth=3, leaf=3)),
    ("7", "per window", dict(model="et", n=200, depth=4, leaf=8, mf=0.7)),
    ("10 awal", "putaran 1", dict(model="rf", n=300, depth=8, leaf=20)),
    ("10 awal", "putaran 1", dict(model="et", n=300, depth=8, leaf=20)),
    ("10 awal", "putaran 1", dict(model="xgb", n=200, depth=4, lr=0.05, leaf=5)),
    ("10 awal", "putaran 1", dict(model="lgbm", n=200, leaves=15, lr=0.05, leaf=30)),
    ("10 akhir", "model akhir", dict(model="rf")),
    ("10 akhir", "model akhir", dict(model="et")),
    ("10 akhir", "model akhir", dict(model="xgb")),
    ("10 akhir", "model akhir", dict(model="lgbm")),
]

# Skenario sistem lengkap: jumlah pohon semua model disamakan, atau pohon dibuat lebih dalam.
SKENARIO_POHON = (50, 100, 200, 300, 500)
# "hutan": hanya Random Forest dan Extra Trees yang diubah, XGBoost dan LightGBM tetap seperti model akhir.
SKENARIO_HUTAN = tuple(("hutan", n) for n in (50, 100, 200, 400, 500)) + (400,)
POHON_DALAM = [dict(model=m, depth=d, leaf=5) for m in ("rf", "et") for d in (8, None)] \
              + [dict(model="xgb", depth=d) for d in (4, 6)] + [dict(model="lgbm", leaves=n) for n in (15, 31)]


def lengkap(cfg, tahap):
    """Gabungkan parameter yang diubah dengan parameter model akhir."""
    return {**DASAR[tahap][cfg["model"]], **cfg}
