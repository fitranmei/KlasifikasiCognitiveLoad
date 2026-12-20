"""Verifikasi paket data dasbor terhadap keluaran resmi batch 10.

    .venv\\Scripts\\python.exe verify_data.py [folder_paket]

Keluar dengan kode 1 dan menampilkan daftar ketidaksesuaian bila ada pemeriksaan gagal.
Fungsi load_package juga dipakai app.py, sehingga dasbor menolak paket yang tidak valid.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
DEFAULT = APP / "app_data"
RUN_ID = "v8_head_stage1_20261216T173034Z_afc55ad9"
SOURCE_DIGEST = "ad1ad08147062c6ad54b5dc952546278f0bbc6addac2aa5fd22ea9263d5e641d"
SOURCE_FILES = ["manifest.json", "metrics.json", "confusion.csv", "stage1_window_scores.csv.gz",
                "stage1_selection.csv", "stage2_selection.csv", "stage2_episode_predictions.csv",
                "units_three_class.csv", "shap_stage1_phi.csv.gz", "shap_stage1_x.csv.gz",
                "shap_stage2_phi.csv.gz", "shap_stage2_x.csv.gz", "shap_stage1_summary.csv",
                "shap_stage2_summary.csv", "comparison/predictions_paired.csv"]
CORE = ["rmssd_ms", "sdnn_ms", "blink_rate_per_minute", "ear_left_mean", "ear_left_std",
        "ear_right_mean", "ear_right_std", "iris_size_estimate_mean", "iris_size_estimate_std"]
LEVELS = ["lvl:" + name for name in CORE]
DELTAS = ["dlt:" + name for name in CORE]
HEAD = ["dlt:head_" + axis + "_" + stat for axis in ("pitch", "yaw") for stat in ("mean", "std")]
ACTIVE_S2 = ["lvl:rmssd_baseline_ratio"] + DELTAS
TOL = 1e-6
TABLES = ["participants.csv", "units.csv", "windows.csv", "shap_stage1_phi.csv", "shap_stage1_x.csv",
          "shap_stage2_phi.csv", "shap_stage2_x.csv", "shap_stage1_summary.csv", "shap_stage2_summary.csv",
          "confusion.csv"]
REQUIRED = {
    "units.csv": ["participant", "unit", "kind", "true", "pred", "correct", "n_windows", "frac_flag",
                  "prob_overload", "prob_overload_full", "s2_threshold", "rating"],
    "windows.csv": ["participant", "unit", "window", "order", "t_rel_s", "score", "threshold", "flag_zero", "y_zero"],
    "participants.csv": ["participant", "s1_config", "s1_threshold", "s2_variant", "s2_threshold"],
}
CLASSES = ["Zero", "NonOverload", "Overload"]
ZERO_FRACTION = 0.5


class PackageError(Exception):
    """Paket tidak dapat dipakai. Pesan menyebut berkas atau kolom yang perlu diperiksa."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sources(hashes):
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if set(hashes) != set(SOURCE_FILES) or digest != SOURCE_DIGEST:
        raise PackageError("SHA-256 sumber berbeda dari eksekusi model")


def load_package(folder=DEFAULT):
    """Baca paket setelah memeriksa manifes, nilai SHA-256, skema, dan kunci."""
    folder = Path(folder)
    mpath = folder / "manifest.json"
    if not mpath.exists():
        raise PackageError("manifest.json tidak ditemukan")
    manifest = json.loads(mpath.read_text(encoding="utf8"))
    if manifest.get("source_run") != RUN_ID or manifest.get("schema_version") != "8.1":
        raise PackageError("Paket bukan keluaran dasbor yang ditetapkan")
    check_sources(manifest.get("source_sha256", {}))
    if set(manifest.get("files", {})) != set(TABLES) | {"metrics.json"}:
        raise PackageError("Daftar berkas paket tidak lengkap")
    for name, info in manifest.get("files", {}).items():
        path = folder / name
        if not path.exists():
            raise PackageError(f"Berkas {name} tidak ditemukan")
        if sha256(path) != info["sha256"]:
            raise PackageError(f"Nilai SHA-256 {name} tidak sama dengan manifes")
    data = {name.removesuffix(".csv"): pd.read_csv(folder / name) for name in TABLES}
    data["metrics"] = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    data["manifest"] = manifest
    for name, cols in REQUIRED.items():
        missing = [c for c in cols if c not in data[name.removesuffix(".csv")].columns]
        if missing:
            raise PackageError(f"Kolom {', '.join(missing)} tidak ada di {name}")
    u, w = data["units"], data["windows"]
    if u.duplicated(["participant", "unit"]).any():
        raise PackageError("Kunci unit ganda di units.csv")
    if w.window.duplicated().any():
        raise PackageError("Kunci window ganda di windows.csv")
    if u[["participant", "unit"]].isna().any().any() or w[["participant", "unit", "window"]].isna().any().any():
        raise PackageError("Ada kunci kosong di units.csv atau windows.csv")
    keys = set(zip(u.participant, u.unit))
    if not set(zip(w.participant, w.unit)) <= keys:
        raise PackageError("windows.csv memuat unit yang tidak ada di units.csv")
    for col in ("flag_zero", "correct"):
        for t in (w, u):
            if col in t and t[col].dtype != bool:
                t[col] = t[col].astype(str).str.lower().map({"true": True, "false": False})
                if t[col].isna().any():
                    raise PackageError(f"Kolom {col} memuat nilai selain benar/salah")
    for name in TABLES:
        if len(data[name[:-4]]) != manifest["files"][name]["rows"]:
            raise PackageError(f"Jumlah baris tidak cocok di {name}")
    for stage, cols, ids in [(1, LEVELS + DELTAS + HEAD, ["window"]),
                             (2, LEVELS + ACTIVE_S2, ["participant", "unit"])]:
        for suffix in ("x", "phi"):
            table = data[f"shap_stage{stage}_{suffix}"]
            if list(table.columns) != ids + cols or table.duplicated(ids).any():
                raise PackageError(f"Kunci atau fitur SHAP Tahap {stage} tidak sesuai")
        summary = data[f"shap_stage{stage}_summary"]
        if sorted(summary.feature) != sorted(cols):
            raise PackageError(f"Ringkasan SHAP Tahap {stage} tidak sesuai")
    return data


def auc(y, s):
    """ROC-AUC berbasis peringkat; pasangan dengan skor sama diberi bobot setengah."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    r = pd.Series(s).rank(method="average").to_numpy()
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def decide(frac, prob, thr):
    if frac >= ZERO_FRACTION:
        return "Zero"
    return "Overload" if prob >= thr else "NonOverload"


def three_class(true, pred):
    true, pred = pd.Series(true), pd.Series(pred)
    f1 = []
    for c in CLASSES:
        tp = ((true == c) & (pred == c)).sum()
        p = tp / (pred == c).sum() if (pred == c).any() else 0.0
        r = tp / (true == c).sum()
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {"macro_f1": float(np.mean(f1)), "accuracy": float((true == pred).mean())}


def verify(folder=DEFAULT):
    errors = []
    try:
        d = load_package(folder)
    except (PackageError, OSError, KeyError, ValueError, TypeError) as e:
        return [str(e)]
    u, w, m = d["units"], d["windows"], d["metrics"]

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    source = APP.parent / "outputs" / RUN_ID
    if source.is_dir():
        for name, digest in d["manifest"]["source_sha256"].items():
            check((source / name).is_file() and sha256(source / name) == digest, f"Sumber berubah: {name}")

    # cakupan
    check(u.participant.nunique() == 17, f"Partisipan {u.participant.nunique()}, seharusnya 17")
    check(len(w) == 1759, f"Window evaluasi {len(w)}, seharusnya 1759")
    check((u.kind == "segmen").sum() == 30, "Segmen jeda bukan 30")
    check((u.kind == "episode").sum() == 126, "Episode bukan 126")
    check(len(u) == 156, f"Unit {len(u)}, seharusnya 156")
    check((w.y_zero == 1).sum() == 66 and (w.y_zero == 0).sum() == 1693, "Komposisi window jeda dan pengerjaan berubah")

    # pemetaan window ke unit
    n = w.groupby(["participant", "unit"]).size()
    nu = u.set_index(["participant", "unit"]).n_windows
    check(n.reindex(nu.index).eq(nu).all(), "Jumlah window per unit tidak sama dengan n_windows")
    frac = w.groupby(["participant", "unit"]).flag_zero.mean().reindex(nu.index)
    check(np.allclose(frac.to_numpy(), u.set_index(["participant", "unit"]).frac_flag.to_numpy(), atol=TOL),
          "Proporsi window bertanda jeda tidak sama dengan frac_flag")
    check((w.flag_zero == (w.score >= w.threshold)).all(), "Penanda jeda tidak sesuai skor dan ambang")

    # jalur keputusan
    rec = [decide(f, p, t) for f, p, t in zip(u.frac_flag, u.prob_overload, u.s2_threshold)]
    check((pd.Series(rec, index=u.index) == u.pred).all(), "Keputusan yang dihitung ulang berbeda dengan pred")
    check((u.pred == "Zero").sum() == 34, "Jumlah unit yang diprediksi jeda bukan 34")
    check(((u.pred == "Zero") & (u.kind == "episode")).sum() == m["task_routed_zero"],
          "Jumlah episode yang dialihkan ke jeda berbeda dengan metrics.json")
    check((u.correct == (u.true == u.pred)).all(), "Kolom correct tidak sesuai")

    # confusion matrix
    cm = pd.crosstab(u.true, u.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    ref = d["confusion"].set_index("true").reindex(index=CLASSES, columns=CLASSES)
    check((cm.to_numpy() == ref.to_numpy()).all(), "Confusion matrix berbeda dengan confusion.csv")

    check(cm.values.tolist() == [[25, 4, 1], [8, 80, 15], [1, 14, 8]], "Matriks berbeda dari hasil model")
    p = d["participants"]
    check(sorted(p.participant) == [f"P{i:02d}" for i in range(1, 18)]
          and set(u.participant) == set(p.participant), "Kode partisipan tidak sesuai")
    check(p.s2_variant.eq("dlt|window").all(), "Varian Tahap 2 tidak sesuai")
    if p.participant.is_unique:
        limits = p.set_index("participant")
        check(np.allclose(w.threshold, w.participant.map(limits.s1_threshold))
              and np.allclose(u.s2_threshold, u.participant.map(limits.s2_threshold)), "Ambang per putaran berbeda")

    # metrik
    tc = three_class(u.true, u.pred)
    check(abs(tc["macro_f1"] - m["three_class"]["macro_f1"]) <= TOL, "Macro-F1 berbeda dengan metrics.json")
    check(abs(tc["accuracy"] - m["three_class"]["accuracy"]) <= TOL, "Akurasi berbeda dengan metrics.json")
    check(abs(auc(w.y_zero, w.score) - m["stage1"]["auc"]) <= TOL, "ROC-AUC Tahap 1 berbeda dengan metrics.json")
    ep = u[u.kind == "episode"]
    check(abs(auc(ep.true == "Overload", ep.prob_overload_full) - m["stage2"]["auc"]) <= TOL,
          "ROC-AUC Tahap 2 berbeda dengan metrics.json")

    check(np.isclose((np.diag(cm) / cm.sum(axis=1)).mean(), m["three_class"]["balanced_accuracy_3c"]),
          "Balanced accuracy tiga kelas tidak sesuai")
    check(ep.prob_overload_full.notna().all() and u.loc[u.kind.eq("segmen"), "prob_overload_full"].isna().all(),
          "Cakupan skor mandiri Tahap 2 tidak sesuai")
    check((ep.true.eq("Overload") & ep.prob_overload_full.ge(ep.s2_threshold)).sum() == m["stage2"]["tp"] == 10,
          "Hitungan Overload pada episode lengkap berbeda")
    check(u.loc[u.frac_flag.lt(ZERO_FRACTION), "prob_overload"].between(0, 1).all()
          and w.score.between(0, 1).all(), "Skor keputusan kosong atau di luar rentang")

    # TreeSHAP
    p1, x1, p2, x2 = d["shap_stage1_phi"], d["shap_stage1_x"], d["shap_stage2_phi"], d["shap_stage2_x"]
    check(set(p1.window) == set(w.window) and list(p1.columns) == list(x1.columns), "Kunci atau kolom SHAP Tahap 1 tidak cocok")
    check(set(zip(p2.participant, p2.unit)) == set(zip(ep.participant, ep.unit)), "Kunci SHAP Tahap 2 tidak cocok dengan episode")
    check(list(p2.columns) == list(x2.columns), "Kolom SHAP Tahap 2 tidak cocok dengan nilai masukan")
    check(x1.window.equals(p1.window) and x2[["participant", "unit"]].equals(p2[["participant", "unit"]]),
          "Urutan kunci fitur dan SHAP berbeda")
    check(x2[LEVELS].isna().all().all() and p2[LEVELS].eq(0).all().all()
          and np.isfinite(x2[ACTIVE_S2]).all().all(), "Kolom aktif Tahap 2 tidak sesuai")
    for stage, values in [(1, p1.drop(columns="window")), (2, p2.drop(columns=["participant", "unit"]))]:
        summary = d[f"shap_stage{stage}_summary"].set_index("feature")
        shares = values.abs().div(values.abs().sum(axis=1).replace(0, np.nan), axis=0).mean()
        check(np.allclose(shares, summary.loc[shares.index, "share"], atol=1e-10, rtol=0),
              f"Porsi kontribusi SHAP Tahap {stage} tidak cocok")
    return errors


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    errors = verify(folder)
    if errors:
        print("Paket TIDAK lolos verifikasi:")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("Paket lolos verifikasi: cakupan, pemetaan, keputusan, confusion matrix, metrik, dan kunci TreeSHAP sesuai")


if __name__ == "__main__":
    main()
