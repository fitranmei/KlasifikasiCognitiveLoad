"""Uji otomatis paket data aplikasi.

    .venv\\Scripts\\python.exe -m pytest tests -q
"""
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from verify_data import DEFAULT, PackageError, decide, load_package, sha256, verify  # noqa: E402


@pytest.fixture(scope="module")
def pkg():
    return load_package(DEFAULT)


def test_paket_resmi_lolos_verifikasi():
    assert verify(DEFAULT) == []


def test_tc04_dua_dari_empat_window_berhenti_pada_zero(pkg):
    u = pkg["units"]
    row = u[(u.n_windows == 4) & (u.frac_flag == 0.5) & (u.kind == "episode")]
    assert len(row) >= 1
    assert (row.pred == "Zero").all()


def test_tc05_sembilan_dari_57_window_diteruskan_dan_overload(pkg):
    u, w = pkg["units"], pkg["windows"]
    row = u[(u.n_windows == 57) & (u.pred == "Overload")]
    assert len(row) == 1
    r = row.iloc[0]
    flags = w[(w.participant == r.participant) & (w.unit == r.unit)].flag_zero
    assert flags.sum() == 9
    assert round(r.prob_overload, 3) == 0.710 and round(r.s2_threshold, 3) == 0.60
    assert round(r.prob_overload_full, 3) == 0.750


def test_tc06_skor_tepat_pada_ambang_menjadi_overload():
    assert decide(0.0, 0.65, 0.65) == "Overload"
    assert decide(0.0, 0.6499999, 0.65) == "NonOverload"
    assert decide(0.5, 0.99, 0.65) == "Zero"


def _copy(tmp_path):
    dst = tmp_path / "paket"
    shutil.copytree(DEFAULT, dst)
    return dst


def test_tc09_sha256_berbeda_ditolak(tmp_path):
    dst = _copy(tmp_path)
    with open(dst / "units.csv", "a", encoding="utf8") as f:
        f.write("\n")
    with pytest.raises(PackageError, match="SHA-256 units.csv"):
        load_package(dst)


def test_tc09_kunci_unit_rusak_ditolak(tmp_path):
    dst = _copy(tmp_path)
    u = pd.read_csv(dst / "units.csv")
    u.loc[1, "unit"] = u.loc[0, "unit"]
    u.loc[1, "participant"] = u.loc[0, "participant"]
    u.to_csv(dst / "units.csv", index=False)
    man = json.loads((dst / "manifest.json").read_text(encoding="utf8"))
    man["files"]["units.csv"]["sha256"] = sha256(dst / "units.csv")
    (dst / "manifest.json").write_text(json.dumps(man), encoding="utf8")
    with pytest.raises(PackageError, match="Kunci unit ganda"):
        load_package(dst)


def test_tc10_hanya_kode_samaran_dan_waktu_relatif(pkg):
    assert pkg["units"].participant.str.fullmatch(r"P\d{2}").all()
    assert pkg["units"].unit.str.fullmatch(r"[EJ]\d{2}").all()
    text = "".join(p.read_text(encoding="utf8") for p in DEFAULT.glob("*.csv"))
    assert not re.search(r"20\d\d-\d\d-\d\d", text), "waktu absolut tidak boleh ada di paket"
    assert "coding_task" not in text, "ID sesi asli tidak boleh ada di paket"


@pytest.mark.parametrize("field", ["source_run", "source_sha256", "rows", "head_stage2"])
def test_tolakan_paket_tercampur(tmp_path, field):
    dst = _copy(tmp_path)
    path = dst / "manifest.json"
    man = json.loads(path.read_text(encoding="utf8"))
    if field == "source_run":
        man[field] = "eksekusi_lain"
    elif field == "source_sha256":
        man[field]["metrics.json"] = "0" * 64
    elif field == "rows":
        man["files"]["windows.csv"]["rows"] -= 1
    else:
        key = "shap_stage2_phi.csv"
        table = dst / key
        table.write_bytes(table.read_bytes().replace(b"dlt:rmssd_ms", b"dlt:head_pitch_mean"))
        man["files"][key]["sha256"] = sha256(table)
    path.write_text(json.dumps(man), encoding="utf8")
    with pytest.raises(PackageError):
        load_package(dst)


def test_urutan_dan_waktu_relatif(pkg):
    w = pkg["windows"]
    groups = w.groupby(["participant", "unit"])
    assert w.order.eq(groups.cumcount() + 1).all()
    assert groups.t_rel_s.first().eq(0).all()
    diff = groups.t_rel_s.diff().dropna()
    assert (diff >= 5).all() and (diff > 5).any()
    assert (w.participant + "-" + w.unit + "-W" + w.order.map(lambda i: f"{i:03d}")).eq(w.window).all()


def test_overload_sebelum_dan_sesudah_penyaringan(pkg):
    pos = pkg["units"].query("true == 'Overload'")
    assert len(pos) == 23 and (pos.prob_overload_full >= pos.s2_threshold).sum() == 10
    assert pos.pred.eq("Overload").sum() == 8


def test_head_pose_hanya_tahap_pertama(pkg):
    first = pkg["shap_stage1_summary"]
    second = pkg["shap_stage2_summary"]
    assert len(first) == 22 and first.feature.str.contains("head_").sum() == 4
    assert len(second) == 19 and not second.feature.str.contains("head_").any()
    assert pkg["shap_stage2_x"].drop(columns=["participant","unit"]).notna().sum(axis=1).eq(10).all()
