"""Uji fungsional antarmuka dengan Streamlit AppTest (skenario black-box Tabel IV-14).

    .venv\\Scripts\\python.exe -m pytest tests -q
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def sel(at, label):
    return next(s for s in at.selectbox if s.label == label)


def page_text(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(i.value for i in at.info)


def step(at, n):
    for _ in range(n):
        at.button(key="next").click().run()
    return at


def test_tc01_ringkasan_156_kejadian_17_partisipan():
    at = run()
    text = page_text(at)
    assert "17 partisipan" in text and "156 kejadian" in text
    assert "113 dari 156" in text  # tebakan tepat, sama dengan akurasi 0,724


def test_tc02_ganti_partisipan_mengembalikan_simulasi():
    at = run()
    step(at, 2)
    assert at.session_state.step == 2
    sel(at, "Partisipan").select("P02").run()
    assert at.session_state.step == 0
    assert all(o.startswith("E") or o.startswith("J") for o in sel(at, "Kejadian").options)


def test_tc03_kotak_kenyataan_dan_tebakan():
    at = run()
    sel(at, "Baris: kenyataan").select("Non-Overload").run()
    sel(at, "Kolom: tebakan model").select("Overload").run()
    assert "15 kejadian" in page_text(at)
    assert len(at.dataframe[0].value) == 15


def test_tc04_dua_dari_empat_berhenti_pada_jeda():
    at = run()
    sel(at, "Partisipan").select("P06").run()
    sel(at, "Kejadian").select("E02").run()
    step(at, 2)
    text = page_text(at)
    assert "4 potongan" in text and "Terlihat seperti jeda</span><b class=\"\">2</b>" in text
    assert "Tidak (Zero Load)" in text and "Dilewati" in text
    assert "Zero Load" in page_text(at)


def test_tc05_sembilan_dari_57_beban_berlebih():
    at = run()
    sel(at, "Partisipan").select("P01").run()
    sel(at, "Kejadian").select("E09").run()
    step(at, 2)
    text = page_text(at)
    assert "57 potongan" in text and "9 dari 57" in text
    assert "Skor Overload</span><b class=\"\">71%</b>" in text and "Batas P01</span><b class=\"\">60%</b>" in text
    text = page_text(at)
    assert "0,710" in text and "0,600" in text and "0,750" in text
    step(at, 1)
    text = page_text(at)
    assert "10 dari 10" in text and ">Tepat<" in text


def test_tc07_kejadian_jeda_tanpa_penjelasan_pertanyaan_2():
    at = run()
    sel(at, "Partisipan").select("P01").run()
    sel(at, "Kejadian").select("J01").run()
    assert any("Atribusi tahap kedua hanya tersedia" in i.value for i in at.info)


def test_tc08_penyaring_kosong_lalu_dihapus():
    at = run()
    sel(at, "Partisipan").select("P01").run()
    sel(at, "Kenyataan").select("Overload").run()
    sel(at, "Tebakan model").select("Zero Load").run()
    assert any("Tidak ada kejadian yang cocok" in i.value for i in at.info)
    next(b for b in at.button if b.label == "Hapus filter").click().run()
    assert sel(at, "Kenyataan").value == "Semua"
    assert not any("Tidak ada kejadian yang cocok" in i.value for i in at.info)


def test_tc10_tidak_ada_identitas_asli_di_layar():
    at = run()
    text = page_text(at)
    for s in at.selectbox:
        text += " " + " ".join(map(str, s.options))
    assert "coding_task" not in text
    assert all(str(o).startswith("P") for o in sel(at, "Partisipan").options)


@pytest.mark.parametrize("unit", ["E09", "J01"])
def test_tc10_simulasi_konsisten_saat_diulang(unit):
    a, b = run(), run()
    for at in (a, b):
        sel(at, "Partisipan").select("P01").run()
        sel(at, "Kejadian").select(unit).run()
        step(at, 3)
    assert page_text(a) == page_text(b)


def test_label_tombol_berikutnya_mengikuti_jalur():
    at = run()
    sel(at, "Partisipan").select("P01").run()
    sel(at, "Kejadian").select("E09").run()
    labels = []
    for _ in range(3):
        labels.append(at.button(key="next").label)
        step(at, 1)
    assert labels == ["Berikutnya: sedang mengerjakan soal?", "Berikutnya: bebannya berlebih?",
                      "Berikutnya: bandingkan dengan kenyataan"]
    assert at.button(key="next").label == "Simulasi selesai" and at.button(key="next").disabled
    at2 = run()
    sel(at2, "Partisipan").select("P06").run()
    sel(at2, "Kejadian").select("E02").run()
    step(at2, 1)
    assert at2.button(key="next").label == "Berikutnya: lewati pertanyaan kedua"


@pytest.mark.parametrize("label", ["Zero Load", "Non-Overload", "Overload"])
def test_label_contoh_dan_hasil(label):
    at = run()
    at.button_group(key="ex_pick").set_value(label).run()
    step(at, 3)
    assert not at.exception
    assert f'<div class="big">{label}</div>' in page_text(at)
    assert f'Tebakan model</span><b class="">{label}</b>' in page_text(at)


def test_contoh_kasus_memilih_kejadian_dan_mengulang_langkah():
    at = run()
    ctl = at.button_group(key="ex_pick")
    assert len(ctl.options) == 5
    ctl.set_value("Terlewat").run()
    assert sel(at, "Partisipan").value == "P06" and sel(at, "Kejadian").value == "E13"
    assert at.session_state.step == 0
    step(at, 3)
    text = page_text(at)
    assert "10 dari 10" in text and ">Keliru<" in text
    sel(at, "Partisipan").select("P02").run()
    assert at.session_state.ex_pick is None  # pilihan manual melepas contoh


def test_dua_kelompok_saja_pada_tahap_kedua():
    at = run()
    captions = [e.value for e in at.caption]
    assert any("62,85%" in s and "Kepala 22,06%" in s and "15,09%" in s for s in captions)
    assert any("68,72%" in s and "31,28%" in s and "Kepala" not in s for s in captions)


def test_skor_pengisi_jeda_tidak_ditampilkan():
    at = run()
    at.button_group(key="ex_pick").set_value("Dikira jeda").run()
    step(at, 2)
    assert "Tahap kedua dilewati" in page_text(at)
    assert "skor akhir 0,000" not in page_text(at)
    assert "label acuan Non-Overload" not in page_text(at)
    step(at, 1)
    assert "label acuan Non-Overload, prediksi Zero Load" in page_text(at)
    at.button(key="reset").click().run()
    assert at.session_state.step == 0
    step(at, 3)
    assert "label acuan Non-Overload, prediksi Zero Load" in page_text(at)


def test_detail_teknis():
    text = page_text(run())
    assert all(x in text for x in ["0,894", "0,729", "0,639", "0,724"])


TABS = ["Simulasi", "Hasil keseluruhan", "Penjelasan model", "Detail teknis"]


def test_empat_tab_tanpa_demo():
    labels = [t.label for t in run().tabs]
    assert labels[:4] == TABS
    assert "Demo Prediksi" not in labels


def test_pilihan_kejadian_hanya_di_tab_simulasi():
    at = run()
    sim = {s.label for s in at.tabs[0].selectbox}
    assert {"Partisipan", "Kejadian"} <= sim
    assert sum(s.label == "Partisipan" for s in at.selectbox) == 1
    lain = {s.label for t in at.tabs[1:4] for s in t.selectbox}
    assert not {"Partisipan", "Kejadian"} & lain


def test_tanpa_sakelar_angka_teknis_dan_angka_selalu_tampil():
    at = run()
    assert len(at.toggle) == 0
    sel(at, "Partisipan").select("P01").run()
    sel(at, "Kejadian").select("E09").run()
    step(at, 2)
    text = page_text(at)
    assert "0,710" in text and "0,600" in text and "0,750" in text


def test_penjelasan_model_mengikuti_simulasi():
    at = run()
    sel(at, "Partisipan").select("P06").run()
    sel(at, "Kejadian").select("E02").run()
    assert "Kejadian dari tab Simulasi: P06 · E02" in page_text(at)
    assert any(h.value == "Pertanyaan 1 · P06 · E02" for h in at.subheader)
