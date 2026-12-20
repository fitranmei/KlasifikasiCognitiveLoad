"""Pelatihan dan evaluasi klasifikasi beban kognitif dua tahap (nested LOPO).

Tahap 1 memisahkan jeda (Zero Load) dari pengerjaan tugas. Tahap 2 memisahkan
Overload dari Non-Overload. Orientasi kepala hanya dipakai pada tahap 1.

    python model/pipeline.py [--dataset FOLDER] [--output FOLDER]
"""
import argparse
from itertools import product

import shap
from joblib import Parallel, delayed

from common import *  # noqa: F401,F403
from common import _design, _style

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "analysis_sessions/dataset_fusion/output"
ZD, S1_POLICY, S2_POLICY, N_BOOT, BG_N = "zcore", "fpr10", "fa_cap25_max_rec", 2000, 100
S1_COLS = [f"lvl:{c}" for c in CORE9] + [f"dlt:{c}" for c in CORE9 + HEAD4]
RAW = FEATURE_SETS["core9_head4_base"]
ALL_NAMES = [f"lvl:{c}" for c in RAW] + [f"dlt:{c}" for c in RAW if c in HISTORY_FEATURES]
D_NAMES = [f"lvl:{c}" for c in CORE9 + BASE1] + [f"dlt:{c}" for c in CORE9]
S2_KEEP = [ALL_NAMES.index(c) for c in D_NAMES]
INPUTS = {"lvldlt": D_NAMES.copy(),
          "dlt": [n for n in D_NAMES if n.startswith("dlt:") or n == "lvl:rmssd_baseline_ratio"]}
UNITS = ("window", "episode")
VARIANTS = [f"{i}|{u}" for i, u in product(INPUTS, UNITS)]
T2 = ([dict(model=m, max_depth=d) for m in ("rf", "et") for d in (2, 3)]
      + [dict(model="xgb", max_depth=d) for d in (1, 2)] + [dict(model="lgbm", num_leaves=n) for n in (2, 4)])
T2_KEYS = [s1_key(c) for c in T2]
GROUP = {**{c: "HRV" for c in HRV2 + BASE1}, **{c: "Mata" for c in EYE7}, **{c: "Kepala" for c in HEAD4}}


# ---------------------------------------------------------------- Tahap 1
def s1_xy(pool, hist, fit_people, held_people):
    assert not set(fit_people) & set(held_people)
    fit = pool[pool.participant_id.isin(fit_people)]
    held = pool[pool.participant_id.isin(held_people) & (pool.in_v4 | pool.zfb)]
    tr = fit[fit.task_train | fit[ZD]]
    Xf, Xh = s1_design(tr, held, CORE9 + HEAD4, "hybrid", hist)
    keep = [i for i in range(Xf.shape[1]) if i not in HEAD_LVL_S1]
    return Xf[:, keep], tr[ZD].astype(int).to_numpy(), Xh[:, keep], held.window_id.to_numpy()


def s1_fit(pool, hist, fit_people, held_people):
    Xf, y, Xh, idx = s1_xy(pool, hist, fit_people, held_people)
    return {s1_key(c): pd.Series(r3_make_tree_s1(c, y).fit(Xf, y).predict_proba(Xh)[:, 1], index=idx) for c in R3_TREEC}


def stage1(pool, hist, people):
    everyone = sorted(pool.participant_id.unique())
    jobs = [((p, None), [q for q in everyone if q != p], [p]) for p in people]
    jobs += [((p, q), [r for r in everyone if r not in (p, q)], [q]) for p in people for q in people if q != p]
    res = dict(zip([j[0] for j in jobs], Parallel(n_jobs=-1, verbose=10)(delayed(s1_fit)(pool, hist, f, h) for _, f, h in jobs)))
    lab = pool.set_index("window_id")
    keys = [s1_key(c) for c in R3_TREEC]
    rows, sel = [], []
    for p in people:
        sc = {}
        for k in keys:
            s = pd.concat([res[(p, q)][k] for q in people if q != p])
            sc[k] = s[(lab.loc[s.index, "in_v4"] | lab.loc[s.index, ZD]).to_numpy(bool)]
        yy = {k: lab.loc[s.index, ZD].astype(int).to_numpy() for k, s in sc.items()}
        auc = {k: roc_auc_score(yy[k], sc[k]) for k in keys}
        best = max(keys, key=lambda k: (auc[k], -keys.index(k)))
        thr = choose_s1_threshold(yy[best], sc[best].to_numpy())[S1_POLICY]
        so = res[(p, None)][best]
        rows.append(pd.DataFrame(dict(window_id=so.index, participant_id=p, config=best, score=so.values,
                                      threshold=thr, flag_zero=so.values >= thr)))
        sel.append(dict(fold=p, config=best, inner_auc=auc[best], threshold=thr))
    out = pd.concat(rows, ignore_index=True)
    out["y_zero"] = lab.loc[out.window_id, ZD].astype(int).to_numpy()
    out["evaluated"] = (lab.loc[out.window_id, "in_v4"] | lab.loc[out.window_id, ZD]).to_numpy(bool)
    return out, pd.DataFrame(sel)


# ---------------------------------------------------------------- Tahap 2
def make_s2(cfg, unit):
    leaf = 20 if unit == "window" else 5
    m, kw = cfg["model"], dict(n_jobs=1, random_state=SEED)
    if m in ("rf", "et"):
        cls = RandomForestClassifier if m == "rf" else ExtraTreesClassifier
        return cls(n_estimators=300, max_depth=cfg["max_depth"], min_samples_leaf=leaf, max_features="sqrt", **kw)
    if m == "xgb":
        return XGBClassifier(n_estimators=200, max_depth=cfg["max_depth"], learning_rate=0.05,
                             min_child_weight=5 if unit == "window" else 1, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", eval_metric="logloss", **kw)
    return LGBMClassifier(n_estimators=200, num_leaves=cfg["num_leaves"], learning_rate=0.05,
                          min_child_samples=30 if unit == "window" else 5, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, verbose=-1, **kw)


def ep_table(X, ids, names):
    g = pd.DataFrame(X, columns=names).groupby(np.asarray(ids), sort=True)
    return pd.concat([g.mean().add_prefix("mean|"), g.quantile(0.75).add_prefix("p75|")], axis=1)


def s2_data(df, zrows, refs_ext, fit_people, held_people):
    assert not set(fit_people) & set(held_people)
    fit = df[df.participant_id.isin(fit_people)].reset_index(drop=True)
    held = df[df.participant_id.isin(held_people)].assign(unit_id=lambda d: d.episode_id)
    if zrows is not None:
        held = pd.concat([held, zrows[zrows.participant_id.isin(held_people)]], ignore_index=True)
    held = held.reset_index(drop=True)
    # Transformasi dihitung per kolom, lalu semua kolom kepala dibuang sebelum fit/prediksi.
    Xf, Xh = _design(fit, held, "core9_head4_base", "hybrid", refs_ext, None, "A")
    Xf, Xh = Xf[:, S2_KEEP], Xh[:, S2_KEEP]
    assert Xf.shape[1] == Xh.shape[1] == len(D_NAMES) == 19
    return fit, held, Xf, Xh


def s2_train(fit, Xf, variant, cfg):
    inp, unit = variant.split("|")
    cols = [D_NAMES.index(n) for n in INPUTS[inp]]
    X = Xf[:, cols]
    if unit == "window":
        y = fit.y.to_numpy(int)
        w = episode_balanced_window_weights(fit, y, clip_max=5.0)
    else:
        T = ep_table(X, fit.episode_id, INPUTS[inp])
        y = fit.groupby("episode_id").y.first().reindex(T.index).to_numpy(int)
        X = T.to_numpy(float)
        w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (y == 0).sum()))
    assert X.shape[1] == len(INPUTS[inp]) * (2 if unit == "episode" else 1)
    return make_s2(cfg, unit).fit(X, y, sample_weight=w), X, y, w


def s2_score(model, held, Xh, variant, mask):
    inp, unit = variant.split("|")
    X, ids = Xh[mask][:, [D_NAMES.index(n) for n in INPUTS[inp]]], held.unit_id.to_numpy()[mask]
    if len(X) == 0:
        return pd.Series(dtype=float)
    if unit == "window":
        s = pd.Series(model.predict_proba(X)[:, 1], index=ids)
        return s.groupby(level=0).agg(top50)
    T = ep_table(X, ids, INPUTS[inp])
    return pd.Series(model.predict_proba(T.to_numpy(float))[:, 1], index=T.index)


def s2_fit(df, zrows, refs_ext, flags, fit_people, held_people):
    fit, held, Xf, Xh = s2_data(df, zrows, refs_ext, fit_people, held_people)
    v4 = held.window_id.isin(df.window_id).to_numpy()
    keep = None if flags is None else ~held.window_id.map(flags).fillna(False).to_numpy(bool)
    full, filt = {}, {}
    for v in VARIANTS:
        for cfg, k in zip(T2, T2_KEYS):
            m = s2_train(fit, Xf, v, cfg)[0]
            full[(v, k)] = s2_score(m, held, Xh, v, v4)
            if keep is not None:
                filt[(v, k)] = s2_score(m, held, Xh, v, keep)
    return full, filt


def zscore_mean(d, stats, v):
    return sum((d[(v, k)] - stats[(v, k)][0]) / stats[(v, k)][1] for k in T2_KEYS) / len(T2_KEYS)


def stage2(df, meta, z, refs_ext, flags, people):
    jobs = [((p, None), z, flags, [q for q in people if q != p], [p]) for p in people]
    jobs += [((p, q), None, None, [r for r in people if r not in (p, q)], [q]) for p in people for q in people if q != p]
    res = dict(zip([j[0] for j in jobs],
                   Parallel(n_jobs=-1, verbose=10)(delayed(s2_fit)(df, zz, refs_ext, fl, f, h) for _, zz, fl, f, h in jobs)))
    rows, sel, filt_prob, prm = [], [], {}, {}
    for p in people:
        inner = {}
        for key in product(VARIANTS, T2_KEYS):
            inner[key] = pd.concat([res[(p, q)][0][key] for q in people if q != p])
        idx = inner[(VARIANTS[0], T2_KEYS[0])].index
        y_in = meta.loc[idx, "y"].astype(int)
        inner = {k: s.reindex(idx) for k, s in inner.items()}
        stats = {k: (s.mean(), s.std() + 1e-12) for k, s in inner.items()}
        s_in = {v: zscore_mean(inner, stats, v) for v in VARIANTS}
        auc = {v: safe_auc(y_in, s_in[v]) for v in VARIANTS}
        best = max(VARIANTS, key=lambda v: (auc[v], -VARIANTS.index(v)))
        cal = PlattBalanced().fit(s_in[best], y_in)
        thr = choose_thresholds(y_in, cal.transform(s_in[best]))[S2_POLICY]
        full, filt = res[(p, None)]
        so = zscore_mean(full, stats, best)
        prob = cal.transform(so)
        rows.append(pd.DataFrame(dict(episode_id=so.index, participant_id=p, y=meta.loc[so.index, "y"].astype(int).values,
                                      variant=best, prob=prob, threshold=thr, predicted=(prob >= thr).astype(int))))
        sf = zscore_mean(filt, stats, best)
        filt_prob[p] = pd.Series(cal.transform(sf), index=sf.index)
        prm[p] = dict(variant=best, thr=thr, sd={k: stats[(best, k)][1] for k in T2_KEYS})
        sel.append(dict(fold=p, variant=best, threshold=thr, **{f"inner_auc|{v}": a for v, a in auc.items()}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(sel), filt_prob, prm


# ---------------------------------------------------------------- End-to-end
def end_to_end(units, flags, filt_prob, prm, people):
    u = units.copy()
    u["flag"] = u.window_id.map(flags).fillna(False).astype(bool)
    rows = []
    for p in people:
        for uid, g in u[u.participant_id == p].groupby("unit_id"):
            zero = g.flag.mean() >= UNIT_ZERO_FRACTION
            prob = 0.0 if zero else float(filt_prob[p][uid])
            rows.append(dict(unit_id=uid, participant_id=p, true=g.true.iloc[0], n_windows=len(g),
                             frac_flag=g.flag.mean(), prob_overload=prob,
                             pred="Zero" if zero else ("Overload" if prob >= prm[p]["thr"] else "NonOverload")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- SHAP
def tree_shap(model, kind, X_bg, X):
    rng = np.random.default_rng(SEED)
    bg = X_bg[rng.choice(len(X_bg), size=min(BG_N, len(X_bg)), replace=False)]
    ex = shap.TreeExplainer(model, data=shap.maskers.Independent(bg, max_samples=len(bg)),
                            feature_perturbation="interventional",
                            model_output="probability" if kind in ("xgb", "lgbm") else "raw")
    sv = np.asarray(ex.shap_values(X, check_additivity=False))
    sv = sv[..., 1] if sv.ndim == 3 else sv
    err = np.abs(sv.sum(1) + float(np.atleast_1d(ex.expected_value)[-1]) - model.predict_proba(X)[:, 1]).max()
    return sv, float(err)


def shap_s1(pool, hist, everyone, p, key):
    cfg = next(c for c in R3_TREEC if s1_key(c) == key)
    Xf, y, Xh, idx = s1_xy(pool, hist, [q for q in everyone if q != p], [p])
    m = r3_make_tree_s1(cfg, y).fit(Xf, y)
    sv, err = tree_shap(m, cfg["model"], Xf, Xh)
    return (pd.DataFrame(sv, index=idx, columns=S1_COLS), pd.DataFrame(Xh, index=idx, columns=S1_COLS),
            pd.Series(m.predict_proba(Xh)[:, 1], index=idx), err)


def shap_s2(df, refs_ext, people, p, prm):
    """Atribusi per episode pada skor ensemble (rata-rata phi/sd). Varian window: rata-rata window episode."""
    fit, held, Xf, Xh = s2_data(df, None, refs_ext, [q for q in people if q != p], [p])
    v = prm["variant"]
    inp, unit = v.split("|")
    names = INPUTS[inp]
    cols = [D_NAMES.index(n) for n in names]
    X, ids = Xh[:, cols], held.unit_id.to_numpy()
    vals = pd.DataFrame(X, columns=names).groupby(ids).mean()
    if unit == "episode":
        T = ep_table(X, ids, names)
        X = T.to_numpy(float)
    phi, errs = 0.0, []
    for cfg, k in zip(T2, T2_KEYS):
        m, A, _, _ = s2_train(fit, Xf, v, cfg)
        sv, err = tree_shap(m, cfg["model"], A, X)
        errs.append(err)
        phi = phi + sv / prm["sd"][k] / len(T2)
    if unit == "window":
        out = pd.DataFrame(phi, columns=names).groupby(ids).mean()
    else:
        n = len(names)
        out = pd.DataFrame(phi[:, :n] + phi[:, n:], index=T.index, columns=names)
    return out.reindex(columns=D_NAMES, fill_value=0.0), vals.reindex(columns=D_NAMES), max(errs)


def shap_summary(phi, part, pos):
    """Porsi |SHAP| dan konsistensi arah per peserta: beda rata-rata phi (kelas positif - negatif)."""
    share = phi.abs().div(phi.abs().sum(axis=1).replace(0, np.nan), axis=0).mean()
    d = {}
    for p in sorted(part.unique()):
        m = part == p
        if pos[m].nunique() == 2:
            d[p] = phi[m & pos].mean() - phi[m & ~pos].mean()
    D = pd.DataFrame(d)
    overall = phi[pos].mean() - phi[~pos].mean()
    same = D.apply(lambda c: np.sign(c) == np.sign(overall)).sum(axis=1)
    return pd.DataFrame(dict(share=share, contrast=overall, same_direction=same, n_participants=D.shape[1])
                        ).sort_values("share", ascending=False)


def groups(tab):
    g = tab.share.groupby([GROUP[n.split(":")[1]] for n in tab.index]).sum()
    return {k: float(v) for k, v in g.items()}


def fig_confusion3(e, path):
    import matplotlib.pyplot as plt
    M = pd.crosstab(e.true, e.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    R = M.div(M.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i, j in product(range(3), range(3)):
        ax.text(j, i, f"{M.iloc[i, j]}\n{R.iloc[i, j]:.0%}", ha="center", va="center",
                color="white" if R.iloc[i, j] > 0.55 else PALETTE["text"])
    lab = ["Zero Load", "Non-Overload", "Overload"]
    ax.set_xticks(range(3), lab)
    ax.set_yticks(range(3), lab)
    ax.set(xlabel="Prediksi", ylabel="Label", title="Klasifikasi tiga kelas (outer LOPO)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return M


def fig_bar(tab, title, path):
    import matplotlib.pyplot as plt
    t = tab.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([n.replace("dlt:", "Δ ").replace("lvl:", "") for n in t.index], t.share, color=PALETTE["s1"])
    ax.set(xlabel="Porsi |SHAP| rata-rata", title=title)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Klasifikasi beban kognitif dua tahap, nested LOPO")
    ap.add_argument("--dataset", type=Path, default=DATASET, help="Folder keluaran dataset fusi")
    ap.add_argument("--output", type=Path, default=HERE / "outputs", help="Folder induk hasil eksekusi")
    args = ap.parse_args(argv)
    dataset = args.dataset
    import matplotlib
    matplotlib.use("Agg")
    t0 = datetime.now()
    df, meta, hashes = load_v4(dataset)
    people = sorted(meta.participant_id.unique())
    pool, _ = load_stage1_pool(dataset, df)
    hist, _ = window_history(dataset, pool)
    refs, _ = history_reference(dataset, df, meta)
    everyone = sorted(pool.participant_id.unique())
    z = pool[pool[ZD] & pool.participant_id.isin(people)].copy()
    z["episode_id"], z["unit_id"] = z.zfb_run, z.zcore_seg
    zm = pool[pool.zfb & pool.participant_id.isin(people)].groupby("zfb_run").agg(
        participant_id=("participant_id", "first"), session_id=("session_id", "first"), t=("window_start_dt", "min"))
    zm["start_ms"] = (zm.t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(milliseconds=1)
    refs_ext = pd.concat([refs, history_reference(dataset, df, zm)[0]])

    # Hanya tahap pertama menggunakan perubahan orientasi kepala.
    assert len(people) == 17 and len(everyone) == 22 and set(people) <= set(everyone)
    assert (len(S1_COLS), len(D_NAMES), len(INPUTS["dlt"])) == (22, 19, 10)
    assert [n for n in S1_COLS if "head_" in n] == [f"dlt:{c}" for c in HEAD4]
    assert not any("head_" in n for n in D_NAMES)
    print("Data dan konfigurasi cocok. Mulai tahap 1", flush=True)
    out = new_run_dir(args.output, "run")
    s1, s1_sel = stage1(pool, hist, people)
    s1.to_csv(out / "stage1_window_scores.csv.gz", index=False)
    s1_sel.to_csv(out / "stage1_selection.csv", index=False)
    print("Tahap 1 selesai. Mulai tahap 2", flush=True)
    flags = s1.set_index("window_id").flag_zero

    s2, s2_sel, filt_prob, prm = stage2(df, meta, z, refs_ext, flags, people)
    units = build_units(df, pool, ZD, people)
    e = end_to_end(units, flags, filt_prob, prm, people)
    assert len(e) == 156 and len(s2) == 126 and s1.evaluated.sum() == 1759
    print("Tahap 2 selesai. Mulai bootstrap.", flush=True)

    ev = s1[s1.evaluated]
    m3 = three_class(e.true, e.pred)
    maj = three_class(e.true, ["NonOverload"] * len(e))

    def ci(f, fn):
        return {k: v for k, v in cluster_bootstrap(f, fn, n_boot=N_BOOT).items() if k in ("lo", "hi")}

    metrics = dict(
        three_class=m3, majority=maj,
        ci_three_class={k: ci(e, lambda h, k=k: three_class(h.true, h.pred)[k]) for k in
                        ("macro_f1", "recall_Zero", "recall_NonOverload", "recall_Overload")},
        stage1=dict(auc=safe_auc(ev.y_zero, ev.score), auc_ci=ci(ev, lambda h: safe_auc(h.y_zero, h.score)),
                    recall_zero_window=float(ev.flag_zero[ev.y_zero == 1].mean()),
                    false_zero_window=float(ev.flag_zero[ev.y_zero == 0].mean())),
        stage2={**episode_metrics(s2.y, s2.prob, s2.predicted, s2.participant_id),
                "auc_ci": ci(s2, lambda h: safe_auc(h.y, h.prob))},
        task_routed_zero=int(((e.true != "Zero") & (e.pred == "Zero")).sum()))

    (out / "figures").mkdir()
    s2.to_csv(out / "stage2_episode_predictions.csv", index=False)
    s2_sel.to_csv(out / "stage2_selection.csv", index=False)
    e.to_csv(out / "units_three_class.csv", index=False)
    M = fig_confusion3(e, out / "figures/fig01_confusion.png")
    M.to_csv(out / "confusion.csv")
    save_json(out / "metrics.json", json.loads(json.dumps(metrics, default=float)))
    print(json.dumps(metrics, indent=1, default=float), M, s1_sel.config.value_counts(), s2_sel.variant.value_counts(),
          sep="\n", flush=True)

    r1 = Parallel(n_jobs=-1, verbose=10)(delayed(shap_s1)(pool, hist, everyone, p, c) for p, c in zip(s1_sel.fold, s1_sel.config))
    phi1, x1, sc1 = (pd.concat([r[i] for r in r1]) for i in range(3))
    k = ev.window_id
    re_diff = float(np.abs(sc1.loc[k].to_numpy() - ev.score.to_numpy()).max())
    assert re_diff <= 1e-6, re_diff
    tab1 = shap_summary(phi1.loc[k], pd.Series(ev.participant_id.to_numpy(), index=k),
                        pd.Series(ev.y_zero.to_numpy() == 1, index=k))
    r2 = Parallel(n_jobs=-1, verbose=10)(delayed(shap_s2)(df, refs_ext, people, p, prm[p]) for p in people)
    phi2, x2 = (pd.concat([r[i] for r in r2]) for i in range(2))
    tab2 = shap_summary(phi2, meta.loc[phi2.index, "participant_id"], meta.loc[phi2.index, "y"].eq(1))
    for n, t in (("stage1", tab1), ("stage2", tab2)):
        t.to_csv(out / f"shap_{n}_summary.csv")
    for n, t in (("stage1_phi", phi1), ("stage1_x", x1), ("stage2_phi", phi2), ("stage2_x", x2)):
        t.to_csv(out / f"shap_{n}.csv.gz")
    fig_bar(tab1, "SHAP Tahap 1 · Zero Load vs pengerjaan tugas", out / "figures/fig02_shap_stage1.png")
    fig_bar(tab2, "SHAP Tahap 2 · Overload vs Non-Overload", out / "figures/fig03_shap_stage2.png")
    shap_info = dict(stage1_groups=groups(tab1), stage2_groups=groups(tab2), stage1_additivity=max(r[3] for r in r1),
                     stage2_additivity=max(r[2] for r in r2), stage1_refit_diff=re_diff)
    save_json(out / "manifest.json", json.loads(json.dumps(dict(
        experiment="two_stage_tree_classification", inputs=hashes, variants=VARIANTS,
        stage1_configs=[s1_key(c) for c in R3_TREEC], stage2_configs=T2_KEYS, policies=[S1_POLICY, S2_POLICY],
        seed=SEED, bootstrap=N_BOOT, background=BG_N, zero_fraction=UNIT_ZERO_FRACTION,
        stage1_head_features=[f"dlt:{c}" for c in HEAD4], excluded_stage2_predictors=HEAD4,
        stage1_columns=S1_COLS, stage2_columns=INPUTS,
        outer_folds=len(people), inner_folds=len(people)-1, extra_stage1=len(everyone)-len(people),
        shap=shap_info,
        code={f: sha256(HERE / f) for f in ("pipeline.py", "common.py")},
        environment=environment_info(), runtime_s=(datetime.now() - t0).total_seconds()), default=str)))
    print(shap_info, tab1.head(10).round(3), tab2.head(10).round(3), out.name, sep="\n")


if __name__ == "__main__":
    main()
