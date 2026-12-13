"""smoke_test.py -- fast end-to-end check of every module (no experiments)."""
import time
import numpy as np

import data as D
import models as Mo
import train_jepa as T
import cascade as C
import baselines as B
import evaluate as E
import pipeline as P
import external_baselines as XB
import routereval as RE


def main():
    t0 = time.time()
    print("== data ==")
    ds = D.make_datasets(D.WorldConfig(), n_train=600, n_val=300, n_test=600, seed=0)
    tr, va, te = ds["train"], ds["val"], ds["test"]
    print(" shapes", {k: v.shape for k, v in tr.items() if hasattr(v, "shape")})
    print(" headroom", D.headroom_stats(tr))
    print(" response sufficiency R2", round(D.response_sufficiency(tr), 3))

    print("== model ==")
    m = Mo.CascadeWorldModel(5, D.D_Q, D.D_R, seed=0)
    print(" params", m.n_params())
    print(" quality", m.quality(te["q"][:4], te["R"][:4, 0]).round(3))
    print(" route", m.route_all(te["q"][:3], D.LADDER).round(3))

    print("== stage 1 ==")
    t1 = time.time()
    hist = T.stage1_pretrain(m, tr["q"], tr["R"], D.LADDER, epochs=3, seed=0, verbose=True)
    print(" took", round(time.time() - t1, 2), "s; final", {k: round(v[-1], 4) for k, v in hist.items()})

    print("== stage 1b ==")
    print(" energy", T.fit_energy(m, tr["q"], tr["R"], D.LADDER, steps=150, seed=0))

    print("== stage 2 ==")
    print(" quality head", T.fit_quality_head(m, tr["q"], tr["R"], tr["Q"], D.LADDER, n_labels=120, seed=0))
    print(" route head  ", T.fit_route_head(m, tr["q"], tr["Q"], D.LADDER, n_labels=120, seed=0))
    print(" delta head  ", T.fit_delta_head(m, tr["q"], tr["R"], tr["Q"], D.LADDER, n_labels=120, seed=0))

    print("== baselines ==")
    rr = B.RidgeRouter().fit(tr["q"], tr["Q"])
    mr = B.MLPRouter(D.D_Q, 5, seed=0).fit(tr["q"], tr["Q"], steps=200)

    qrows = T.build_quality_rows(tr["q"], tr["R"], tr["Q"], D.LADDER)
    tqrows = T.build_quality_rows(te["q"], te["R"], te["Q"], D.LADDER)
    rv = B.RidgeVerifier().fit(qrows["q"], qrows["r"], qrows["y"])
    mv = B.MLPVerifier(D.D_Q, D.D_R, seed=0).fit(qrows["q"], qrows["r"], qrows["y"], steps=300)
    rq = B.RidgeRouter().fit(tr["q"], tr["Q"])
    rd = B.RidgeDelta().fit(tr["q"], tr["R"], tr["Q"], D.LADDER)
    md = B.MLPDelta(D.D_Q, D.D_R, 5, seed=0).fit(tr["q"], tr["R"], tr["Q"], D.LADDER, steps=300)
    print(" router spearman q->Q", round(E.spearman(rr.predict(te["q"]).ravel(), te["Q"].ravel()), 3),
          round(E.spearman(mr.predict(te["q"]).ravel(), te["Q"].ravel()), 3))
    print(" verifier spearman", round(E.spearman(rv.predict(tqrows["q"], tqrows["r"]), tqrows["y"]), 3),
          round(E.spearman(mv.predict(tqrows["q"], tqrows["r"]), tqrows["y"]), 3))
    print(" delta val R2", round(md.val_r2, 3), "ridge delta train-only")

    print("== published cascade baselines ==")
    bl = P.fit_baselines(tr, n_queries=120, seed=0, steps=150)
    pol = P.build_policies({"model": m}, bl, seed=0)
    for name in ("frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel",
                 "mot", "unified"):
        p = pol[name]
        if hasattr(p, "bind"):
            p.bind(te)
        res = C.run_cascade(p, te, D.LADDER, lam=D.LAM0)
        s = C.summarize(res, te, lam=D.LAM0)
        assert np.isfinite(s["utility"])
        assert 0.0 <= s["escalation_rate"] <= 1.0
        print(f" {name:18s} U={s['utility']:.3f} esc={s['escalation_rate']:.2f} "
              f"stages={s['stages']:.2f}")

    print("== RouterEval suite ==")
    qh = P.router_qhats(bl, m, te)
    for name, pred in qh.items():
        assert pred.shape == (len(te["q"]), len(D.LADDER)), (name, pred.shape)
        met = RE.router_metrics(pred, te, D.LADDER, D.LAM0)
        assert np.isfinite(met["utility"]) and 0.0 <= met["mu"] <= 1.0
        print(f" {name:22s} U={met['utility']:.3f} mu={met['mu']:.3f} "
              f"Vr={met['Vr']:.3f} Ep={met['Ep']:.3f}")
    print(" hybridllm", {k: round(v, 3) for k, v in
                        P.tune_hybridllm(bl["hybridllm"], va, te, D.LAM0).items()
                        if isinstance(v, (int, float))})

    print("== cascade ==")
    pol = C.DeltaPolicy(fn=lambda q, r, cur, nxt: m.delta(q, r, nxt),
                        energy_fn=lambda q, r, cur, nxt: m.energy(q, r, nxt), beta=0.02)
    res = C.run_cascade(pol, te, D.LADDER, lam=D.LAM0)
    print(" summary", {k: round(v, 4) for k, v in C.summarize(res, te, lam=D.LAM0).items()})
    res0 = C.run_cascade(C.AlwaysStop(), te, D.LADDER, lam=D.LAM0)
    print(" always-small", {k: round(v, 4) for k, v in C.summarize(res0, te, lam=D.LAM0).items()})
    orc = C.run_cascade(C.OracleCascade(te["Q"]), te, D.LADDER, lam=D.LAM0)
    print(" oracle-cascade", {k: round(v, 4) for k, v in C.summarize(orc, te, lam=D.LAM0).items()})

    print("== verifier AUROC ==")
    gain = te["Q"][:, D.LADDER[1]] - te["Q"][:, D.LADDER[0]]
    y = (gain > 0.05).astype(int)
    print(" label rate", y.mean())
    print(" oracle AUROC", round(E.auroc(y, gain), 3))
    print(" jepa-delta AUROC", round(E.auroc(y, m.delta(te["q"], te["R"][:, 0], D.LADDER[1])), 3))
    print(" jepa-q     AUROC", round(E.auroc(y, -m.quality(te["q"], te["R"][:, 0])), 3))
    print(" done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
