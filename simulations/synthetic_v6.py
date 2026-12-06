"""Synthetic validity and efficiency study (Supplementary Tables S7-S8). No participant data.
Three-stage policy; true risks computed in 2,000,000 simulated patients; 1,000 calibration samples per cell.
Usage: python synthetic_v6.py  -> synthetic_v6.csv, sample_complexity.csv"""
import math
import numpy as np, pandas as pd
from scipy.stats import binom

G = np.round(np.arange(0, 0.601, 0.02), 3); NG = len(G); TAU, ALPHA, COST = 0.3, 0.05, (0.1, 1.0, 5.0)
sig = lambda x: 1 / (1 + np.exp(-x))


def make(n, rs, sc):
    sd1, sd2, b1, base = sc; u = rs.standard_normal(n)
    s1 = u + rs.standard_normal(n) * sd1 + b1 * np.maximum(u, 0); s2 = u + rs.standard_normal(n) * sd2
    f = lambda x, v: sig(base + 1.6 * x / np.sqrt(1 + v ** 2)); return [f(s1, sd1), f(s2, sd2), f(u, 0)]


def kidx(a):
    return np.searchsorted(G, a, side="left") - 1


def tables(r):
    r1, r2, r3 = r; D1, D2, D3 = r1 >= TAU, r2 >= TAU, r3 >= TAU; k1, k2 = kidx(np.abs(r1 - TAU)), kidx(np.abs(r2 - TAU)); n = len(r1)
    def grid(x1, x2):
        A = np.zeros(NG + 1); np.add.at(A, k1 + 1, x1); s1 = np.cumsum(A[::-1])[::-1][1:NG + 1]
        B = np.zeros((NG + 1, NG + 1)); np.add.at(B, (k1 + 1, k2 + 1), x2); Cr = np.cumsum(B, 0); Cc = np.cumsum(Cr[:, ::-1], 1)[:, ::-1]
        return s1[:, None] + Cc[0:NG, 1:NG + 1]
    one, z = np.ones(n), np.zeros(n)
    st1, st2 = grid(one, z), grid(z, one)
    return dict(n=n, npos=int(D3.sum()), dis=grid((D1 != D3) * 1., (D2 != D3) * 1.), under=grid((~D1 & D3) * 1., (~D2 & D3) * 1.),
                cost=(COST[0] * n + COST[1] * (n - st1) + COST[2] * (n - st1 - st2)) / (sum(COST) * n))


pv = lambda k, n, a: binom.cdf(k, n, a) if n > 0 else 1.0


def front(To, au):
    r = To["dis"].ravel() / To["n"]; c = To["cost"].ravel()
    if au is not None:
        r = np.maximum(r / ALPHA, (To["under"].ravel() / max(To["npos"], 1)) / au)
    o = np.lexsort((c, r)); best, f = np.inf, []
    for i in o:
        if c[i] < best - 1e-12:
            f.append(i); best = c[i]
    return f


def test(f, Tt, au, delta):
    ch = None
    for i in f:
        j1, j2 = divmod(i, NG); p = pv(Tt["dis"][j1, j2], Tt["n"], ALPHA)
        if au is not None:
            p = max(p, pv(Tt["under"][j1, j2], Tt["npos"], au))
        if p <= delta:
            ch = i
        else:
            break
    return (NG - 1, NG - 1) if ch is None else divmod(ch, NG)


def diag(T, delta):
    jj = NG - 1
    for j in range(NG - 1, -1, -1):
        if pv(T["dis"][j, j], T["n"], ALPHA) <= delta:
            jj = j
        else:
            break
    return jj, jj


SC = {"A: errors spread": (0.9, 0.5, 0.0, -1.0), "B: under-triage concentrated": (0.9, 0.5, -0.8, -1.6)}
rows = []
for sname, sc in SC.items():
    rs = np.random.default_rng(7); Pop = tables(make(2_000_000, rs, sc)); N = Pop["n"]
    Rt, Ut, Ct = Pop["dis"] / N, Pop["under"] / Pop["npos"], Pop["cost"]
    for n in (100, 200, 500, 1000):
        for delta in (0.10, 0.05):
            res = {}
            for rep in range(1000):
                r = make(n, rs, sc); h = n // 2; T = tables(r); Ta = tables([x[:h] for x in r]); Tb = tables([x[h:] for x in r]); Ttr = tables(make(2 * n, rs, sc))
                out = {"pareto": test(front(Ta, None), Tb, None, delta), "joint_path": diag(T, delta), "train_ordered": test(front(Ttr, None), T, None, delta)}
                for au in (0.02, 0.05, 0.10):
                    out[f"pareto_asym_{au:g}"] = test(front(Ta, au), Tb, au, delta); out[f"train_ordered_asym_{au:g}"] = test(front(Ttr, au), T, au, delta)
                for k, (j1, j2) in out.items():
                    res.setdefault(k, []).append((Rt[j1, j2], Ut[j1, j2], Ct[j1, j2]))
            for k, v in res.items():
                v = np.array(v); au = float(k.rsplit("_", 1)[1]) if "asym" in k else None
                rows.append(dict(scenario=sname, n_cal=n, delta=delta, method=k, viol_overall=(v[:, 0] > ALPHA).mean(),
                                 viol_any=((v[:, 0] > ALPHA) | ((v[:, 1] > au) if au else False)).mean(),
                                 viol_under=(v[:, 1] > au).mean() if au else np.nan, true_dis=v[:, 0].mean(), true_under=v[:, 1].mean(), rel_cost=v[:, 2].mean()))
pd.DataFrame(rows).to_csv("synthetic_v6.csv", index=False)
pd.DataFrame([dict(alpha=a, delta=d, n_min=math.ceil(math.log(d) / math.log(1 - a))) for a in (0.01, 0.02, 0.05, 0.10) for d in (0.10, 0.05, 0.01)]).to_csv("sample_complexity.csv", index=False)
