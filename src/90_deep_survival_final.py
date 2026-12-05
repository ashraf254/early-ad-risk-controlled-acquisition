"""
Experiment 90: one missing-modality-robust deep survival model for every acquisition stage, against
the stage-specific classical baselines of Exp 89, and TabPFN for 3-year conversion.

Model (SurvFormer): feature-tokenising transformer for tabular data. Each feature f gives a token
x_f * w_f + b_f when observed and a learned "missing" token when not (imputation-free). A [CLS] token
feeds a discrete-time hazard head (logistic hazard on bins 0-0.5-1-1.5-2-2.5-3-4-5-6-8-inf years;
likelihood of Gensheimer and Narasimhan). Early stopping on a 10% inner split (patience 10). Final version: half of each batch uses stage-structured masking (a stage is drawn uniformly and all later
groups are hidden, mirroring the acquisition order); the other half uses modality dropout: per participant the
cognitive, MRI and biomarker groups are hidden with probabilities 0.15, 0.30 and 0.50, so that ONE
trained network serves every stage (T0 ... T3) by hiding the groups not yet acquired. Ensemble of
3 seeds; the spread across members is kept as an uncertainty signal for Exp 91.

Designs and populations as in Exp 89 (A: ADNI 5-fold CV, B: ADNI1+GO/2 -> ADNI3, C: ADNI -> NACC).
Saves stage-wise risks and member spread for every participant (local file) for Exp 91.

Usage: python 90_deep_survival.py [quick]
"""
import sys, time, warnings, glob
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp90_deep_survival_final")
PROC = ROOT / "data/processed"
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
SEED, SEEDS, EPOCHS, BOOT = 90, (2 if QUICK else 5), (30 if QUICK else 80), (100 if QUICK else 500)
BATCH, PATIENCE = 256, 10
EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, np.inf])
TIMES = [2.0, 3.0, 5.0]
torch.set_num_threads(4)
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score

XA = pd.read_csv(PROC / "adni_features_exp89.csv"); XN = pd.read_csv(PROC / "nacc_features_exp89.csv")
META = {"RID", "NACCID", "T_YEARS", "EVENT", "EVENT_AD", "BL_DX", "PHASE"}
DEMO = ["age", "female", "educ", "e4"]
COG = ["mmse", "moca", "cdrsb", "faq", "lm_imm", "lm_del", "trailsb", "animals", "mci"]
BIO = ["adas13", "centiloid", "csf_ptau_ab42", "plasma_ptau217"]
MRI = [c for c in XA.columns if c not in META and c not in DEMO + COG + BIO and c in XN.columns]
FEATS = DEMO + COG + MRI + BIO
GROUP = {**{c: "demo" for c in DEMO}, **{c: "cog" for c in COG}, **{c: "mri" for c in MRI}, **{c: "bio" for c in BIO}}
STAGES = {"T0_demo_apoe": {"demo"}, "T1_cognition": {"demo", "cog"}, "T2_mri": {"demo", "cog", "mri"},
          "T3_biomarkers": {"demo", "cog", "mri", "bio"}}
NOCRIT = {"cdrsb", "faq"}
log(f"ADNI {len(XA)}, NACC {len(XN)}; features {len(FEATS)} (MRI {len(MRI)})")
assert XA.age.notna().mean() > 0.9, "age missing in ADNI features: rerun Exp 89 with the fixed script first"


# ---------------------------------------------------------------- model
class SurvFormer(nn.Module):
    def __init__(self, F, K, d=32, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(F, d) * 0.1); self.b = nn.Parameter(torch.zeros(F, d))
        self.miss = nn.Parameter(torch.randn(F, d) * 0.1); self.fid = nn.Parameter(torch.randn(F, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))

    def forward(self, x, m):
        tok = x[..., None] * self.w + self.b
        tok = torch.where(m[..., None], tok, self.miss.expand_as(tok)) + self.fid
        h = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), tok], 1))
        return self.head(h[:, 0])


def nll(logits, kbin, ev):
    """discrete-time logistic hazard likelihood"""
    K = logits.shape[1]; j = torch.arange(K)[None, :]
    lh, ls = torch.nn.functional.logsigmoid(logits), torch.nn.functional.logsigmoid(-logits)
    surv = (ls * (j < kbin[:, None])).sum(1)
    return -(surv + ev * (lh * (j == kbin[:, None])).sum(1)).mean()


def to_bins(t):
    return np.clip(np.searchsorted(EDGES, t, side="right") - 1, 0, len(EDGES) - 2)


GID = np.array([["demo", "cog", "mri", "bio"].index(GROUP[c]) for c in FEATS])
PDROP = np.array([0.0, 0.15, 0.30, 0.50])


class Ens:
    def __init__(self, X, t, e, seeds=SEEDS):
        self.seen = (~np.isnan(X)).any(0)            # features never observed in training are treated as missing at test time
        self.mu = np.where(self.seen, np.nanmean(np.where(self.seen, X, 0.0), 0), 0.0)
        self.sd = np.where(self.seen, np.nanstd(np.where(self.seen, X, 0.0), 0), 1.0) + 1e-6
        Z, M = self._z(X); kb, ev = to_bins(t), e.astype(np.float32)
        n = len(Z); self.nets = []
        for s in range(seeds):
            torch.manual_seed(SEED + s); rs = np.random.default_rng(SEED + s)
            net = SurvFormer(len(FEATS), len(EDGES) - 1); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
            va = rs.random(n) < 0.1; tr = np.where(~va)[0]; best, state = np.inf, None
            Zt, Mt, kbt, evt = map(torch.tensor, (Z, M, kb, ev))
            for ep in range(EPOCHS):
                net.train(); rs.shuffle(tr)
                for i in range(0, len(tr), BATCH):
                    b = tr[i:i + BATCH]
                    drop = rs.random((len(b), 4)) < PDROP          # modality dropout per participant
                    st = rs.random(len(b)) < 0.5                  # half of each batch: stage-structured masking
                    lvl = rs.integers(0, 4, len(b))               # acquired up to stage lvl (0 demo ... 3 biomarkers)
                    drop[st] = np.arange(4)[None, :] > lvl[st, None]
                    mb = Mt[b] & torch.tensor(~drop[:, GID])
                    loss = nll(net(Zt[b], mb), kbt[b], evt[b]); opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = nll(net(Zt[va], Mt[va]), kbt[va], evt[va]).item() if va.any() else -ep
                if vl < best:
                    best, state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= PATIENCE:
                        break
            net.load_state_dict(state); net.eval(); self.nets.append(net)

    def _z(self, X):
        M = ~np.isnan(X) & self.seen[None, :]; Z = np.where(M, (X - self.mu) / self.sd, 0.0)
        return Z.astype(np.float32), M

    def surv(self, X, groups, drop_feats=()):
        """survival at bin edges per member, hiding groups not acquired; returns (members, n, K)"""
        Z, M = self._z(X)
        keep = np.array([GROUP[c] in groups and c not in drop_feats for c in FEATS])
        M = M & keep[None, :]
        out = []
        with torch.no_grad():
            for net in self.nets:
                h = torch.sigmoid(net(torch.tensor(Z), torch.tensor(M))).numpy()
                out.append(np.cumprod(1 - h, 1))
        return np.stack(out)


def s_at(S, t):
    """survival at time t from bin-edge survival (step function on right edges)"""
    k = np.searchsorted(EDGES[1:], t, side="right") - 1
    return np.ones(S.shape[:-1]) if k < 0 else S[..., min(k, S.shape[-1] - 1)]


def metrics(ytr, yte, S):
    Sm = S.mean(0); risk = 1 - s_at(Sm, 5.0)
    r = dict(harrell_c=concordance_index_censored(yte["e"], yte["t"], risk)[0])
    tau = min(5.0, yte["t"].max() - 1e-3, ytr["t"].max() - 1e-3)
    r["uno_c"] = concordance_index_ipcw(ytr, yte, risk, tau=tau)[0]
    for tt in TIMES:
        try:
            r[f"auc_{int(tt)}y"] = cumulative_dynamic_auc(ytr, yte, 1 - s_at(Sm, tt), [tt])[0][0]
        except Exception:
            r[f"auc_{int(tt)}y"] = np.nan
    try:
        grid = np.linspace(0.5, min(5.0, yte["t"].max() - 0.01, ytr["t"].max() - 0.01), 20)
        r["ibs"] = integrated_brier_score(ytr, yte, np.stack([s_at(Sm, g) for g in grid], 1), grid)
    except Exception:
        r["ibs"] = np.nan
    return r, risk


def label3(t, e):
    return np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1))


def bin_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    cal = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                cal_slope=cal.coef_[0][0], cal_intercept=cal.intercept_[0])


def boot(fun, n, B=BOOT):
    rs = np.random.default_rng(SEED); v = []
    for _ in range(B):
        i = rs.integers(0, n, n)
        try:
            v.append(fun(i))
        except Exception:
            pass
    return np.nanpercentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)


try:
    from tabpfn import TabPFNClassifier
    HAS_PFN = True
except Exception as ex:
    log(f"TabPFN not available ({type(ex).__name__}); skipped"); HAS_PFN = False


_CACHE = {}


def evaluate(Xtr, ttr, etr, Xte, tte, ete, design, test, pop, rows, preds, ids, ci=False, stages=STAGES, cache_key=None):
    if cache_key is not None and cache_key in _CACHE:
        ens = _CACHE[cache_key]
    else:
        ens = Ens(Xtr[FEATS].to_numpy(float), ttr, etr)
        if cache_key is not None:
            _CACHE[cache_key] = ens
    ytr = Surv.from_arrays(etr.astype(bool), ttr, "e", "t"); yte = Surv.from_arrays(ete.astype(bool), tte, "e", "t")
    l3 = label3(tte, ete); m3 = l3 >= 0
    for st, groups in stages.items():
        for variant, dropf in [("", ()), ("_noCDRFAQ", NOCRIT)]:
            if variant and "cog" not in groups:
                continue
            S = ens.surv(Xte[FEATS].to_numpy(float), groups, dropf)
            r, risk = metrics(ytr, yte, S)
            row = dict(design=design, test=test, pop=pop, tier=st + variant, model="SurvFormer", n_test=len(tte), events_test=int(ete.sum()), **r)
            if ci:
                row["harrell_c_lo"], row["harrell_c_hi"] = boot(lambda i: concordance_index_censored(yte["e"][i], yte["t"][i], risk[i])[0], len(risk))
            p3 = 1 - s_at(S.mean(0), 3.0)
            if m3.sum() > 20 and len(np.unique(l3[m3])) == 2:
                row.update({f"conv3y_{k}": v for k, v in bin_metrics(l3[m3], p3[m3]).items()})
                if ci:
                    row["conv3y_auroc_lo"], row["conv3y_auroc_hi"] = boot(lambda i: roc_auc_score(l3[m3][i], p3[m3][i]), int(m3.sum()))
            rows.append(row)
            if not variant:
                sp = (1 - np.stack([s_at(S[k], 3.0) for k in range(len(S))])).std(0)
                preds.append(pd.DataFrame(dict(id=ids, design=design, test=test, pop=pop, stage=st, risk3y=p3, risk5y=1 - s_at(S.mean(0), 5.0),
                                               member_sd3y=sp, T_YEARS=tte, EVENT=ete)))
    if HAS_PFN:
        ltr = label3(ttr, etr); mtr = ltr >= 0
        for st, groups in stages.items():
            cols = [c for c in FEATS if GROUP[c] in groups]
            try:
                clf = TabPFNClassifier(device="cpu", random_state=SEED).fit(Xtr[cols].to_numpy(float)[mtr], ltr[mtr])
                p = clf.predict_proba(Xte[cols].to_numpy(float)[m3])[:, 1]
                row = dict(design=design, test=test, pop=pop, tier=st, model="TabPFN", n_test=int(m3.sum()), events_test=int(l3[m3].sum()),
                           **{f"conv3y_{k}": v for k, v in bin_metrics(l3[m3], p).items()})
                if ci:
                    row["conv3y_auroc_lo"], row["conv3y_auroc_hi"] = boot(lambda i: roc_auc_score(l3[m3][i], p[i]), int(m3.sum()))
                rows.append(row)
            except Exception as ex:
                log(f"    TabPFN {st} failed: {type(ex).__name__} {str(ex)[:120]}"); break


rows, preds = [], []
POPS = {"ALL": lambda d: np.ones(len(d), bool), "MCI": lambda d: (d.BL_DX == 2).to_numpy()}
log("\n=== A. ADNI 5-fold CV ===")
for pop, f in POPS.items():
    m = f(XA); X = XA[m].reset_index(drop=True); t = X.T_YEARS.to_numpy(); e = X.EVENT.to_numpy()
    fr = []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, e)):
        evaluate(X.iloc[tr], t[tr], e[tr], X.iloc[te], t[te], e[te], "A_cv", "ADNI", pop, fr, preds, X.RID.to_numpy()[te])
        log(f"  {pop} fold {k + 1} ({time.time() - T0:.0f}s)")
    d = pd.DataFrame(fr); g = d.groupby(["design", "test", "pop", "tier", "model"])
    agg = g.mean(numeric_only=True).join(g.std(numeric_only=True)[["harrell_c"]].rename(columns={"harrell_c": "harrell_c_std"}))
    rows += agg.reset_index().to_dict("records")
pd.DataFrame(rows).to_csv(OUT / "deep_metrics_partial.csv", index=False)
log("\n=== B. Temporal ADNI1+GO/2 -> ADNI3 ===")
for pop, f in POPS.items():
    m = f(XA); tr = m & XA.PHASE.isin(["ADNI1", "ADNIGO2"]).to_numpy(); te = m & (XA.PHASE == "ADNI3").to_numpy()
    evaluate(XA[tr], XA.T_YEARS[tr].to_numpy(), XA.EVENT[tr].to_numpy(), XA[te], XA.T_YEARS[te].to_numpy(), XA.EVENT[te].to_numpy(),
             "B_temporal", "ADNI3", pop, rows, preds, XA.RID[te].to_numpy(), ci=True)
    log(f"  {pop} done ({time.time() - T0:.0f}s)")
pd.DataFrame(rows).to_csv(OUT / "deep_metrics_partial.csv", index=False)
log("\n=== C. External ADNI -> NACC ===")
ext_stages = {k: v for k, v in STAGES.items() if k != "T3_biomarkers"}
for pop, f in POPS.items():
    ma, mn = f(XA), f(XN)
    for outcome, nm in [("EVENT", "NACC"), ("EVENT_AD", "NACC_ADdementia")]:
        evaluate(XA[ma], XA.T_YEARS[ma].to_numpy(), XA.EVENT[ma].to_numpy(), XN[mn], XN.T_YEARS[mn].to_numpy(), XN[outcome][mn].to_numpy(),
                 "C_external", nm, pop, rows, preds, XN.NACCID[mn].to_numpy(), ci=True, stages=ext_stages, cache_key=("ext", pop))
    log(f"  {pop} done ({time.time() - T0:.0f}s)")

res = pd.DataFrame(rows); res.to_csv(OUT / "deep_metrics.csv", index=False)
pd.concat(preds).to_csv(PROC / "exp90_stage_predictions_final.csv", index=False)     # patient-level: stays on this computer
# side-by-side with the classical baselines of the latest Exp 89 run
b89 = sorted(glob.glob(str(ROOT / "results/exp89_harmonized_baselines/run_*/baseline_metrics.csv")))
if b89:
    b = pd.read_csv(b89[-1]); b = b[b.task == "survival"]
    b["tier"] = b.tier.replace({"T1_noCDRFAQ": "T1_cognition_noCDRFAQ", "T2_noCDRFAQ": "T2_mri_noCDRFAQ"})
    best = b.loc[b.groupby(["design", "test", "pop", "tier"]).harrell_c.idxmax(), ["design", "test", "pop", "tier", "model", "harrell_c", "auc_3y", "ibs"]]
    cmp = res[res.model == "SurvFormer"][["design", "test", "pop", "tier", "harrell_c", "harrell_c_lo", "harrell_c_hi", "auc_3y", "ibs"]].merge(
        best, on=["design", "test", "pop", "tier"], how="left", suffixes=("", "_best89"))
    cmp.to_csv(OUT / "compare_with_exp89.csv", index=False)
    log("\n=== SurvFormer (one model, stages by masking) vs best stage-specific classical model (Exp 89) ===")
    log(cmp.round(3).to_string(index=False))
show = ["design", "test", "pop", "tier", "model", "n_test", "events_test", "harrell_c", "harrell_c_lo", "harrell_c_hi", "uno_c", "auc_3y", "auc_5y",
        "ibs", "conv3y_auroc", "conv3y_auroc_lo", "conv3y_auroc_hi", "conv3y_cal_slope"]
log("\n=== RESULTS ===")
log(res[[c for c in show if c in res]].round(3).to_string(index=False))
log(f"\nEXPERIMENT 90 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")
