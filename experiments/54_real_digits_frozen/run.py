"""Exp 54: exp 49 rerun, clipped-logit donors frozen, new seeds, dense donor ridge baselines. See PROTOCOL.md."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP09 = HERE.parent / "09_donor_compiler"
sys.path.insert(0, str(EXP09))
from compiler import candidates, solve, predict  # noqa: E402
from benchmark import kernel_fit  # noqa: E402
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
torch.set_num_threads(2)

SEEDS = (10, 11, 12, 13, 14)
SUPPORTS = (32, 64)
FAMILIES = ("set2", "set3", "weighted3", "gated")
TASKS = 12
NDON = 12
SPECS = candidates(NDON)
RESPONSE = "logit"  # frozen method (PROTOCOL.md)
SUFFIX = ""


def scalars(X):
    img = X.reshape(-1, 8, 8)
    tot = img.sum((1, 2)) + 1e-9
    top = img[:, :4].sum((1, 2)) / tot
    asym = (img[:, :, :4].sum((1, 2)) - img[:, :, 4:].sum((1, 2))) / tot
    return np.stack([top, asym], 1)


class Bank(nn.Module):
    def __init__(self, m=NDON, d=64, w=128):
        super().__init__()
        def p(*s, fan):
            return nn.Parameter(torch.empty(*s).uniform_(-fan ** -0.5, fan ** -0.5))
        self.W = nn.ParameterList([p(m, d, w, fan=d), p(m, w, w, fan=w), p(m, w, 1, fan=w)])
        self.B = nn.ParameterList([p(m, 1, w, fan=d), p(m, 1, w, fan=w), p(m, 1, 1, fan=w)])

    def forward(self, x):  # x [n,d] -> [n,m] raw outputs
        h = x.unsqueeze(0).expand(len(self.W[0]), -1, -1)
        for i in range(2):
            h = F.gelu(torch.bmm(h, self.W[i]) + self.B[i])
        return (torch.bmm(h, self.W[2]) + self.B[2]).squeeze(-1).T


def responses(bank, X):
    with torch.inference_mode():
        out = bank(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
    if RESPONSE == "prob":
        out[:, :10] = 1 / (1 + np.exp(-out[:, :10]))
    else:
        out[:, :10] = np.clip(out[:, :10], -12, 12)
    return out


def train_bank(bank, X, labels, svals):
    x = torch.tensor(X, dtype=torch.float32)
    yc = torch.tensor(np.eye(10)[labels], dtype=torch.float32)
    ys = torch.tensor(svals, dtype=torch.float32)
    opt = torch.optim.AdamW(bank.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(600):
        opt.zero_grad(set_to_none=True)
        out = bank(x)
        loss = F.binary_cross_entropy_with_logits(out[:, :10], yc) * 10 / 12 + \
            F.mse_loss(out[:, 10:], ys) * 2 / 12
        loss.backward()
        opt.step()
    return bank.eval()


def support_mlp(xs, ys, xq, tseed):
    torch.manual_seed(tseed)
    m, s = ys.mean(), max(ys.std(), 1e-8)
    net = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor((ys - m) / s, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(net(x).squeeze(1), y).backward()
        opt.step()
    with torch.inference_mode():
        return m + s * net(torch.tensor(xq, dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)


def nmse(y, p):
    return float(np.mean((y - p) ** 2) / y.var())


def make_target(family, rng, labels, s_std):
    if family == "gated":
        S = tuple(sorted(rng.choice(10, 2, replace=False).tolist()))
        k = int(rng.integers(2))
        sg = lambda lo, hi: rng.uniform(lo, hi) * rng.choice([-1, 1])
        a, b, c = sg(0.3, 0.8), sg(0.3, 0.8), sg(0.7, 1.35)
        I = np.isin(labels, S).astype(float)
        return a * I + b * s_std[:, k] + c * I * s_std[:, k], S + (10 + k,)
    size = 2 if family == "set2" else 3
    S = tuple(sorted(rng.choice(10, size, replace=False).tolist()))
    if family.startswith("set"):
        return np.isin(labels, S).astype(float), S
    w = {d: rng.uniform(0.5, 1.5) * rng.choice([-1, 1]) for d in S}
    return np.array([w.get(int(l), 0.0) for l in labels]), S


def run_seed(seed, X, labels):
    src, tgt = train_test_split(np.arange(len(X)), test_size=0.5, stratify=labels, random_state=seed)
    S_all = scalars(X)
    smean, sstd = S_all[src].mean(0), S_all[src].std(0)
    s_std = (S_all - smean) / sstd
    torch.manual_seed(1000 + seed)
    trained = Bank()
    random_bank = Bank()
    random_bank.load_state_dict(trained.state_dict())
    random_bank.eval()
    t0 = time.perf_counter()
    train_bank(trained, X[src], labels[src], s_std[src])
    perm = np.random.default_rng(7000 + seed).permutation(64)
    torch.manual_seed(2000 + seed)
    unrelated = train_bank(Bank(), X[src][:, perm], labels[src], s_std[src])
    fit_s = time.perf_counter() - t0
    Z = {"trained": responses(trained, X), "random": responses(random_bank, X),
         "unrelated": responses(unrelated, X),
         "exact": np.concatenate([np.eye(10)[labels], s_std], 1)}
    # donor diagnostics on target pool
    diag = {"seed": seed, "bank_fit_s": fit_s}
    for name in ("trained", "unrelated", "random"):
        z = Z[name][tgt]
        aucs = [roc_auc_score(labels[tgt] == d, z[:, d]) for d in range(10)]
        nm = [nmse(s_std[tgt, k], z[:, 10 + k]) for k in range(2)]
        diag[name] = {"median_auc_digits": float(np.median(aucs)), "nmse_top": nm[0], "nmse_asym": nm[1]}
    rows = []
    for fi, family in enumerate(FAMILIES):
        for ti in range(TASKS):
            rng = np.random.default_rng([seed, fi, ti])
            y_all, group = make_target(family, rng, labels, s_std)
            redraws = 0
            while True:
                sup = rng.permutation(tgt)[:64]
                if all(np.var(y_all[sup[:n]]) > 0 for n in SUPPORTS):
                    break
                redraws += 1
            q = np.setdiff1d(tgt, sup)
            yq = y_all[q]
            for n in SUPPORTS:
                s = sup[:n]
                ys = y_all[s]
                base = dict(seed=seed, family=family, task=ti, support=n, group="-".join(map(str, group)),
                            redraws=redraws)

                def add(method, pred, sel=None):
                    rows.append({**base, "method": method, "nmse": nmse(yq, pred),
                                 "selected": "" if sel is None else "-".join(map(str, sel)),
                                 "exact_group": "" if sel is None else int(tuple(sel) == tuple(group))})
                for name, z in Z.items():
                    sol = solve(z[s], ys, SPECS)
                    add(f"{name}_compiler", predict(z[q], sol), sol[0])
                r = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[s], ys)
                add("pixel_ridge", r.predict(X[q]))
                if family in ("set2", "set3"):
                    if min(ys.sum(), n - ys.sum()) >= 2:
                        lg = LogisticRegression(C=1.0, max_iter=2000).fit(X[s], ys.astype(int))
                        add("pixel_logistic", lg.predict_proba(X[q])[:, 1])
                    else:
                        add("pixel_logistic", np.full(len(q), ys.mean()))
                fn = kernel_fit(X[s].astype(np.float64), ys, "rbf")
                add("pixel_rbf", fn(X[q].astype(np.float64)))
                zt = Z["trained"]
                dr = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(zt[s], ys)
                add("donor_ridge", dr.predict(zt[q]))
                xz = np.concatenate([X, zt], 1)
                pr = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(xz[s], ys)
                add("pixel_donor_ridge", pr.predict(xz[q]))
                add("support_mlp", support_mlp(X[s], ys, X[q], seed * 100000 + fi * 1000 + ti * 10 + n))
    return rows, diag


def main():
    d = load_digits()
    X, labels = (d.data / 16.0).astype(np.float64), d.target
    all_rows, diags = [], []
    for seed in SEEDS:
        t = time.perf_counter()
        rows, diag = run_seed(seed, X, labels)
        all_rows += rows
        diags.append(diag)
        print(f"seed {seed} done in {time.perf_counter() - t:.1f}s; donor diag {json.dumps(diag)}", flush=True)
    with open(HERE / f"results{SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    (HERE / f"donor_diagnostics{SUFFIX}.json").write_text(json.dumps(diags, indent=2) + "\n")
    print("rows", len(all_rows))


if __name__ == "__main__":
    main()
