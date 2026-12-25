"""wsl_b.py - Phase 3 WSL B wave (noisy labels, PU, partial labels) on Crop36, first-pass check (S).

    python p3/wsl_b.py --model jocor   # coteaching_plus jocor gce sce forward | upu elkan_noto | proden cavl
Same label derivations, network, budget and references as wsl.py (seed 777 derivation):
- Noisy labels: 40 % symmetric noise; metric clean test top-1; reference plain cross entropy on the noisy labels.
- PU: positive = most frequent class, half of its crops labelled; metric test F1 of the positive class; reference
  the biased PN classifier (unlabelled treated as negative).
- Partial labels: candidate set {true + 2 random}; metric test top-1; reference the classifier-consistent loss.
Pass: training loss decreased and metric above the reference. Compact Workshop implementations; see NOTES.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import common, finish, loss_decreased, make_run, seed  # noqa: E402
from semisl import ClsNet, acc_of, weak_img  # noqa: E402
from wsl import batch_idx  # noqa: E402

NOTES = {
    "coteaching_plus": "Co-teaching+ (Yu et al. 2019): two networks; plain co-teaching for the first 10 % of steps, "
                       "then small-loss exchange only among samples on which the two predictions disagree "
                       "(forget rate 0.4 linearly reached in 10 % of steps)",
    "jocor": "JoCoR (Wei et al. 2020): joint loss (1 - 0.85)(CE1 + CE2) + 0.85 symmetric KL between the two networks, "
             "both networks updated on the same small-loss samples (forget rate 0.4)",
    "gce": "Generalized Cross Entropy (Zhang & Sabuncu 2018): L_q = (1 - p_y^q) / q, q = 0.7",
    "sce": "Symmetric Cross Entropy (Wang et al. 2019): 0.1 CE + 1.0 reverse CE (log 0 clipped to -4)",
    "forward": "Forward loss correction (Patrini et al. 2017): T estimated from the cross-entropy reference network "
               "(per class the crop at the 97th percentile of p_i, T_i = p(x*)), then CE on log(softmax(z) T)",
    "upu": "uPU (du Plessis et al. 2015): unbiased PU risk with sigmoid loss, no non-negative correction",
    "elkan_noto": "Elkan & Noto (2008): classifier g labelled-vs-unlabelled (BCE), c = mean g on 10 % held-out "
                  "labelled positives, positive if g(x) / c > 0.5",
    "proden": "PRODEN (Lv et al. 2020): progressive identification, weights = normalised predicted probabilities "
              "restricted to the candidate set, updated every step, loss -sum w log p",
    "cavl": "CAVL (Zhang et al. 2022): class activation value |z_j - 1| z_j over the candidates picks the label "
            "(after 5 % warm-up with uniform candidate weights), cross entropy on it",
}
NOISY = ("coteaching_plus", "jocor", "gce", "sce", "forward")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, meta = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    m = a.model
    run = make_run(f"wslb_{m}", "WSL_B", "S-train", a.max_min)
    fix = np.random.default_rng(777)
    notes = NOTES[m]
    step = 0

    def new(out=36, adam=False):
        n_ = ClsNet(out).to(dev)
        o_ = torch.optim.Adam(n_.parameters(), 1e-3) if adam else \
            torch.optim.SGD(n_.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
        return n_, o_

    def log(step, loss):
        if step % 25 == 0:
            run.log(step, loss=loss.item())

    # ============================================================== noisy labels
    if m in NOISY:
        flip = fix.random(len(ytr)) < 0.4
        noisy = ytr.cpu().numpy().copy()
        noisy[flip] = fix.integers(0, 36, flip.sum())
        yn = torch.from_numpy(noisy).to(dev)
        notes += f"; actual label noise {float((yn != ytr).float().mean()):.3f}"
        ref_net, ropt = new()
        g = np.random.default_rng(s + 1)
        for _ in range(a.steps):
            i = batch_idx(g, len(xtr), a.bs, dev)
            loss = F.cross_entropy(ref_net(weak_img(xtr[i]))[0], yn[i])
            ropt.zero_grad()
            loss.backward()
            ropt.step()
        ref = acc_of(ref_net, xte, yte)
        if m == "forward":
            ref_net.eval()
            with torch.no_grad():
                P = torch.cat([F.softmax(ref_net(xtr[i:i + 1024])[0], 1) for i in range(0, len(xtr), 1024)])
            T = torch.zeros(36, 36, device=dev)
            for c in range(36):
                q = torch.quantile(P[:, c], 0.97)
                T[c] = P[(P[:, c] - q).abs().argmin()]
            T = T / T.sum(1, keepdim=True)
            notes += f"; mean diag(T) {float(T.diag().mean()):.3f}"
        del ref_net
        if m in ("coteaching_plus", "jocor"):
            (n1, o1), (n2, o2) = new(), new()
            for step in range(a.steps):
                fr = 0.4 * min(1.0, step / (0.1 * a.steps))
                i = batch_idx(rng, len(xtr), a.bs, dev)
                x, y = weak_img(xtr[i]), yn[i]
                z1, z2 = n1(x)[0], n2(x)[0]
                if m == "jocor":
                    p1, p2 = F.log_softmax(z1, 1), F.log_softmax(z2, 1)
                    kl = (F.kl_div(p1, p2, reduction="none", log_target=True).sum(1) +
                          F.kl_div(p2, p1, reduction="none", log_target=True).sum(1))
                    joint = 0.15 * (F.cross_entropy(z1, y, reduction="none") +
                                    F.cross_entropy(z2, y, reduction="none")) + 0.85 * kl
                    k = max(1, int((1 - fr) * len(i)))
                    loss = joint[joint.argsort()[:k]].mean()
                else:
                    l1 = F.cross_entropy(z1, y, reduction="none")
                    l2 = F.cross_entropy(z2, y, reduction="none")
                    sel = torch.arange(len(i), device=dev)
                    if step >= 0.1 * a.steps:
                        dis = torch.where(z1.argmax(1) != z2.argmax(1))[0]
                        sel = dis if len(dis) >= 4 else sel
                    k = max(1, int((1 - fr) * len(sel)))
                    s1, s2 = sel[l1[sel].argsort()[:k]], sel[l2[sel].argsort()[:k]]
                    loss = l1[s2].mean() + l2[s1].mean()
                o1.zero_grad()
                o2.zero_grad()
                loss.backward()
                o1.step()
                o2.step()
                log(step, loss)
                if run.out_of_time():
                    break
            net = n1
        else:
            net, opt = new()
            for step in range(a.steps):
                i = batch_idx(rng, len(xtr), a.bs, dev)
                z, y = net(weak_img(xtr[i]))[0], yn[i]
                p = F.softmax(z, 1)
                if m == "gce":
                    loss = ((1 - p.gather(1, y[:, None]).clamp_min(1e-6) ** 0.7) / 0.7).mean()
                elif m == "sce":
                    rce = -(p * torch.log(F.one_hot(y, 36).float().clamp_min(1e-4))).sum(1).mean()
                    loss = 0.1 * F.cross_entropy(z, y) + 1.0 * rce
                else:
                    loss = F.nll_loss(torch.log((p @ T).clamp_min(1e-8)), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                log(step, loss)
                if run.out_of_time():
                    break
        val = acc_of(net, xte, yte)
        conv = loss_decreased(run)
        ok = conv and val > ref
        reason = "converged, above cross entropy on the noisy labels" if ok else \
            ("no loss decrease" if not conv else "not above cross entropy on the noisy labels")
        return finish(run, "pass" if ok else "fail", reason, "clean test top-1 (36 classes)", val, ref,
                      notes + f"; {step + 1} steps")

    # ============================================================== PU
    if m in ("upu", "elkan_noto"):
        pos_c = int(torch.bincount(ytr).argmax())
        pidx = np.where(ytr.cpu().numpy() == pos_c)[0]
        lp = fix.choice(pidx, len(pidx) // 2, replace=False)
        ul = np.setdiff1d(np.arange(len(xtr)), lp)
        xp, xun = xtr[lp], xtr[ul]
        prior = float((ytr[ul] == pos_c).float().mean())
        yb = (yte == pos_c).long()

        def f1_of(pred):
            tp = (pred & (yb == 1)).sum().item()
            return 2 * tp / max(1, pred.sum().item() + (yb == 1).sum().item())

        def scores(net_):
            net_.eval()
            with torch.no_grad():
                z = torch.cat([net_(xte[i:i + 1024])[0][:, 0] for i in range(0, len(xte), 1024)])
            net_.train()
            return z

        sig = lambda z, t: torch.sigmoid(-t * z)                         # noqa: E731
        ref_net, ro = new(1, adam=True)
        g = np.random.default_rng(s + 1)
        for _ in range(a.steps):
            zp = ref_net(weak_img(xp[batch_idx(g, len(xp), a.bs // 4, dev)]))[0][:, 0]
            zu = ref_net(weak_img(xun[batch_idx(g, len(xun), a.bs, dev)]))[0][:, 0]
            loss = sig(zp, 1).mean() + sig(zu, -1).mean()
            ro.zero_grad()
            loss.backward()
            ro.step()
        ref = f1_of(scores(ref_net) > 0)
        net, opt = new(1, adam=True)
        if m == "elkan_noto":
            hold = fix.choice(len(xp), max(4, len(xp) // 10), replace=False)
            tr_p = np.setdiff1d(np.arange(len(xp)), hold)
            for step in range(a.steps):
                zp = net(weak_img(xp[torch.from_numpy(rng.choice(tr_p, a.bs // 4)).to(dev)]))[0][:, 0]
                zu = net(weak_img(xun[batch_idx(rng, len(xun), a.bs, dev)]))[0][:, 0]
                loss = F.binary_cross_entropy_with_logits(torch.cat([zp, zu]), torch.cat(
                    [torch.ones_like(zp), torch.zeros_like(zu)]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                log(step, loss)
                if run.out_of_time():
                    break
            net.eval()
            with torch.no_grad():
                c = torch.sigmoid(net(xp[torch.from_numpy(hold).to(dev)])[0][:, 0]).mean().item()
            val = f1_of(torch.sigmoid(scores(net)) / max(c, 1e-6) > 0.5)
            notes += f"; c = {c:.3f}"
        else:
            for step in range(a.steps):
                zp = net(weak_img(xp[batch_idx(rng, len(xp), a.bs // 4, dev)]))[0][:, 0]
                zu = net(weak_img(xun[batch_idx(rng, len(xun), a.bs, dev)]))[0][:, 0]
                loss = prior * sig(zp, 1).mean() + sig(zu, -1).mean() - prior * sig(zp, -1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                log(step, loss)
                if run.out_of_time():
                    break
            val = f1_of(scores(net) > 0)
        conv = loss_decreased(run)
        ok = conv and val > ref
        reason = "converged, F1 above the biased PN classifier" if ok else \
            ("no loss decrease" if not conv else "F1 not above the biased PN classifier")
        return finish(run, "pass" if ok else "fail", reason, "test F1 (positive class)", val, ref,
                      notes + f"; positive class {meta['classes'][pos_c]}, prior {prior:.3f}, {step + 1} steps")

    # ============================================================== partial labels
    cand = F.one_hot(ytr, 36).float()
    for _ in range(2):
        cand[torch.arange(len(ytr), device=dev), torch.from_numpy(fix.integers(0, 36, len(ytr))).to(dev)] = 1
    ref_net, ro = new()
    g = np.random.default_rng(s + 1)
    for _ in range(a.steps):
        i = batch_idx(g, len(xtr), a.bs, dev)
        p = F.softmax(ref_net(weak_img(xtr[i]))[0], 1)
        loss = -torch.log((p * cand[i]).sum(1) + 1e-8).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net, opt = new()
    w = cand / cand.sum(1, keepdim=True)
    for step in range(a.steps):
        i = batch_idx(rng, len(xtr), a.bs, dev)
        z = net(weak_img(xtr[i]))[0]
        if m == "proden":
            loss = -(w[i] * F.log_softmax(z, 1)).sum(1).mean()
            with torch.no_grad():
                pc = F.softmax(z, 1) * cand[i]
                w[i] = pc / pc.sum(1, keepdim=True).clamp_min(1e-8)
        else:
            if step < 0.05 * a.steps:
                loss = -(w[i] * F.log_softmax(z, 1)).sum(1).mean()
            else:
                with torch.no_grad():
                    cav = ((z - 1).abs() * z) * cand[i] - (1 - cand[i]) * 1e9
                loss = F.cross_entropy(z, cav.argmax(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
        if run.out_of_time():
            break
    val = acc_of(net, xte, yte)
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the classifier-consistent loss" if ok else \
        ("no loss decrease" if not conv else "not above the classifier-consistent loss")
    finish(run, "pass" if ok else "fail", reason, "test top-1 (36 classes)", val, ref,
           notes + f"; mean candidate set size {cand.sum(1).mean():.2f}, {step + 1} steps")


if __name__ == "__main__":
    main()
