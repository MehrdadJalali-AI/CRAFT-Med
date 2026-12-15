"""Training of the CRAFT model with random acquisition masks and inverse-propensity weighted result heads."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from craftmed.model import CraftModel


def build_model(arrays, meta, reg, cfg, variant="main"):
    return CraftModel(reg.n_concepts, reg.concept_type, len(meta["targets"]), arrays["slot_nb"], cfg,
                      use_time=(variant != "no_time"), use_retrieval=(variant != "no_retrieval"))


def load_model(path, arrays, meta, reg, cfg, dev, variant="main"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(arrays, meta, reg, cfg, ck.get("variant", variant))
    for k in ("bank_h", "bank_y", "bank_subj"):
        setattr(m, k, ck["state"][k].clone())
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()


class Batch:
    """Assembles (state + revealed results) token sequences on the device."""

    def __init__(self, arrays, dev):
        T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)  # noqa: E731
        self.sc, self.sd = T(arrays["state_cid"]), T(arrays["state_dt"], torch.float32)
        rb = T(arrays["res_bin"])
        off = T(arrays["slot_offset"])
        self.off = off
        self.rb = rb
        self.rc = torch.where(rb >= 0, off.unsqueeze(0) + rb.clamp(min=0), torch.zeros_like(rb))
        self.obs = T(arrays["observed"], torch.bool)
        self.y = T(arrays["y"], torch.float32)
        self.subj = T(arrays["subject_id"])
        self.sa = T(arrays["slot_action"])
        self.dev = dev

    def make(self, idx, reveal_actions):
        rev = reveal_actions[:, self.sa] & (self.rb[idx] >= 0)
        rc = torch.where(rev, self.rc[idx], torch.zeros_like(self.rc[idx]))
        cid = torch.cat([self.sc[idx], rc], 1)
        dt = torch.cat([self.sd[idx], torch.zeros_like(rc, dtype=torch.float32)], 1)
        acq = torch.cat([torch.zeros_like(self.sc[idx]), torch.ones_like(rc)], 1)
        return cid, dt, acq, rev


@torch.no_grad()
def refresh_bank(model, B, train_idx, bs):
    model.eval()
    hs = []
    for s in range(0, len(train_idx), bs):
        i = train_idx[s:s + bs]
        hs.append(model.encode(B.sc[i], B.sd[i], torch.zeros_like(B.sc[i])))
    model.set_bank(torch.cat(hs), B.y[train_idx], B.subj[train_idx])


def losses(model, B, idx, reveal, w_slot, lam, cons=0.0):
    """Target BCE + IPW-weighted result CE (+ belief-consistency penalty).

    Consistency (martingale property of a coherent belief): averaging the target probabilities over
    results sampled from the model's own result distribution for a not-yet-acquired test should return
    the current probabilities, E_r[p(y | s, a = r)] = p(y | s). Without it, a test can obtain a high
    expected information gain only because adding any result token moves the prediction."""
    cid, dt, acq, rev = B.make(idx, reveal)
    hs = model.encode(B.sc[idx], B.sd[idx], torch.zeros_like(B.sc[idx]))
    rfeat = model.retrieve(hs, B.subj[idx])
    tl, rl = model.head(model.encode(cid, dt, acq), rfeat)
    lt = F.binary_cross_entropy_with_logits(tl, B.y[idx])
    hidden = B.obs[idx][:, B.sa] & ~rev & (B.rb[idx] >= 0)
    if hidden.any():
        ce = F.cross_entropy(rl[hidden], B.rb[idx][hidden], reduction="none")
        lr = (ce * w_slot[idx][hidden]).sum() / w_slot[idx][hidden].sum()
    else:
        lr = torch.zeros((), device=tl.device)
    lc = torch.zeros((), device=tl.device)
    if cons > 0:
        n, A = reveal.shape
        free = (~reveal).float() + 1e-6
        a = torch.multinomial(free, 1).squeeze(1)                                  # one unrevealed test
        # v4.2: rows whose chosen test is already revealed (all tests revealed, or the 1e-6 weight was
        # drawn) are excluded; v4/v4.1 added a sampled result id ONTO the revealed id -> id beyond the
        # vocabulary -> CUDA "vectorized gather kernel index out of bounds".
        ok_row = ~reveal.gather(1, a.unsqueeze(1)).squeeze(1)                       # (n,)
        sel = (B.sa.unsqueeze(0) == a.unsqueeze(1)) & (model.slot_nb.unsqueeze(0) > 0) & ok_row.unsqueeze(1)
        # v4.1: a non-finite result distribution made torch.multinomial return out-of-range classes on CUDA
        # (-> concept id beyond the vocabulary -> "vectorized gather kernel index out of bounds"). Sample
        # only valid classes of each slot and fall back to uniform over valid classes for broken rows.
        valid = (~model.cls_mask).float().unsqueeze(0).expand_as(rl)
        probs = torch.nan_to_num(torch.softmax(rl.detach().float(), -1), nan=0.0, posinf=0.0, neginf=0.0) * valid
        bad = probs.sum(-1, keepdim=True) <= 0
        probs = torch.where(bad, valid, probs)
        nbmax = (model.slot_nb.clamp(min=1) - 1).unsqueeze(0)
        ps = []
        for _ in range(2):
            b = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).view(n, -1)
            b = torch.minimum(b, nbmax)
            rc = torch.where(sel, B.off.unsqueeze(0) + b, torch.zeros_like(b))
            c2 = cid.clone()
            c2[:, B.sc.shape[1]:] = torch.where(sel, rc, c2[:, B.sc.shape[1]:])      # replace, never add
            a2 = acq.clone()
            t2, _ = model.head(model.encode(c2, dt, a2), rfeat)
            ps.append(torch.sigmoid(t2))
        d2 = ((0.5 * (ps[0] + ps[1]) - torch.sigmoid(tl)) ** 2).sum(1)
        lc = (d2 * ok_row.float()).sum() / ok_row.float().sum().clamp(min=1.0)
    return lt, lr, lt + lam * lr + cons * lc


def train(arrays, meta, reg, cfg, ipw, dev, seed, variant, log):
    torch.manual_seed(seed)
    m = cfg["model"]
    model = build_model(arrays, meta, reg, cfg, variant).to(dev)
    model.check_index = bool(cfg["compute"].get("check_index", False))
    B = Batch(arrays, dev)
    split = arrays["split"]
    tr = torch.as_tensor(np.where(split == "train")[0], device=dev)
    va = np.where(split == "val")[0]
    sa = np.asarray(arrays["slot_action"])
    if variant == "no_ipw":
        w = np.ones((len(split), len(sa)))
    else:
        w = 1.0 / np.clip(ipw, m["ipw_clip"], 1.0)[:, sa]
        trm = (split == "train")[:, None] & (arrays["res_bin"] >= 0)
        w = w / w[trm].mean()
    w_slot = torch.as_tensor(w, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    bs = cfg["compute"]["batch_size"]
    cons = 0.0 if variant == "no_consistency" else float(m.get("consistency_weight", 0.0))
    # fixed validation masks: state only, half revealed, all revealed
    vobs = arrays["observed"][va]
    vmasks = [np.zeros_like(vobs), vobs & (np.random.default_rng(0).random(vobs.shape) < 0.5), vobs]
    best, best_state, bad = np.inf, None, 0
    nonfinite = 0
    for ep in range(m["max_epochs"]):
        refresh_bank(model, B, tr, cfg["compute"]["infer_batch"])
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = []
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            p = torch.rand(len(idx), 1, device=dev)
            reveal = B.obs[idx] & (torch.rand(len(idx), len(meta["actions"]), device=dev) < p)
            lt, lr, loss = losses(model, B, idx, reveal, w_slot, m["result_loss_weight"], cons)
            if not torch.isfinite(loss):
                # v4.1: skip a non-finite batch; stop with a clear message if training has diverged
                nonfinite += 1
                log.warning("[%s s%d] epoch %d: non-finite loss (target=%s result=%s), batch skipped (%d)",
                            variant, seed, ep, lt.item(), lr.item(), nonfinite)
                if nonfinite >= 20:
                    raise FloatingPointError(f"{variant} s{seed}: training diverged (20 non-finite batches); "
                                             "lower model.lr (e.g. --set model.lr=0.0003)")
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append(loss.item())
        model.eval()
        vl = []
        with torch.no_grad():
            for vm in vmasks:
                for s in range(0, len(va), bs):
                    idx = torch.as_tensor(va[s:s + bs], device=dev)
                    rv = torch.as_tensor(vm[s:s + bs], device=dev)
                    vl.append([x.item() * len(idx) for x in losses(model, B, idx, rv, w_slot, m["result_loss_weight"])])
        vl = np.array(vl).sum(0) / (len(va) * len(vmasks))
        log.info("[%s s%d] epoch %d train=%.4f val target=%.4f result=%.4f total=%.4f", variant, seed, ep,
                 np.mean(tot), vl[0], vl[1], vl[2])
        if vl[2] < best - 1e-4:
            best, bad = vl[2], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            # v4: no early stop before model.min_epochs. On the smoke data the target loss sits on a
            # prevalence-level plateau for 10-20 epochs before it starts to fall; v3 stopped on the plateau.
            if bad >= m["patience"] and ep + 1 >= int(m.get("min_epochs", 0)):
                break
    if best_state is None:
        raise FloatingPointError(f"{variant} s{seed}: no finite validation loss; lower model.lr")
    for k in ("bank_h", "bank_y", "bank_subj"):
        setattr(model, k, best_state[k].to(dev))
    model.load_state_dict(best_state)
    refresh_bank(model, B, tr, cfg["compute"]["infer_batch"])
    temperature_scale(model, B, arrays, dev, bs, log)
    return model, float(best)


def temperature_scale(model, B, arrays, dev, bs, log):
    """Per-target temperature on the calibration split (state-only and all-revealed inputs)."""
    ca = np.where(arrays["split"] == "calib")[0]
    if len(ca) == 0:
        return
    logits, ys = [], []
    with torch.no_grad():
        for full in (False, True):
            for s in range(0, len(ca), bs):
                idx = torch.as_tensor(ca[s:s + bs], device=dev)
                rv = B.obs[idx] if full else torch.zeros_like(B.obs[idx])
                cid, dt, acq, _ = B.make(idx, rv)
                tl, _ = model(cid, dt, acq, B.sc[idx], B.sd[idx], B.subj[idx])
                logits.append(tl)
                ys.append(B.y[idx])
    L, Y = torch.cat(logits), torch.cat(ys)
    logt = torch.zeros(L.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(L / logt.exp(), Y)
        loss.backward()
        return loss

    opt.step(closure)
    model.temp = logt.detach().exp().clamp(0.25, 4.0)
    log.info("temperatures: %s", np.round(model.temp.cpu().numpy(), 3).tolist())
