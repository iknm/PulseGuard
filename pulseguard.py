"""Shared code for the PulseGuard notebooks (model, data loading, heartbeat-timing features)."""
import os
import random

import numpy as np
import torch
import torch.nn as nn

FS = 300                 # sampling rate (Hz)
T = 30 * FS              # 30 s recordings
CLASS_NAMES = ["Normal", "AF", "Other/Noisy"]
RR_COLS = ["cv_rr", "cv_drr", "rmssd", "pnn50", "mean_hr"]


# ---------------------------------------------------------------- setup
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def project_dirs(project_dir):
    d = {k: os.path.join(project_dir, k) for k in ["data", "models", "results", "apple_watch"]}
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d


# ---------------------------------------------------------------- data
def load_dataset(data_dir):
    """Loads data/cinc2017_30s.npz made by notebook 00. X is returned as float32."""
    D = np.load(os.path.join(data_dir, "cinc2017_30s.npz"), allow_pickle=True)
    out = {k: D[k] for k in D.files}
    out["X"] = out["X"].astype(np.float32)
    return out


# ---------------------------------------------------------------- model
class ResBlock1D(nn.Module):
    def __init__(self, c_in, c_out, stride, k=7, p_drop=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(p_drop)
        self.act = nn.ReLU(inplace=True)
        self.skip = nn.Identity() if (c_in == c_out and stride == 1) else nn.Sequential(
            nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(self.drop(h)))
        return self.act(h + self.skip(x))


class ECGResNet(nn.Module):
    """Compact 1D ResNet for 30 s single-lead ECG (input shape: batch x 9000)."""
    def __init__(self, n_classes=3, widths=(32, 64, 64, 128, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, widths[0], 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True), nn.MaxPool1d(2))
        blocks, c = [], widths[0]
        for w in widths:
            blocks.append(ResBlock1D(c, w, stride=2))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, n_classes))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.head(self.blocks(self.stem(x)))


def save_model(model, path, **extra):
    torch.save({"state_dict": model.state_dict(), **extra}, path)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ECGResNet(n_classes=ckpt.get("n_classes", 3),
                      widths=tuple(ckpt.get("widths", (32, 64, 64, 128, 128, 256)))).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_proba(model, X, device, batch_size=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- heartbeat timing (PulseGuard)
def rr_features(sig, fs=FS):
    """Heartbeat-timing features from one ECG. Returns dict, or None if fewer than 5 beats are found."""
    import neurokit2 as nk
    try:
        _, info = nk.ecg_peaks(np.asarray(sig, dtype=np.float64), sampling_rate=fs)
        r = np.asarray(info["ECG_R_Peaks"])
    except Exception:
        return None
    if len(r) < 5:
        return None
    rr = np.diff(r) / fs
    drr = np.diff(rr)
    return {
        "n_beats": len(r),
        "mean_hr": 60.0 / rr.mean(),
        "cv_rr": rr.std() / rr.mean(),
        "cv_drr": np.abs(drr).mean() / rr.mean(),
        "rmssd": np.sqrt(np.mean(drr ** 2)),
        "pnn50": np.mean(np.abs(drr) > 0.05),
        "r_peaks": r,
    }


def pulseguard_decision(cnn_pred, g_af, a_lo, a_hi):
    """PulseGuard rule. cnn_pred: CNN class (0 N, 1 AF, 2 O). g_af: rhythm-rule P(AF), NaN if beats not found.
    Returns final class with 3 = Inconclusive."""
    cnn_pred = np.asarray(cnn_pred).copy()
    g_af = np.asarray(g_af, dtype=float)
    out = cnn_pred.copy()
    no_beats = np.isnan(g_af)
    out[no_beats & (cnn_pred != 2)] = 3
    out[(cnn_pred == 1) & (g_af < a_lo)] = 3
    out[(cnn_pred == 0) & (g_af > a_hi)] = 3
    return out


# ---------------------------------------------------------------- attacks
def make_lowpass(fs=FS, cutoff=40.0, numtaps=31):
    """FIR low-pass kernel used to keep perturbations smooth (no high-frequency fuzz)."""
    from scipy.signal import firwin
    return torch.tensor(firwin(numtaps, cutoff, fs=fs), dtype=torch.float32)


def valid_mask(lengths, device, t=T):
    L = torch.as_tensor(np.asarray(lengths), device=device)
    return (torch.arange(t, device=device)[None, :] < L[:, None]).float()


def pgd_batch(model, x, m, y, eps_frac, steps=50, targeted=True, smooth=True, rel_step=2.5,
              extra_loss=None, kernel=None):
    """PGD on a tensor batch. x: [B, T] ECGs, m: [B, T] valid-sample mask, y: [B] labels
    (target labels if targeted, true labels otherwise). Perturbation <= eps_frac x peak |amplitude|,
    low-pass filtered each step, zero in the padded tail. Model must be in eval mode."""
    import torch.nn.functional as F
    if kernel is None:
        kernel = make_lowpass().to(x.device).view(1, 1, -1)
    eps = eps_frac * (x.abs() * m).amax(1, keepdim=True)
    alpha = rel_step * eps / steps
    sign = -1.0 if targeted else 1.0
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        loss = F.cross_entropy(model(x + delta), y, reduction="none")
        if extra_loss is not None:
            loss = loss + extra_loss(x + delta)
        g, = torch.autograd.grad(loss.sum(), delta)
        with torch.no_grad():
            d = delta + sign * alpha * g.sign()
            if smooth:
                d = F.conv1d(d.unsqueeze(1), kernel, padding=kernel.shape[-1] // 2).squeeze(1)
            d = torch.max(torch.min(d, eps), -eps) * m
        delta = d.requires_grad_(True)
    return (x + delta).detach()


def pgd_targeted(model, X, lengths, target, eps_frac, steps=50, device="cpu", batch_size=64,
                 smooth=True, rel_step=2.5, extra_loss=None):
    """Targeted PGD on a numpy array of ECGs (see pgd_batch). target: one class for all recordings.
    extra_loss(x_adv) -> tensor [batch] is added to the attack loss (used by the informed attacker)."""
    model.eval()
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    k = make_lowpass().to(device).view(1, 1, -1)
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(0, len(X), batch_size):
        x = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        m = valid_mask(lengths[i:i + batch_size], device)
        yt = torch.full((len(x),), int(target), device=device, dtype=torch.long)
        out[i:i + batch_size] = pgd_batch(model, x, m, yt, eps_frac, steps, True, smooth, rel_step,
                                          extra_loss, k).cpu().numpy()
    for p, r in zip(model.parameters(), req):
        p.requires_grad_(r)
    return out


def choose_thresholds(pred_val, g_val, max_inconclusive=0.05):
    """Strictest (a_lo, a_hi) keeping the clean Inconclusive rate <= max_inconclusive."""
    best = None
    for a_lo in np.arange(0.05, 0.51, 0.05):
        for a_hi in np.arange(0.50, 0.96, 0.05):
            rate = np.mean(pulseguard_decision(pred_val, g_val, a_lo, a_hi) == 3)
            strict = a_lo + (1 - a_hi)
            if rate <= max_inconclusive and (best is None or strict > best[2]):
                best = (round(float(a_lo), 2), round(float(a_hi), 2), strict, float(rate))
    return (best[0], best[1], best[3]) if best else (0.05, 0.95, float("nan"))


def snr_db(x_clean, x_adv, lengths):
    """Signal-to-perturbation ratio in dB per recording (higher = smaller change)."""
    res = []
    for xc, xa, n in zip(x_clean, x_adv, lengths):
        d = xa[:n] - xc[:n]
        res.append(10 * np.log10(np.sum(xc[:n] ** 2) / max(np.sum(d ** 2), 1e-12)))
    return np.array(res)


def run_pulseguard(model, g_model, X, lengths, a_lo, a_hi, device):
    """Full PulseGuard pipeline on a batch of ECGs. Returns CNN prediction, g P(AF), final output, RR features."""
    pred = predict_proba(model, X, device).argmax(1)
    feats = [rr_features(X[i, :lengths[i]]) for i in range(len(X))]
    g = np.full(len(X), np.nan)
    ok = [i for i, f in enumerate(feats) if f is not None]
    if ok:
        g[ok] = g_model.predict_proba(np.array([[feats[i][c] for c in RR_COLS] for i in ok]))[:, 1]
    return pred, g, pulseguard_decision(pred, g, a_lo, a_hi), feats


# ---------------------------------------------------------------- Apple Watch ECG PDFs
PT_PER_S = 25 * 72 / 25.4       # Apple ECG PDF: 25 mm/s paper speed, in PDF points
PT_PER_MV = 10 * 72 / 25.4      # 10 mm/mV gain, in PDF points
FS_WATCH = 512


def extract_apple_ecg(pdf_path):
    """Recover the 512 Hz Lead I ECG (mV) from an Apple Health ECG PDF. The PDF draws every sample as a
    vertex of the red trace (0.138 pt apart = 1/512 s at 25 mm/s), so this is the original signal.
    Returns (signal, meta) where meta has only the recording time, Apple's label and Apple's average BPM."""
    import re
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    page = pymupdf.open(pdf_path)[0]
    rows, cur, last_x = [], [], None
    for d in page.get_drawings():                      # drawing order: left to right, row by row
        col = d.get("color")
        if d.get("type") != "s" or col is None or not (col[0] > 0.6 and col[1] < 0.3 and col[2] < 0.4):
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            x0, y0, x1, y1 = it[1].x, it[1].y, it[2].x, it[2].y
            if last_x is not None and x0 < last_x - 100:      # back at the left edge: new row
                rows.append(np.array(cur)); cur = []
            if not cur:
                cur.append((x0, y0))
            cur.append((x1, y1)); last_x = x1
    if cur:
        rows.append(np.array(cur))
    parts = []
    for pts in rows:
        pts = pts[np.concatenate([[True], np.diff(pts[:, 0]) > 1e-3])]
        t = (pts[:, 0] - pts[0, 0]) / PT_PER_S
        mv = -np.interp(np.arange(0, t[-1], 1 / FS_WATCH), t, pts[:, 1]) / PT_PER_MV
        parts.append(mv - np.median(mv))
    text = page.get_text()
    label = re.search(r"\n(Sinus Rhythm|Atrial Fibrillation|Inconclusive|High Heart Rate|Low Heart Rate|Poor Recording)", text)
    bpm = re.search(r"(\d+)\s*BPM", text)
    rec = re.search(r"Recorded on (.+?)\n", text)
    meta = {"recorded": rec.group(1).strip() if rec else "", "apple_label": label.group(1) if label else "unknown",
            "apple_bpm": float(bpm.group(1)) if bpm else float("nan")}
    return np.concatenate(parts).astype(np.float32), meta


def preprocess_ecg(sig_mv, fs_in=FS):
    """Same preprocessing as notebook 00: resample to 300 Hz, band-pass 0.5-40 Hz, first 30 s, z-score, zero-pad."""
    from scipy.signal import butter, filtfilt, resample_poly
    from math import gcd
    sig = np.asarray(sig_mv, dtype=np.float64)
    if fs_in != FS:
        g = gcd(FS, int(fs_in))
        sig = resample_poly(sig, FS // g, int(fs_in) // g)
    b, a = butter(3, [0.5, 40], btype="band", fs=FS)
    sig = filtfilt(b, a, sig)[:T]
    n = len(sig)
    out = np.zeros(T, dtype=np.float32)
    out[:n] = (sig - sig.mean()) / (sig.std() + 1e-8)
    return out, n


# ---------------------------------------------------------------- shared experiment helpers (notebooks 05+)
def g_of(Xa, lengths, g_model):
    """Rule g on a batch of ECGs: P(AF) from heartbeat timing (NaN if beats not found) and beat counts."""
    feats = [rr_features(Xa[i, :lengths[i]]) for i in range(len(Xa))]
    g = np.full(len(Xa), np.nan)
    beats = np.full(len(Xa), np.nan)
    ok = [i for i, f in enumerate(feats) if f is not None]
    if ok:
        g[ok] = g_model.predict_proba(np.array([[feats[i][c] for c in RR_COLS] for i in ok]))[:, 1]
        beats[ok] = [feats[i]["n_beats"] for i in ok]
    return g, beats


def informed_loss(g_net, want, lam):
    """Extra attack loss for the informed attacker: push the learned copy of rule g toward `want` (1 = looks AF)."""
    import torch.nn.functional as F

    def f(xa):
        return lam * F.binary_cross_entropy_with_logits(
            g_net(xa).squeeze(1), torch.full((xa.size(0),), float(want), device=xa.device), reduction="none")
    return f


def train_cnn(X, y, lengths, idx_train, idx_val, path, device, widths=(32, 64, 64, 128, 128, 256), epochs=30,
              seed=42, adv_eps=None, adv_steps=7, batch=64, lr=1e-3, verbose=True):
    """Train (or load, if `path` exists) a CNN. adv_eps set = PGD adversarial training (half clean, half attacked
    batches). Checkpoint chosen by val macro F1 (clean) or 0.5 clean + 0.5 robust F1 (adversarial training)."""
    import os, time
    import torch.nn as nn
    from sklearn.metrics import f1_score
    if os.path.exists(path):
        if verbose:
            print("Already trained:", path)
        return load_model(path, device)[0]
    set_seed(seed)
    counts = np.bincount(y[idx_train], minlength=3)
    w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=device)
    model = ECGResNet(widths=widths).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=int(np.ceil(len(idx_train) / batch)))
    loss_fn = nn.CrossEntropyLoss(weight=w)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    kern = make_lowpass().to(device).view(1, 1, -1)
    Xtr, ytr, Ltr = torch.from_numpy(X[idx_train]), torch.from_numpy(y[idx_train]), lengths[idx_train]
    sub = idx_val[:512]
    best = -1.0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(idx_train))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb, yb = Xtr[b].to(device), ytr[b].to(device)
            xin = xb * torch.empty(xb.size(0), 1, device=device).uniform_(0.8, 1.2) + 0.02 * torch.randn_like(xb)
            yin = yb
            if adv_eps:
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                xa = pgd_batch(model, xb, valid_mask(Ltr[b.numpy()], device), yb, adv_eps, adv_steps,
                               targeted=False, kernel=kern)
                for p in model.parameters():
                    p.requires_grad_(True)
                model.train()
                xin, yin = torch.cat([xin, xa]), torch.cat([yb, yb])
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(xin), yin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        clean = f1_score(y[idx_val], predict_proba(model, X[idx_val], device).argmax(1), average="macro")
        score, extra = clean, ""
        if adv_eps:
            Xa = pgd_untargeted_np(model, X[sub], lengths[sub], y[sub], adv_eps, 10, device)
            rob = f1_score(y[sub], predict_proba(model, Xa, device).argmax(1), average="macro")
            score, extra = 0.5 * clean + 0.5 * rob, f"  robust F1 {rob:.3f}"
        flag = ""
        if score > best:
            best = score
            save_model(model, path, epoch=ep, widths=list(widths), n_classes=3, adv_eps=adv_eps, seed=seed)
            flag = "  <- saved"
        if verbose:
            print(f"  epoch {ep:2d}  val F1 {clean:.3f}{extra}  ({time.time() - t0:.0f}s){flag}")
    return load_model(path, device)[0]


def pgd_untargeted_np(model, X, lengths, labels, eps_frac, steps, device, batch_size=128):
    """Untargeted PGD on a numpy array (used for robust validation)."""
    model.eval()
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(0, len(X), batch_size):
        x = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        m = valid_mask(lengths[i:i + batch_size], device)
        yy = torch.as_tensor(labels[i:i + batch_size], device=device)
        out[i:i + batch_size] = pgd_batch(model, x, m, yy, eps_frac, steps, targeted=False).cpu().numpy()
    for p, r in zip(model.parameters(), req):
        p.requires_grad_(r)
    return out


def smooth_noise(X, lengths, eps_frac, seed=0):
    """Random-noise control: random +/- noise, low-pass filtered like the attacks, scaled to use the full
    eps budget (eps_frac x peak |amplitude|), zero in the padding."""
    from scipy.signal import firwin, lfilter
    rng = np.random.default_rng(seed)
    k = firwin(31, 40.0, fs=FS)
    out = X.copy()
    for i in range(len(X)):
        n = lengths[i]
        z = lfilter(k, 1.0, rng.choice([-1.0, 1.0], size=n))
        z = z / (np.abs(z).max() + 1e-12)
        out[i, :n] = X[i, :n] + eps_frac * np.abs(X[i, :n]).max() * z
    return out.astype(np.float32)
