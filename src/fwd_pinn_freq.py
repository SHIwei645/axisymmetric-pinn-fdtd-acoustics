"""
fwd_pinn_freq.py  (v7, adaptive residual sampling + capacity upgrade)
Frequency-domain forward PINN: r-z axisymmetric viscoelastic ocean acoustics,
single-frequency transmission loss (TL). Physics mirrors V8.py.

CHANGE LOG
  v2: full non-dimensionalization (L0=c_w/w0, C0=pi_R) -> all residuals O(1).
  v3: real FREQUENCY-DOMAIN PML (complex coordinate stretching).
  v4: convergence polish (bigger net + Adam + L-BFGS). vs FDTD (validated CW
      reference) the residual hit ~5e-6 but the far-field gap (RMS ~5-8 dB,
      over-attenuation at range, missed modal null) did NOT shrink -> optimizer
      is not the bottleneck.
  v5: fix the DYNAMIC-RANGE problem. TL spans ~80 dB, so the un-weighted residual
      MSE is dominated by the high-amplitude near field and the far field is
      nearly invisible to the optimizer. v5 multiplies the PDE residual by the
      source distance R_tilde (amplitude compensation) so near/far residuals are
      both O(1). Experiment knobs exposed as env vars (PINN_RMAX, PINN_ZB_EXTRA,
      PINN_ADAM_ITERS, PINN_LBFGS_STEPS). Physics & PML unchanged.
  v6: dynamic range fixed (v5); now the next real bottleneck is SAMPLING
      RESOLUTION (~5-6 pts/wavelength at n=3000 is too coarse for the far-field
      oscillation / sharp modal null). v6 = best geometry (Zb=200) + many more
      collocation points + longer L-BFGS + a bit more capacity. All as env vars.
      If this plateaus, the principled next step is range-marching / FBPINN.
  v7: ADAPTIVE RESIDUAL SAMPLING (RAD) to break the sampling-resolution bottleneck
      without increasing total n (memory-safe on 8 GB). Every PINN_RAR_INTERVAL
      steps during Adam, a candidate pool (PINN_RAR_CAND x n) is evaluated in
      mini-batches (graph freed per batch -> peak memory ~ one batch, not the pool).
      For the three VOLUME regions (fluid / solid / interface) the per-point score
      is residual_magnitude * spatial_prior, where the prior up-weights the
      far-field (r > 0.2*Rphys) and the water-sediment interface (z ~ Ht) — the two
      regions the records flag as systematically under-fit. New points are drawn by
      residual-weighted probability sampling (RAD), NOT pure top-k, so coverage is
      retained. Each volume region keeps a guaranteed minimum quota so no residual
      term can collapse to an empty tensor (-> nan). AXIS and EDGE BCs stay on
      uniform sampling (thin BC regions, not the bottleneck). Net capacity upgraded:
      width 192->256, depth 5->6. Ablation: PINN_RAR=0 = capacity-only (v7a);
      PINN_RAR=1 (default) = full v7 (capacity + adaptive sampling).
      PINN_RAR_DEBUG=1 dumps a one-shot r-z scatter (rar_scatter_debug.png) of the
      RAR-selected points + a uniform baseline (rar_scatter_uniform_it0.png) plus
      per-region r/z quantiles, so the actual sampling distribution is MEASURED,
      not guessed (the records' 'RAR over-densifies near field' is unverified).
  exp14: FAIR RETRIAL of RAR — fixes 4 implementation bugs so exp13's verdict
      ('RAR has no value') is tested on a WORKING RAR, not a broken one:
        bug1 PERSIST  : RAR points are cached & reused EVERY step until refresh
                        (was: used on 1 step, then uniform -> ~0.1% of steps).
        bug2 gfac     : interface RAR score now * gfac, same weighting as the loss
                        (was: raw residual -> near-field dominates, pts pulled to
                        small r; exp11b measured interface r-median 336->60 m).
        bug3 LBFGS    : L-BFGS reuses Adam's final RAR set (was: uniform -> re-
                        diluted the far/interface density RAR added).
        bug4 VRAM     : candidate-eval batch size exposed (_RAR_EVAL_BS, default
                        1024) + per-batch cache flush -> fixes OOM/unknown-CUDA on
                        8 GB. (2nd-order residuals mean the graph can't be dropped;
                        the lever is batch size, not create_graph.)
        + fixed seed (PINN_SEED) for reproducibility.
      Spatial prior / physics / PML / gfac formula UNCHANGED (this version fixes
      HOW RAR is used, not WHERE it biases). Knobs: PINN_RAR_PERSIST, _RAR_LBFGS,
      _RAR_EVAL_BS, PINN_SEED.

PML (verified sign for e^{+i*w*t} / outgoing e^{-i*k*R}):
      d/dx_tilde -> (1/s_x) d/dx_tilde ,  s_x = 1 - 1j * d_x(x_tilde),  d_x >= 0.
  Applied to outer-r (fluid + solid) and bottom-z (solid only); the water column
  is bounded (surface + interface), so no z-PML in the fluid. Radial 1/r terms
  use real r_tilde (locally-Cartesian PML; valid since PML starts at large r).
  In the physical region s=1 exactly -> identical to v2.

Convention e^{+i*w*t}; source = on-axis monopole via scattered split p=p_free+p_sc.
Reduced scale Rmax=600 m (~12 wavelengths). NEXT: validate TL vs V8.py FDTD /
SCOOTER at this scale; full 8 km needs FBPINN domain decomposition.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sls_params import (db_per_wavelength_to_Q, compute_sls_params,
                        calibrate_relaxed_modulus, sls_complex_modulus_normalized)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(torch.float64)

# ----------------- physical config (mirrors V8.py; reduced scale) ------------
c_w, rho_w, H = 1500.0, 1000.0, 100.0
cp_b, cs_b, rho_b = 1800.0, 600.0, 1800.0
alpha_p_dB, alpha_s_dB = 0.5, 1.0
f0, zs = 30.0, 80.0
L_sls, band_ratio = 3, 3.0
Rmax = float(os.environ.get('PINN_RMAX', '600.0'))
Zb_extra = float(os.environ.get('PINN_ZB_EXTRA', '200.0'))   # seabed thickness below H
Zmax = H + Zb_extra
_ADAM = int(os.environ.get('PINN_ADAM_ITERS', '6000'))
_LBFGS = int(os.environ.get('PINN_LBFGS_STEPS', '200'))
_ADAM_N = int(os.environ.get('PINN_ADAM_N', '2000'))
_LBFGS_N = int(os.environ.get('PINN_LBFGS_N', '2000'))
# v7: adaptive residual sampling (RAR)
_RAR = int(os.environ.get('PINN_RAR', '1'))            # 1=on, 0=off (ablation)
_RAR_INTERVAL = int(os.environ.get('PINN_RAR_INTERVAL', '1000'))
_RAR_CAND = int(os.environ.get('PINN_RAR_CAND', '8'))  # candidate pool = cand x n
_RAR_DEBUG = int(os.environ.get('PINN_RAR_DEBUG', '0'))  # 1=dump selected-point scatter once
_RAR_PERSIST = int(os.environ.get('PINN_RAR_PERSIST', '1'))  # 1=reuse RAR pts across interval (exp14 fix)
_RAR_EVAL_BS = int(os.environ.get('PINN_RAR_EVAL_BS', '1024'))  # candidate-eval batch (smaller=less VRAM)
_RAR_LBFGS = int(os.environ.get('PINN_RAR_LBFGS', '1'))  # 1=L-BFGS uses RAR pts too (exp14 fix)
_SEED = int(os.environ.get('PINN_SEED', '1234'))         # fixed seed for reproducibility
torch.manual_seed(_SEED)
np.random.seed(_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(_SEED)
w0 = 2.0 * np.pi * f0
k_w = w0 / c_w

Q_p = db_per_wavelength_to_Q(alpha_p_dB)
Q_s = db_per_wavelength_to_Q(alpha_s_dB)
_sls = compute_sls_params(Q_p, Q_s, f0, L_sls, band_ratio=band_ratio)
pi_R = calibrate_relaxed_modulus(cp_b, rho_b, _sls['tau_sigma'], _sls['Y_P'], f0)
mu_R = calibrate_relaxed_modulus(cs_b, rho_b, _sls['tau_sigma'], _sls['Y_S'], f0)
M_P = complex(sls_complex_modulus_normalized(w0, _sls['tau_sigma'], _sls['Y_P']))
M_S = complex(sls_complex_modulus_normalized(w0, _sls['tau_sigma'], _sls['Y_S']))
pi_c, mu_c = pi_R * M_P, mu_R * M_S
lam_c = pi_c - 2.0 * mu_c

# ----------------- non-dimensionalization + PML layout -----------------------
L0 = 1.0 / k_w                 # length scale (dimensionless water wavenumber = 1)
C0 = pi_R                      # modulus scale
pi_t = complex(pi_c / C0)      # ~ M_P
mu_t = complex(mu_c / C0)
lam_t = complex(lam_c / C0)
INERTIA = rho_b * w0 ** 2 * L0 ** 2 / C0       # ~ (c_w/c_p)^2
C3 = C0 / (rho_w * w0 ** 2 * L0 ** 2)           # ~ (rho_b/rho_w)(c_p/c_w)^2

Rphys, Zphys, Ht = Rmax / L0, Zmax / L0, H / L0
zst = zs / L0
n_pml_wave = 1.5
Lpml = 2.0 * np.pi * n_pml_wave    # PML thickness in r_tilde units (~1.5 wavelengths)
dmax_pml, m_pml = 3.0, 2.0
Rt = Rphys + Lpml                  # total extent (physical + PML), for sampling/norm
Zt = Zphys + Lpml

print(f"[cfg] L0={L0:.3f} m  C0={C0:.3e}  pi_t={pi_t:.4f}  mu_t={mu_t:.4f}")
print(f"[cfg] INERTIA={INERTIA:.4f}  C3={C3:.4f}  Qp={Q_p:.2f} Qs={Q_s:.2f}")
print(f"[cfg] Rphys={Rphys:.2f} Zphys={Zphys:.2f} Ht={Ht:.2f} zst={zst:.2f} | "
      f"PML Lpml={Lpml:.2f} dmax={dmax_pml} -> Rt={Rt:.2f} Zt={Zt:.2f}")


def _c(x):
    return torch.tensor(x, dtype=torch.complex128, device=device)


PI, MU, LAM = _c(pi_t), _c(mu_t), _c(lam_t)

# ----------------- networks --------------------------------------------------
class FourierMLP(nn.Module):
    def __init__(self, n_out, n_feat=128, width=256, depth=6, sigma=16.0):
        super().__init__()
        self.register_buffer('B', torch.randn(2, n_feat) * sigma)
        layers, d = [], 2 * n_feat
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, X):
        proj = 2.0 * np.pi * X @ self.B
        return self.net(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))


net_p = FourierMLP(2).to(device)      # scattered pressure p_sc (Re, Im)
net_u = FourierMLP(4).to(device)      # displacement (ur_Re, ur_Im, uz_Re, uz_Im)

# ----------------- fields + analytic free field ------------------------------
def to_norm(rt, zt):
    return torch.cat([rt / Rt, zt / Zt], dim=-1)


def p_sc(rt, zt):
    o = net_p(to_norm(rt, zt))
    return (zt / Zt) * (o[:, 0:1] + 1j * o[:, 1:2])      # hard: =0 at z=0


def disp(rt, zt):
    o = net_u(to_norm(rt, zt))
    ur = (rt / Rt) * (o[:, 0:1] + 1j * o[:, 1:2])         # hard: u_r=0 on axis
    uz = o[:, 2:3] + 1j * o[:, 3:4]
    return ur, uz


def p_free(rt, zt):
    R1 = torch.sqrt(rt ** 2 + (zt - zst) ** 2 + 1e-12)
    R2 = torch.sqrt(rt ** 2 + (zt + zst) ** 2 + 1e-12)
    return torch.exp(-1j * R1) / R1 - torch.exp(-1j * R2) / R2   # k_tilde = 1


def stretch(X):
    """Complex coordinate-stretch factors s_r(r), s_z(z); =1 outside PML."""
    rt, zt = X[:, 0:1], X[:, 1:2]
    xr = torch.clamp((rt - Rphys) / Lpml, min=0.0)
    xz = torch.clamp((zt - Zphys) / Lpml, min=0.0)
    s_r = 1.0 - 1j * dmax_pml * xr ** m_pml
    s_z = 1.0 - 1j * dmax_pml * xz ** m_pml
    return s_r, s_z


# ----------------- complex autograd ------------------------------------------
def d(f, X):
    gr = torch.autograd.grad(f.real, X, torch.ones_like(f.real),
                             create_graph=True, retain_graph=True)[0]
    gi = torch.autograd.grad(f.imag, X, torch.ones_like(f.imag),
                             create_graph=True, retain_graph=True)[0]
    g = gr + 1j * gi
    return g[:, 0:1], g[:, 1:2]


# ----------------- residuals (dimensionless, PML-stretched) ------------------
def res_fluid(X):
    rt = X[:, 0:1]
    s_r, s_z = stretch(X)
    p = p_sc(rt, X[:, 1:2])
    p_r, p_z = d(p, X)
    qr, qz = p_r / s_r, p_z / s_z
    qr_r, _ = d(qr, X)
    _, qz_z = d(qz, X)
    return qr_r / s_r + qr / rt + qz_z / s_z + p          # stretched (lap + p)


def stresses(ur, uz, rt, X, s_r, s_z):
    ur_r, ur_z = d(ur, X)
    uz_r, uz_z = d(uz, X)
    e_rr = ur_r / s_r
    e_zz = uz_z / s_z
    e_tt = ur / rt
    e_rz = ur_z / s_z + uz_r / s_r
    s_rr = PI * e_rr + LAM * (e_tt + e_zz)
    s_tt = PI * e_tt + LAM * (e_rr + e_zz)
    s_zz = PI * e_zz + LAM * (e_rr + e_tt)
    s_rz = MU * e_rz
    return s_rr, s_tt, s_zz, s_rz


def res_solid(X):
    rt = X[:, 0:1]
    s_r, s_z = stretch(X)
    ur, uz = disp(rt, X[:, 1:2])
    s_rr, s_tt, s_zz, s_rz = stresses(ur, uz, rt, X, s_r, s_z)
    s_rr_r, _ = d(s_rr, X)
    _, s_rz_z = d(s_rz, X)
    s_rz_r, _ = d(s_rz, X)
    _, s_zz_z = d(s_zz, X)
    Rr = s_rr_r / s_r + s_rz_z / s_z + (s_rr - s_tt) / rt + INERTIA * ur
    Rz = s_rz_r / s_r + s_zz_z / s_z + s_rz / rt + INERTIA * uz
    return Rr, Rz


def res_interface(X):
    rt, zt = X[:, 0:1], X[:, 1:2]
    s_r, s_z = stretch(X)                 # at z=Ht: s_z=1; s_r varies in r-PML
    ur, uz = disp(rt, zt)
    _, _, s_zz, s_rz = stresses(ur, uz, rt, X, s_r, s_z)
    pf, ps = p_free(rt, zt), p_sc(rt, zt)
    _, pf_z = d(pf, X)
    _, ps_z = d(ps, X)
    c1 = s_zz + (pf + ps)                 # sigma_zz = -p
    c2 = s_rz                             # sigma_rz = 0
    c3 = uz - C3 * (pf_z + ps_z) / s_z    # normal displacement continuity
    return c1, c2, c3


def res_axis(X):
    rt, zt = X[:, 0:1], X[:, 1:2]
    p_r, _ = d(p_sc(rt, zt), X)
    _, uz = disp(rt, zt)
    uz_r, _ = d(uz, X)
    return p_r, uz_r


def res_edge(Xfe, Xse):
    """PML termination: scattered fields -> 0 at the extreme outer/bottom edge."""
    pe = p_sc(Xfe[:, 0:1], Xfe[:, 1:2])
    ur, uz = disp(Xse[:, 0:1], Xse[:, 1:2])
    return pe, ur, uz


# ----------------- sampling / loss -------------------------------------------
def sample(n):
    U = lambda m, a, b: a + (b - a) * torch.rand(m, 1, device=device)
    Xf = torch.cat([U(n, 1e-3, Rt), U(n, 1e-3, Ht)], dim=1)
    Xs = torch.cat([U(n, 1e-3, Rt), U(n, Ht, Zt)], dim=1)
    Xi = torch.cat([U(n // 2, 1e-3, Rt),
                    torch.full((n // 2, 1), Ht, device=device)], dim=1)
    Xa = torch.cat([torch.full((n // 4, 1), 1e-3, device=device),
                    U(n // 4, 1e-3, Zt)], dim=1)
    for X in (Xf, Xs, Xi, Xa):
        X.requires_grad_(True)
    ne = n // 4
    Xfe = torch.cat([torch.full((ne, 1), Rt, device=device), U(ne, 1e-3, Ht)], dim=1)
    Xse = torch.cat([
        torch.cat([torch.full((ne, 1), Rt, device=device), U(ne, Ht, Zt)], dim=1),
        torch.cat([U(ne, 1e-3, Rt), torch.full((ne, 1), Zt, device=device)], dim=1),
    ], dim=0)
    return Xf, Xs, Xi, Xa, Xfe, Xse


def mse(*ts):
    return sum((t.real ** 2 + t.imag ** 2).mean() for t in ts)


# ----------------- training (Adam + L-BFGS refinement) -----------------------
def gfac(X):
    """Amplitude-compensation weight ~ source distance R_tilde. Multiplying the
       residual by it makes near- and far-field residuals both O(1), so the
       optimizer 'sees' the far field (TL spans ~80 dB; un-weighted MSE is
       dominated by the high-amplitude near field)."""
    rt, zt = X[:, 0:1], X[:, 1:2]
    return torch.sqrt(rt ** 2 + (zt - zst) ** 2 + 1.0)


def _assemble_loss(batch, w):
    Xf, Xs, Xi, Xa, Xfe, Xse = batch
    gf, gs, gi = gfac(Xf), gfac(Xs), gfac(Xi)
    Lf = mse(gf * res_fluid(Xf))
    rr, rz = res_solid(Xs)
    Ls = mse(gs * rr, gs * rz)
    c1, c2, c3 = res_interface(Xi)
    Li = mse(gi * c1, gi * c2, gi * c3)
    La = mse(*res_axis(Xa))                 # axis/edge BCs: unweighted (thin regions)
    pe, ure, uze = res_edge(Xfe, Xse)
    Le = mse(pe, ure, uze)
    loss = w[0] * Lf + w[1] * Ls + w[2] * Li + w[3] * La + w[4] * Le
    return loss, (Lf, Ls, Li, La, Le)


def _spatial_prior(X, kind):
    """Up-weight the two under-fit regions (records): far-field r>0.2*Rphys and
       the water-sediment interface z~Ht. Returns a positive per-point weight."""
    rt, zt = X[:, 0:1].detach(), X[:, 1:2].detach()
    far = 1.0 + 2.0 * torch.sigmoid((rt - 0.2 * Rphys) / (0.1 * Rphys))   # ~1 near, ~3 far
    if kind == 'interface':
        return far.squeeze(-1)
    # fluid / solid: extra emphasis on points close to the interface depth
    near_if = 1.0 + 1.5 * torch.exp(-((zt - Ht) / (0.15 * Ht)) ** 2)
    return (far * near_if).squeeze(-1)


def _region_residual_mag(Xr, kind):
    """Per-point residual magnitude for ONE volume region (fluid/solid/interface).
       Mini-batched; the graph is freed after each batch so peak memory stays ~ one
       batch. NOTE: residuals contain 2nd-order derivatives, so the graph CANNOT be
       dropped during eval (the value would be wrong) — the memory lever is the batch
       size _RAR_EVAL_BS (smaller = lower peak) + an explicit cache flush per batch.
       This addresses the OOM / unknown-CUDA-error codex flagged on the 8 GB card."""
    m = Xr.shape[0]
    BS = _RAR_EVAL_BS
    out = torch.empty(m, device=device)
    for s in range(0, m, BS):
        e = min(s + BS, m)
        Xb = Xr[s:e].detach().requires_grad_(True)
        gf = gfac(Xb)
        if kind == 'fluid':
            r = gf * res_fluid(Xb)
            val = (r.real ** 2 + r.imag ** 2).sum(dim=-1)
        elif kind == 'solid':
            rr, rz = res_solid(Xb)
            val = ((gf * rr).real ** 2 + (gf * rr).imag ** 2 +
                   (gf * rz).real ** 2 + (gf * rz).imag ** 2).sum(dim=-1)
        else:  # interface
            c1, c2, c3 = res_interface(Xb)
            # bug-fix (exp14): multiply by gfac -> SAME weighting as _assemble_loss.
            # Without it the interface near-field (high raw residual) dominates and
            # RAR pulls points to small r (exp11b scatter: interface r-median
            # collapsed 336->60 m). gfac restores the near/far balance.
            val = ((gf * c1).real ** 2 + (gf * c1).imag ** 2 +
                   (gf * c2).real ** 2 + (gf * c2).imag ** 2 +
                   (gf * c3).real ** 2 + (gf * c3).imag ** 2).sum(dim=-1)
        out[s:e] = val.detach().sqrt()     # detach -> drop the graph for this batch
        del Xb, gf, val
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return out


def _rad_select(Xcand, kind, k):
    """RAD: residual-weighted probability sampling within ONE volume region.
       Score = residual_mag * spatial_prior. Draws k points WITHOUT replacement
       by Gumbel-top-k on log-scores (keeps coverage; avoids pure top-k collapse).
       Returns a (k,2) tensor on device (no grad; caller sets requires_grad)."""
    m = Xcand.shape[0]
    if m <= k:
        return Xcand.detach()
    mag = _region_residual_mag(Xcand, kind)              # (m,)
    prior = _spatial_prior(Xcand, kind)                  # (m,)
    score = mag * prior + 1e-12
    logits = torch.log(score)
    g = -torch.log(-torch.log(torch.rand_like(logits) + 1e-12) + 1e-12)
    _, idx = torch.topk(logits + g, k, largest=True)     # Gumbel-top-k sampling
    return Xcand[idx].detach()


def _dump_rar_scatter(Xf, Xs, Xi, it, tag='RAR', fname='rar_scatter_debug.png'):
    """Diagnostic: where did RAD actually place points? Saves a r-z scatter of the
       three volume regions (physical units) with the physical-domain box, the
       interface line z=H, and the far-field divider r=0.2*Rmax overlaid. Also
       prints per-region quantiles so we can see near/far + depth distribution
       numerically (don't guess where RAR samples — measure it)."""
    def _np(X):
        a = X.detach().cpu().numpy()
        return a[:, 0] * L0, a[:, 1] * L0          # -> meters
    rf, zf = _np(Xf); rs, zs_ = _np(Xs); ri, zi = _np(Xi)
    r_far = 0.2 * Rmax
    def _stat(name, r, z):
        if len(r) == 0:
            print(f"[rar-dbg] {name}: empty"); return
        frac_far = float((r > r_far).mean())
        print(f"[rar-dbg] {name}: N={len(r)} | r[m] "
              f"q25/50/75={np.percentile(r,25):.0f}/{np.percentile(r,50):.0f}/{np.percentile(r,75):.0f} "
              f"max={r.max():.0f} | frac(r>{r_far:.0f}m)={frac_far:.2f} | "
              f"z[m] q25/50/75={np.percentile(z,25):.0f}/{np.percentile(z,50):.0f}/{np.percentile(z,75):.0f}")
    print(f"[rar-dbg] === {tag} selected-point distribution @ it {it} "
          f"(physical region: r<{Rmax:.0f}m, z<{Zmax:.0f}m; interface z={H:.0f}m) ===")
    _stat('fluid    ', rf, zf)
    _stat('solid    ', rs, zs_)
    _stat('interface', ri, zi)
    plt.figure(figsize=(8, 5))
    plt.scatter(rf, zf, s=4, alpha=0.4, label='fluid', color='tab:blue')
    plt.scatter(rs, zs_, s=4, alpha=0.4, label='solid', color='tab:orange')
    plt.scatter(ri, zi, s=6, alpha=0.6, label='interface', color='tab:green')
    plt.axhline(H, color='k', lw=1.2, ls='--', label=f'interface z={H:.0f}m')
    plt.axvline(Rmax, color='r', lw=1.0, ls=':', label=f'phys edge r={Rmax:.0f}m')
    plt.axvline(r_far, color='m', lw=1.0, ls='-.', label=f'far-field r={r_far:.0f}m')
    plt.axhline(Zmax, color='r', lw=1.0, ls=':')
    plt.gca().invert_yaxis()
    plt.xlabel('r (m)'); plt.ylabel('z (m)')
    plt.title(f'{tag} collocation points @ Adam it {it}')
    plt.legend(loc='upper right', fontsize=8); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(fname, dpi=130)
    plt.close()
    print(f"[rar-dbg] saved {fname}")


def train_adam(iters=6000, n=3000, lr=1e-3, w=(1.0, 1.0, 5.0, 1.0, 0.5), log=200):
    """Adam training with optional adaptive residual sampling (RAR).
       exp14 fix (bug1): RAR-selected points are CACHED and REUSED every step until
       the next refresh (PINN_RAR_INTERVAL), so the RAR distribution covers ~100% of
       steps. Previously RAR fired on one step then reverted to uniform -> only ~0.1%
       of steps actually used it. Returns the final collocation batch so L-BFGS can
       reuse the SAME RAR set (bug3)."""
    params = list(net_p.parameters()) + list(net_u.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=3000, gamma=0.5)
    n_rar = _RAR_INTERVAL
    rar_cache = None        # cached RAR point coords (detached); refreshed each interval
    U = lambda m, a, b: a + (b - a) * torch.rand(m, 1, device=device)

    def _build_rar():
        """Select a fresh RAR point set (3 volume regions) + uniform axis/edge.
           Returns detached coord tensors (caller re-enables grad each step)."""
        c = _RAR_CAND
        Xcf = torch.cat([U(n * c, 1e-3, Rt), U(n * c, 1e-3, Ht)], dim=1)
        Xcs = torch.cat([U(n * c, 1e-3, Rt), U(n * c, Ht, Zt)], dim=1)
        Xci = torch.cat([U((n // 2) * c, 1e-3, Rt),
                         torch.full(((n // 2) * c, 1), Ht, device=device)], dim=1)
        Xf = _rad_select(Xcf, 'fluid', n)
        Xs = _rad_select(Xcs, 'solid', n)
        Xi = _rad_select(Xci, 'interface', n // 2)
        ne = n // 4
        Xa = torch.cat([torch.full((n // 4, 1), 1e-3, device=device), U(n // 4, 1e-3, Zt)], dim=1)
        Xfe = torch.cat([torch.full((ne, 1), Rt, device=device), U(ne, 1e-3, Ht)], dim=1)
        Xse = torch.cat([
            torch.cat([torch.full((ne, 1), Rt, device=device), U(ne, Ht, Zt)], dim=1),
            torch.cat([U(ne, 1e-3, Rt), torch.full((ne, 1), Zt, device=device)], dim=1),
        ], dim=0)
        return [t.detach() for t in (Xf, Xs, Xi, Xa, Xfe, Xse)]

    last_batch = None
    for it in range(iters):
        refresh = _RAR and (it % n_rar == 0)        # refresh at 0, n_rar, 2*n_rar, ...
        on_rar = False
        if _RAR:
            if refresh:
                rar_cache = _build_rar()
                if _RAR_DEBUG and it == 0:
                    _dump_rar_scatter(*rar_cache[:3], it, tag='RAR',
                                      fname='rar_scatter_debug.png')
            if _RAR_PERSIST or refresh:
                # persistent reuse (exp14 fix): RAR distribution every step.
                # re-enable grad on fresh leaf tensors each step (graph freed by backward)
                batch = tuple(t.detach().requires_grad_(True) for t in rar_cache)
                on_rar = True
            else:
                batch = sample(n)              # PERSIST=0: only refresh-step uses RAR
        else:
            batch = sample(n)
            if _RAR_DEBUG and it == 0:
                _dump_rar_scatter(batch[0], batch[1], batch[2], it,
                                  tag='UNIFORM', fname='rar_scatter_uniform_it0.png')
        last_batch = batch
        # --- standard training step ---
        opt.zero_grad()
        loss, c = _assemble_loss(batch, w)
        loss.backward(); opt.step(); sch.step()
        if it % log == 0 or it == iters - 1:
            rar_tag = " [RAR]" if on_rar else ""
            print(f"[adam] it {it:5d}{rar_tag} | tot {loss.item():.3e} | fl {c[0].item():.2e} "
                  f"so {c[1].item():.2e} if {c[2].item():.2e} ax {c[3].item():.2e} "
                  f"ed {c[4].item():.2e}")
    # return detached final collocation set so L-BFGS can reuse the SAME RAR points
    return None if last_batch is None else [t.detach() for t in last_batch]


def train_lbfgs(steps=80, n=3000, w=(1.0, 1.0, 5.0, 1.0, 0.5), log=10, init_batch=None):
    """Quasi-Newton refinement on a FIXED collocation set (sharpens the solution).
       exp14 fix (bug3): if RAR is on, reuse the SAME RAR point set Adam ended with
       (passed as init_batch) instead of re-sampling uniformly — otherwise L-BFGS
       re-dilutes exactly the far-field / interface density RAR was trying to add.
       Falls back to uniform sample(n) when init_batch is None or _RAR_LBFGS=0."""
    params = list(net_p.parameters()) + list(net_u.parameters())
    if init_batch is not None and _RAR and _RAR_LBFGS:
        batch = tuple(t.detach().requires_grad_(True) for t in init_batch)
        print(f"[lbfgs] reusing RAR collocation set from Adam (exp14 bug3 fix)")
    else:
        batch = sample(n)
    opt = torch.optim.LBFGS(params, max_iter=20, history_size=50,
                            tolerance_grad=1e-14, tolerance_change=1e-16,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss, _ = _assemble_loss(batch, w)
        loss.backward()
        return loss

    for it in range(steps):
        loss = opt.step(closure)
        if it % log == 0 or it == steps - 1:
            print(f"[lbfgs] step {it:4d} | tot {float(loss.detach()):.3e}")


# ----------------- TL + diagnostics ------------------------------------------
@torch.no_grad()
def compute_TL(nr=300, nz=120):
    """TL(r,z)=20log10(|p|/|p_ref|) over the PHYSICAL region; meters out."""
    rt = torch.linspace(1e-3, Rphys, nr, device=device).repeat_interleave(nz).view(-1, 1)
    zt = torch.linspace(1e-3, Ht, nz, device=device).repeat(nr).view(-1, 1)
    p = (p_free(rt, zt) + p_sc(rt, zt)).abs()
    p_ref = float(p_free(torch.tensor([[1.0 / L0]], device=device),
                         torch.tensor([[zst]], device=device)).abs())
    TL = 20.0 * torch.log10(p / p_ref + 1e-30)
    R = (rt.view(nr, nz) * L0).cpu().numpy()
    Z = (zt.view(nr, nz) * L0).cpu().numpy()
    return R, Z, TL.view(nr, nz).cpu().numpy()


@torch.no_grad()
def diagnose():
    r_m = torch.tensor([[1.], [2.], [5.], [10.], [20.], [50.]], device=device)
    rt = r_m / L0
    zt = torch.full_like(rt, zst)
    p = (p_free(rt, zt) + p_sc(rt, zt)).abs().cpu().numpy().ravel()
    rr = r_m.cpu().numpy().ravel()
    print("[diag] r(m) :", rr)
    print("[diag] |p|  :", p)
    print("[diag] |p|*r (near field ~ const):", p * rr)
    R, Z, TL = compute_TL()
    plt.figure(figsize=(7, 4))
    for zt_m in (20., 80.):
        j = int(np.argmin(np.abs(Z[0] - zt_m)))
        plt.plot(R[:, j], TL[:, j], label=f'z={zt_m:.0f} m')
    plt.xlabel('r (m)'); plt.ylabel('TL (dB)'); plt.grid(True); plt.legend()
    plt.title('PINN TL (reduced scale, frequency-domain PML)')
    plt.tight_layout(); plt.savefig('pinn_TL_check.png', dpi=130)
    print(f"[diag] saved pinn_TL_check.png ; TL range "
          f"[{np.nanmin(TL):.1f}, {np.nanmax(TL):.1f}] dB")
    return R, Z, TL


if __name__ == '__main__':
    print(f"[v7-exp14] RAR={'ON' if _RAR else 'OFF'} interval={_RAR_INTERVAL} cand={_RAR_CAND} "
          f"persist={_RAR_PERSIST} lbfgs_reuse={_RAR_LBFGS} eval_bs={_RAR_EVAL_BS} "
          f"seed={_SEED} debug={'ON' if _RAR_DEBUG else 'OFF'}")
    print(f"[v7-exp14] Adam iters={_ADAM} n={_ADAM_N} | LBFGS steps={_LBFGS} n={_LBFGS_N}")
    adam_batch = train_adam(iters=_ADAM, n=_ADAM_N)
    train_lbfgs(steps=_LBFGS, n=_LBFGS_N, init_batch=adam_batch)
    R, Z, TL = diagnose()
    np.savez('fwd_pinn_TL.npz', R=R, Z=Z, TL=TL)
    print("done.")
