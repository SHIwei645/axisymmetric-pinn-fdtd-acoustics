"""
compare_pinn_fdtd.py  (v4 — cmp600-only criterion)
三方对比：PINN(fwd_pinn_TL.npz) + WI(wi_TL.npz) + FDTD(V8 的 *cmp600.mat)
打印 PINN / WI 相对每条 FDTD 的 RMS 差异。

判据口径固定为 cmp600，显式排除 cmp600cw。

用法： python compare_pinn_fdtd.py
"""
import sys, glob, os, re
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NULL_Z = float(os.environ.get('COMPARE_NULL_Z', '80.0'))
NULL_RMIN = float(os.environ.get('COMPARE_NULL_RMIN', '100.0'))
NULL_RMAX = float(os.environ.get('COMPARE_NULL_RMAX', '450.0'))
# unified criterion additions: target window around the true FDTD null + TL@null
TARGET_RMIN = float(os.environ.get('COMPARE_TARGET_RMIN', '280.0'))
TARGET_RMAX = float(os.environ.get('COMPARE_TARGET_RMAX', '380.0'))
FDTD_NULL_R = float(os.environ.get('COMPARE_FDTD_NULL_R', '332.5'))
PROFILE_RANGES = [float(x) for x in
                  os.environ.get('COMPARE_PROFILE_RANGES', '300.0,332.5').split(',')]


def null_stats(r, tl, lo=NULL_RMIN, hi=NULL_RMAX):
    m = (r >= lo) & (r <= hi) & np.isfinite(tl)
    if not np.any(m):
        return np.nan, np.nan
    rr, yy = r[m], tl[m]
    i = int(np.nanargmin(yy))
    return float(rr[i]), float(yy[i])


def tl_at_r(r, tl, r0):
    """TL interpolated at a specific range r0 (the FDTD true-null range)."""
    m = np.isfinite(tl)
    if np.count_nonzero(m) < 2:
        return np.nan
    order = np.argsort(r[m])
    return float(np.interp(r0, r[m][order], tl[m][order]))


# ---- PINN ----
pinn = np.load('fwd_pinn_TL.npz')
Rp, Zp, TLp = pinn['R'], pinn['Z'], pinn['TL']
zline = Zp[0]


def pinn_TL_at(z_t):
    j = int(np.argmin(np.abs(zline - z_t)))
    return Rp[:, j], TLp[:, j]


# ---- WI ----
try:
    wi = np.load('wi_TL.npz')
    Rw, Zw, TLw = wi['R'], wi['Z'], wi['TL']
    zwline = Zw[0]
    has_wi = True
    print("WI 文件: wi_TL.npz")

    def wi_TL_at(z_t):
        j = int(np.argmin(np.abs(zwline - z_t)))
        return Rw[:, j], TLw[:, j]
except FileNotFoundError:
    has_wi = False
    print("警告：未找到 wi_TL.npz，跳过 WI 对比")


# ---- FDTD 判据结果：只用 cmp600，排除 cmp600cw ----
mats = sorted(glob.glob('*cmp600.mat'))
if not mats:
    print("找不到 *cmp600.mat；仅绘制 PINN+WI 曲线")
    mats = []
print("FDTD 判据文件（仅 cmp600，排除 cmp600cw）:", mats)


def tag(f):
    m = re.search(r'cmp\w+', os.path.basename(f))
    return m.group(0) if m else os.path.basename(f)[:16]


styles = ['k-', 'b-', 'g-', 'm-', 'c-']
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, z_t in zip(axes, (20.0, 80.0)):
    # --- PINN ---
    rp, tlp = pinn_TL_at(z_t)
    ax.plot(rp / 1000.0, tlp, 'r--', lw=1.6, label='PINN')
    if abs(z_t - NULL_Z) < 1e-9:
        rn_p, tn_p = null_stats(rp, tlp)
        print(f"  z={z_t:.0f}m  PINN null {NULL_RMIN:.0f}-{NULL_RMAX:.0f}m: "
              f"r={rn_p:.1f} m  TL={tn_p:.2f} dB")

    # --- WI ---
    if has_wi:
        rw, tlw = wi_TL_at(z_t)
        ax.plot(rw / 1000.0, tlw, 'b-.', lw=1.6, label='WI')
        if abs(z_t - NULL_Z) < 1e-9:
            rn_w, tn_w = null_stats(rw, tlw)
            print(f"  z={z_t:.0f}m  WI   null {NULL_RMIN:.0f}-{NULL_RMAX:.0f}m: "
                  f"r={rn_w:.1f} m  TL={tn_w:.2f} dB")

    # --- FDTD ---
    for i, f in enumerate(mats):
        m = loadmat(f)
        rr = np.asarray(m['rrec_save']).ravel()
        TLf = np.asarray(m['TL'])
        zrec = np.asarray(m['zrec']).ravel()
        jf = int(np.argmin(np.abs(zrec - z_t)))
        ax.plot(rr / 1000.0, TLf[:, jf], styles[i % len(styles)], lw=1.5,
                label=f'FDTD {tag(f)}')
        if abs(z_t - NULL_Z) < 1e-9:
            rn_f, tn_f = null_stats(rr, TLf[:, jf])
            rn_p, _ = null_stats(rp, tlp)
            print(f"  z={z_t:.0f}m  FDTD {tag(f):10s} null {NULL_RMIN:.0f}-{NULL_RMAX:.0f}m: "
                  f"r={rn_f:.1f} m  TL={tn_f:.2f} dB  PINN dr={rn_p - rn_f:+.1f} m")

    # --- RMS vs FDTD ---
    for f in mats:
        m = loadmat(f)
        rr = np.asarray(m['rrec_save']).ravel()
        TLf = np.asarray(m['TL'])
        zrec = np.asarray(m['zrec']).ravel()
        jf = int(np.argmin(np.abs(zrec - z_t)))
        msk = (rr > 10.0) & (rr <= rp.max())
        tlp_i = np.interp(rr[msk], rp, tlp)
        rms_p = float(np.sqrt(np.nanmean((tlp_i - TLf[msk, jf]) ** 2)))
        bias_p = float(np.nanmean(tlp_i - TLf[msk, jf]))
        print(f"  z={z_t:.0f}m  PINN vs {tag(f):10s}: RMS={rms_p:.2f} dB  bias={bias_p:+.2f} dB")
        if has_wi:
            rw, tlw = wi_TL_at(z_t)
            tlw_i = np.interp(rr[msk], rw, tlw)
            rms_w = float(np.sqrt(np.nanmean((tlw_i - TLf[msk, jf]) ** 2)))
            bias_w = float(np.nanmean(tlw_i - TLf[msk, jf]))
            print(f"  z={z_t:.0f}m  WI    vs {tag(f):10s}: RMS={rms_w:.2f} dB  bias={bias_w:+.2f} dB")

    # --- RMS PINN vs WI ---
    if has_wi:
        msk2 = (rp > 10.0) & (rp <= min(rp.max(), rw.max()))
        tlp_i = np.interp(rp[msk2], rp, tlp)
        tlw_i = np.interp(rp[msk2], rw, tlw)
        rms_pw = float(np.sqrt(np.nanmean((tlp_i - tlw_i) ** 2)))
        print(f"  z={z_t:.0f}m  PINN vs WI   : RMS={rms_pw:.2f} dB")

    # --- unified null criterion (only at the diagnostic depth, z=NULL_Z) ---
    if abs(z_t - NULL_Z) < 1e-9:
        print(f"  --- unified criterion @ z={z_t:.0f}m  "
              f"[global {NULL_RMIN:.0f}-{NULL_RMAX:.0f} | target {TARGET_RMIN:.0f}-{TARGET_RMAX:.0f} "
              f"| TL@FDTD-null r={FDTD_NULL_R:.1f}m] ---")
        fdtd_null_r = None
        for f in mats:
            m = loadmat(f)
            rr = np.asarray(m['rrec_save']).ravel()
            TLf = np.asarray(m['TL']); zrec = np.asarray(m['zrec']).ravel()
            jf = int(np.argmin(np.abs(zrec - z_t)))
            gR, gT = null_stats(rr, TLf[:, jf], NULL_RMIN, NULL_RMAX)
            tR, tT = null_stats(rr, TLf[:, jf], TARGET_RMIN, TARGET_RMAX)
            aT = tl_at_r(rr, TLf[:, jf], FDTD_NULL_R)
            if fdtd_null_r is None:
                fdtd_null_r = gR
            print(f"    FDTD {tag(f):10s}: global r={gR:.1f} TL={gT:.2f} | "
                  f"target r={tR:.1f} TL={tT:.2f} | TL@{FDTD_NULL_R:.0f}m={aT:.2f} dB")
        gR, gT = null_stats(rp, tlp, NULL_RMIN, NULL_RMAX)
        tR, tT = null_stats(rp, tlp, TARGET_RMIN, TARGET_RMAX)
        aT = tl_at_r(rp, tlp, FDTD_NULL_R)
        dr = (gR - fdtd_null_r) if fdtd_null_r is not None else float('nan')
        print(f"    PINN          : global r={gR:.1f} TL={gT:.2f} | "
              f"target r={tR:.1f} TL={tT:.2f} | TL@{FDTD_NULL_R:.0f}m={aT:.2f} dB | "
              f"null_dr(global-FDTD)={dr:+.1f} m")
        if has_wi:
            gR, gT = null_stats(rw, tlw, NULL_RMIN, NULL_RMAX)
            tR, tT = null_stats(rw, tlw, TARGET_RMIN, TARGET_RMAX)
            aT = tl_at_r(rw, tlw, FDTD_NULL_R)
            print(f"    WI            : global r={gR:.1f} TL={gT:.2f} | "
                  f"target r={tR:.1f} TL={tT:.2f} | TL@{FDTD_NULL_R:.0f}m={aT:.2f} dB")

    ax.set_title(f'z={z_t:.0f} m')
    ax.set_xlabel('range / km')
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=8)
axes[0].set_ylabel('TL / dB')
plt.suptitle('TL: PINN vs WI vs FDTD (V8) — 三方对比')
plt.tight_layout()
plt.savefig('compare_pinn_fdtd.png', dpi=140)
print("saved compare_pinn_fdtd.png")


# ---- vertical TL(z) profiles at fixed range: WHICH modes is PINN missing? ----
# A range-TL curve hides modal content; the depth profile at the FDTD-null range
# shows directly whether PINN reproduces the modal interference (lobe positions /
# depths) of WI (exact modal sum) and FDTD, or has smeared/dropped modes.
figp, axp = plt.subplots(1, len(PROFILE_RANGES), figsize=(5.5 * len(PROFILE_RANGES), 4.8),
                         sharey=True, squeeze=False)
for ax, r0 in zip(axp[0], PROFILE_RANGES):
    ip = int(np.argmin(np.abs(Rp[:, 0] - r0)))
    ax.plot(TLp[ip, :], Zp[ip, :], 'r--', lw=1.8, label='PINN')
    if has_wi:
        iw = int(np.argmin(np.abs(Rw[:, 0] - r0)))
        ax.plot(TLw[iw, :], Zw[iw, :], 'b-.', lw=1.8, label='WI')
    for i, f in enumerate(mats):
        m = loadmat(f)
        rr = np.asarray(m['rrec_save']).ravel()
        TLf = np.asarray(m['TL']); zrec = np.asarray(m['zrec']).ravel()
        ir = int(np.argmin(np.abs(rr - r0)))
        ax.plot(TLf[ir, :], zrec, styles[i % len(styles)], lw=1.4, label=f'FDTD {tag(f)}')
    ax.axhline(NULL_Z, color='gray', lw=1.0, ls=':', label=f'z={NULL_Z:.0f}m')
    ax.set_title(f'r={r0:.1f} m'); ax.set_xlabel('TL / dB')
    ax.grid(True); ax.legend(loc='best', fontsize=8)
axp[0][0].invert_yaxis()
axp[0][0].set_ylabel('z / m')
plt.suptitle('Vertical TL(z) at fixed range — PINN vs WI vs FDTD (modal content)')
plt.tight_layout()
plt.savefig('compare_profile_z.png', dpi=140)
print("saved compare_profile_z.png")
