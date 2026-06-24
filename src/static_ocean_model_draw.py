# -*- coding: utf-8 -*-
"""根据 receiver_500m.cu / receiver_gpu.cu 的 FDTD 参数绘制静止声源二维海洋模型示意图。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch
from pathlib import Path

# ---------- fonts ----------
CJK_REG = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
CJK_BOLD = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
LATIN = '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'
LATIN_BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf'
for f in [CJK_REG, CJK_BOLD, LATIN, LATIN_BOLD]:
    fm.fontManager.addfont(f)

plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'mathtext.fontset': 'dejavuserif',
    'axes.unicode_minus': False,
})
CJK = fm.FontProperties(fname=CJK_REG)
CJK_B = fm.FontProperties(fname=CJK_BOLD)
TNR = fm.FontProperties(fname=LATIN)
TNR_B = fm.FontProperties(fname=LATIN_BOLD)

# ---------- colors ----------
C_PML   = '#F2EEE5'
C_WATER = '#C8DDF0'
C_BED   = '#D9D0C4'
C_OUT   = '#8C7B63'
C_DASH  = '#777777'
C_RED   = '#D11F1F'
C_BLUE  = '#1F4E79'
C_GRID  = '#E6E6E6'
C_NOTE  = '#3B3B3B'


def km(m):
    return m / 1000.0


def draw_model(params, out_png, out_svg=None, title_suffix=''):
    """x-axis in km, z-axis in m; vertical scale is intentionally exaggerated for readability."""
    # Extract FDTD-derived parameters
    dx = params['dx']; dz = params['dz']; L = params['L']; N = params['N']
    nx_inner = params['xn'] - 2 * (L + N)
    nz_inner = params['zn'] - 2 * (L + N)
    W_m = nx_inner * dx
    Hw_m = params['waterDepthGrid'] * dz
    D_m = nz_inner * dz
    Hb_m = D_m - Hw_m
    pml_m = (L + N) * dz
    source_x_m = (params['x0'] - L - N) * dx
    source_z_m = (params['z0'] - L - N) * dz
    rec_start_m = params['receiver_start_m']
    rec_end_m = params['receiver_end_m']
    rec_step_m = params['receiver_step_m']
    rec_z_m = Hw_m
    special = [0] + params['special_dist_m'] + [rec_end_m]
    special = sorted(set([d for d in special if rec_start_m <= d <= rec_end_m]))

    W_km = km(W_m); pml_km = km(pml_m); sx_km = km(source_x_m)
    rec_x0 = km(source_x_m + rec_start_m)
    rec_x1 = km(source_x_m + rec_end_m)
    special_x = [km(source_x_m + d) for d in special]

    # Figure: wide scientific schematic
    fig, ax = plt.subplots(figsize=(14.8, 5.8), dpi=260)
    ax.set_facecolor('white')

    # Limits include a small margin for labels
    x_left = -1.2
    x_right = W_km + 1.1
    z_top = -pml_m - 70
    z_bottom = D_m + pml_m + max(95, 0.10 * D_m)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(z_bottom, z_top)  # depth positive downward

    # PML full outer region and inner computational domain
    ax.add_patch(Rectangle((-pml_km, -pml_m), W_km + 2 * pml_km, D_m + 2 * pml_m,
                           facecolor=C_PML, edgecolor=C_OUT, linewidth=1.6, zorder=1))
    ax.add_patch(Rectangle((0, 0), W_km, Hw_m, facecolor=C_WATER, edgecolor='none', zorder=2))
    ax.add_patch(Rectangle((0, Hw_m), W_km, Hb_m, facecolor=C_BED, edgecolor='none', zorder=2))
    ax.add_patch(Rectangle((0, 0), W_km, D_m, facecolor='none', edgecolor=C_DASH,
                           linewidth=1.3, linestyle=(0, (6, 4)), zorder=4))
    ax.plot([0, W_km], [0, 0], color='black', lw=2.1, zorder=5)
    ax.plot([0, W_km], [Hw_m, Hw_m], color='black', lw=2.1, zorder=5)
    ax.plot([0, W_km], [D_m, D_m], color='black', lw=1.2, zorder=5)

    # Subtle interior vertical grid marks every 10 km
    for x in range(0, int(W_km) + 1, 10):
        ax.plot([x, x], [0, D_m], color='white', alpha=0.30, lw=0.8, zorder=3)
        ax.text(x, -22 if D_m >= 80 else -8, f'{x}', ha='center', va='top', fontsize=9,
                fontproperties=TNR, color=C_NOTE, zorder=8)
    ax.text(W_km / 2, -52 if D_m >= 80 else -18, 'x / km', ha='center', va='top',
            fontsize=11, fontproperties=TNR_B, color=C_NOTE, zorder=8)

    # Layer labels
    ax.text(1.25, Hw_m * 0.36, '水层', fontproperties=CJK_B, fontsize=17,
            ha='left', va='center', zorder=9)
    ax.text(1.25, Hw_m * 0.36 + max(34, 0.07 * D_m),
            r'$V_p=1500$ m/s,  $V_s=0$,  $\rho=1000$ kg/m$^3$',
            fontproperties=TNR_B, fontsize=11.5, ha='left', va='center', zorder=9)
    ax.text(1.25, Hw_m + max(Hb_m * 0.45, 12), '弹性海底', fontproperties=CJK_B,
            fontsize=17, ha='left', va='center', zorder=9)
    ax.text(1.25, Hw_m + max(Hb_m * 0.45, 12) + max(34, 0.07 * D_m),
            r'$V_p=3264$ m/s,  $V_s=1836$ m/s,  $\rho=2034$ kg/m$^3$',
            fontproperties=TNR_B, fontsize=11.5, ha='left', va='center', zorder=9)

    # Dimension arrows for water and seabed thickness
    xarr = -0.56
    ax.annotate('', xy=(xarr, Hw_m), xytext=(xarr, 0),
                arrowprops=dict(arrowstyle='<|-|>', lw=1.25, color='black', mutation_scale=12), zorder=9)
    ax.text(xarr - 0.24, Hw_m / 2, f'$H_w={Hw_m:.0f}$ m', rotation=90,
            ha='center', va='center', fontsize=11.5, fontproperties=TNR_B, zorder=9)
    if Hb_m > 0:
        ax.annotate('', xy=(xarr, D_m), xytext=(xarr, Hw_m),
                    arrowprops=dict(arrowstyle='<|-|>', lw=1.25, color='black', mutation_scale=12), zorder=9)
        ax.text(xarr - 0.24, Hw_m + Hb_m / 2, f'$H_b={Hb_m:.0f}$ m', rotation=90,
                ha='center', va='center', fontsize=11.5, fontproperties=TNR_B, zorder=9)

    # PML labels
    ax.text(W_km/2, -pml_m/2, f'PML 吸收层  {pml_m:.0f} m', fontproperties=CJK_B,
            fontsize=11.5, color=C_NOTE, ha='center', va='center', zorder=9)
    ax.text(W_km/2, D_m + pml_m/2, f'PML 吸收层  {pml_m:.0f} m', fontproperties=CJK_B,
            fontsize=11.5, color=C_NOTE, ha='center', va='center', zorder=9)
    ax.text(-pml_km/2, D_m/2, 'PML', fontproperties=TNR_B, fontsize=10.5,
            rotation=90, ha='center', va='center', color=C_NOTE, zorder=9)
    ax.text(W_km + pml_km/2, D_m/2, 'PML', fontproperties=TNR_B, fontsize=10.5,
            rotation=90, ha='center', va='center', color=C_NOTE, zorder=9)

    # Source: stationary point source. No motion arrow.
    ax.scatter([sx_km], [source_z_m], marker='*', s=360, facecolor=C_RED, edgecolor='black',
               linewidth=0.8, zorder=11)
    ax.annotate(f'静止声源\n({source_x_m/1000:.2f} km, {source_z_m:.0f} m)',
                xy=(sx_km, source_z_m), xytext=(sx_km + 2.4, source_z_m + max(70, 0.10 * D_m)),
                fontsize=11.5, fontproperties=CJK_B, ha='left', va='center', zorder=12,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='none', alpha=0.92),
                arrowprops=dict(arrowstyle='-|>', color=C_RED, lw=1.1, shrinkA=2, shrinkB=5))

    # Receiver array at interface
    ax.plot([rec_x0, rec_x1], [rec_z_m, rec_z_m], color=C_BLUE, lw=2.2, zorder=8)
    ax.scatter(special_x, [rec_z_m] * len(special_x), marker='v', s=105, facecolor=C_BLUE,
               edgecolor='black', linewidth=0.55, zorder=10)
    ax.annotate('', xy=(rec_x1, rec_z_m - max(30, 0.04*D_m)), xytext=(rec_x0, rec_z_m - max(30, 0.04*D_m)),
                arrowprops=dict(arrowstyle='<|-|>', color=C_BLUE, lw=1.2, mutation_scale=12), zorder=9)
    ax.text((rec_x0 + rec_x1)/2, rec_z_m - max(55, 0.07*D_m),
            f'接收阵列：+{rec_start_m}–+{rec_end_m} m，间隔 {rec_step_m} m，z={rec_z_m:.0f} m',
            fontsize=11.5, fontproperties=CJK_B, color=C_BLUE, ha='center', va='bottom', zorder=12,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.88))
    ax.text(rec_x1, rec_z_m + max(40, 0.05*D_m), f'终点 {rec_x1:.2f} km',
            fontsize=9.7, fontproperties=CJK, color=C_BLUE, ha='right', va='top', zorder=12)

    # Axes arrows in upper-left corner
    base_x = 0.6
    base_z = z_top + 45
    ax.annotate('', xy=(base_x + 3.0, base_z), xytext=(base_x, base_z),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.5), zorder=12)
    ax.annotate('', xy=(base_x, base_z + max(75, 0.11*D_m)), xytext=(base_x, base_z),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.5), zorder=12)
    ax.text(base_x + 3.25, base_z - 5, 'x', fontproperties=TNR_B, fontstyle='italic',
            fontsize=14, ha='left', va='center', zorder=12)
    ax.text(base_x - 0.18, base_z + max(88, 0.13*D_m), 'z', fontproperties=TNR_B,
            fontstyle='italic', fontsize=14, ha='right', va='center', zorder=12)

    # Parameter box
    box_text = (f'FDTD 参数：dx=dz={dx:.0f} m，dt={params["dt"]:.4f} s，f0={params["f0"]:.0f} Hz\n'
                f'内部网格：{nx_inner} × {nz_inner}，模型范围：{W_m/1000:.0f} km × {D_m:.0f} m，PML={L+N} 格')
    ax.text(W_km - 0.2, z_bottom - max(50, 0.05 * (z_bottom-z_top)), box_text,
            fontsize=10.8, fontproperties=CJK, ha='right', va='bottom', color=C_NOTE, zorder=15,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#CCCCCC', alpha=0.96))

    # Title and footnote
    title = f'二维水层–弹性海底 FDTD 模型示意图（静止声源{title_suffix}）'
    ax.text(W_km/2, z_top + 10, title, fontproperties=CJK_B, fontsize=18,
            ha='center', va='bottom', zorder=15)
    ax.text(W_km/2, z_bottom - 2, '注：为清晰展示浅海长距离传播结构，图中纵向比例经过示意性放大；标注尺寸按 FDTD 参数计算。',
            fontproperties=CJK, fontsize=9.5, color='#555555', ha='center', va='bottom', zorder=15)

    # Clean axes
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    if out_svg:
        fig.savefig(out_svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return {
        'W_m': W_m, 'Hw_m': Hw_m, 'Hb_m': Hb_m, 'D_m': D_m, 'pml_m': pml_m,
        'source_x_m': source_x_m, 'source_z_m': source_z_m,
        'receiver_x_start_m': source_x_m + rec_start_m,
        'receiver_x_end_m': source_x_m + rec_end_m,
        'receiver_z_m': rec_z_m,
    }


receiver_500m = dict(
    dt=0.0005, dx=5.0, dz=5.0, f0=40.0, L=30, N=3,
    xn=10000 + 2*(30+3), zn=160 + 2*(30+3), waterDepthGrid=100,
    x0=2000 + 30 + 3, z0=6 + 30 + 3,
    receiver_start_m=0, receiver_end_m=35030, receiver_step_m=10,
    special_dist_m=[5060, 10060, 15100, 19980, 25040, 30140, 35030]
)

receiver_shallow = dict(
    dt=0.0005, dx=5.0, dz=5.0, f0=40.0, L=30, N=3,
    xn=10000 + 2*(30+3), zn=10 + 2*(30+3), waterDepthGrid=4,
    x0=2000 + 30 + 3, z0=2 + 30 + 3,
    receiver_start_m=0, receiver_end_m=35030, receiver_step_m=10,
    special_dist_m=[5060, 10060, 15100, 19980, 25040, 30140, 35030]
)

outdir = Path('/mnt/data')
summary_500 = draw_model(receiver_500m, outdir/'static_ocean_model_500m.png', outdir/'static_ocean_model_500m.svg', '：receiver_500m.cu 参数')
summary_shallow = draw_model(receiver_shallow, outdir/'static_ocean_model_receiver_gpu_shallow.png', outdir/'static_ocean_model_receiver_gpu_shallow.svg', '：receiver_gpu.cu 参数')
print('receiver_500m:', summary_500)
print('receiver_gpu:', summary_shallow)
