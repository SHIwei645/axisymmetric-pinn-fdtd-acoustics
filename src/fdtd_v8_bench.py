"""
===============================================================================
  FDTD柱坐标浅海声传播 - 弹性海底 V8（SLS）+ 时域波形录制

  【D4 版本】在 V8 SLS 基础上，合并『弹性海底V8_时域波形_声场剖面.py』
           的单点高采样率波形录制功能，用于和 SCOOTER 做时域波形对比。

  与主 V8.py 的差异：
    1. 声源可选 sine (默认) 或 ricker，通过 FDTD_SOURCE_TYPE 切换
    2. 新增单点高采样率波形 (wf_t, wf_p) @ (FDTD_WAVEFORM_R, z=80m)
    3. .mat 字段与 Maxwell 版本波形脚本完全一致，SCOOTER 对比管道无需修改
       额外追加 SLS 元数据 (tau_sigma, Y_P, Y_S, atten_model 等)

  环境变量（全部可选，带默认值）：
    # 衰减模型
    FDTD_ATTEN_MODEL   = 'sls' (默认) 或 'maxwell'
    FDTD_SLS_L         = SLS 机制数 (默认 3)
    FDTD_SLS_BAND      = 频带半宽 (默认 3.0)
    # 声源（新增）
    FDTD_SOURCE_TYPE   = 'sine' (默认, 论文原源) 或 'ricker'
    FDTD_RICKER_FP     = Ricker 峰值频率 (默认 = FDTD_F0)
    FDTD_RICKER_DELAY  = Ricker 延迟倍数 (默认 1.2, 延迟 = delay/fp)
    # 时长
    FDTD_BB_TAIL       = 仿真尾部额外秒数 (sine=0.5, ricker=1.0)
    # 单点波形录制
    FDTD_WAVEFORM_R    = 波形录制距离 m (默认 1000)
    FDTD_WF_FULL       = 1 开启 FDTD 原始采样率录波 (默认 0)

  输出 .mat 核心字段（与已有 SCOOTER 对比管道兼容）：
    wf_t, wf_p          单点高采样率波形 @ (wf_r, wf_z)
    prec_np             多点时域矩阵 (Nrec, NZrec, Nt_rec)
    rrec_save, zrec     接收坐标
    t_rec, dt_rec       录音时间轴
    TL, P_ref_f0        单频传播损失 (仅对 sine 源物理意义明确)
    src_t, t_src        声源时间函数（供 SCOOTER 合成用）
    atten_model, sls_*  SLS 元数据
===============================================================================
"""
print("脚本开始加载...", flush=True)
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

import torch
import numpy as np
from scipy.io import savemat
import time
import os
import csv
import gc
import contextlib
import builtins

# [V8 SLS] 导入 SLS 参数计算模块
from sls_params import (
    db_per_wavelength_to_Q,
    compute_sls_params,
    compute_semi_implicit_coeffs,
    calibrate_relaxed_modulus,
    sls_complex_modulus_normalized,
)

# ============================================================================
# [V8-BENCH] benchmark 全局开关
# ============================================================================
BENCHMARK_MODE = os.environ.get('BENCHMARK_MODE', '0') == '1'
_ENV_FORCE_DEVICE = os.environ.get('FDTD_FORCE_DEVICE', '').strip().lower()
ENV_DISABLE_PLOT = os.environ.get('FDTD_DISABLE_PLOT', '0') == '1'
ENV_DISABLE_SAVE = os.environ.get('FDTD_DISABLE_SAVE', '0') == '1'
BENCH_N_WARMUP = int(os.environ.get('BENCH_N_WARMUP', '1'))
BENCH_N_REPEAT = int(os.environ.get('BENCH_N_REPEAT', '3'))
BENCH_NT_LIMIT = int(os.environ.get('BENCH_NT_LIMIT', '0'))

if BENCHMARK_MODE:
    # CPU 默认单线程,跑 multi-thread case 时会通过 torch.set_num_threads() 动态调整
    # OMP/MKL 这些环境变量必须在 torch import 前设好,我们暂时设成 1 作为基线
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(f"[BENCHMARK] torch 线程数初始化 = intra:{torch.get_num_threads()}, "
              f"inter:{torch.get_num_interop_threads()}", flush=True)
    except RuntimeError as e:
        print(f"[BENCHMARK] torch.set_num_interop_threads 警告: {e}", flush=True)
        torch.set_num_threads(1)


@contextlib.contextmanager
def _quiet_if(silent):
    """Context manager: 当 silent=True 时把 builtins.print 替成 no-op"""
    if silent:
        _orig = builtins.print
        builtins.print = lambda *a, **k: None
        try:
            yield
        finally:
            builtins.print = _orig
    else:
        yield

# ============================================================================
# GPU设置 (默认沿用;benchmark 模式下会用 force_device 临时改写)
# ============================================================================
print("正在初始化...", flush=True)
if _ENV_FORCE_DEVICE == 'cpu':
    _GLOBAL_DEVICE = torch.device('cpu')
    print("  【环境变量强制】使用 CPU", flush=True)
elif _ENV_FORCE_DEVICE == 'cuda':
    if not torch.cuda.is_available():
        raise RuntimeError("FDTD_FORCE_DEVICE=cuda 但当前无可用 GPU")
    _GLOBAL_DEVICE = torch.device('cuda')
    print(f"  【环境变量强制】使用GPU加速: {torch.cuda.get_device_name(0)}", flush=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
elif torch.cuda.is_available():
    _GLOBAL_DEVICE = torch.device('cuda')
    print(f"  使用GPU加速: {torch.cuda.get_device_name(0)}", flush=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
else:
    _GLOBAL_DEVICE = torch.device('cpu')
    print("  GPU不可用，使用CPU计算", flush=True)

device = _GLOBAL_DEVICE  # 模块级默认 device(给非 benchmark 模式留向后兼容)

USE_FLOAT32 = True
dtype = torch.float32 if USE_FLOAT32 else torch.float64
print(f"  数值精度: {'float32 (单精度)' if USE_FLOAT32 else 'float64 (双精度)'}", flush=True)


def compute_lagrange_interp_coeffs(spatial_order):
    """
    计算拉格朗日插值系数：从半整数点插值到整数点

    vr 定义在 (i-0.5)*Delta, (i+0.5)*Delta, ...
    要插值到 p 的位置 i*Delta

    2M点插值 (M = spatial_order//2):
      节点在 -M+0.5, -M+1.5, ..., M-0.5 (归一化到Delta单位)
      目标点在 0
    """
    M = spatial_order // 2
    n_points = 2 * M
    nodes = np.array([-M + 0.5 + k for k in range(n_points)])

    coeffs = np.ones(n_points)
    for j in range(n_points):
        for k in range(n_points):
            if k != j:
                coeffs[j] *= (0.0 - nodes[k]) / (nodes[j] - nodes[k])

    print(f'  {spatial_order}阶插值 ({n_points}点):')
    for k in range(n_points):
        print(f'    节点 {nodes[k]:+.1f}*Delta: w = {coeffs[k]:+.10f}')
    print(f'    系数和 = {np.sum(coeffs):.15f}')

    return coeffs, M


def fdtd_elastic_bottom(spatial_order=2,
                        force_device=None,
                        Rmax_override=None,
                        bottom_extra_override=None,
                        Delta_override=None,
                        L_override=None,
                        f0_override=None,
                        benchmark=False,
                        disable_plot=False,
                        disable_save=False,
                        Nt_limit=0,
                        case_name='',
                        verbose=True):
    """
    柱坐标FDTD声场计算 - 弹性海底版本 V8 (SLS 黏弹性衰减)

    [V8-BENCH] 新增参数:
      force_device          torch.device 或 None;None=全局自动
      Rmax_override         覆盖 FDTD_RMAX
      bottom_extra_override 覆盖 FDTD_BOTTOM_EXTRA
      Delta_override        覆盖 FDTD_DELTA
      L_override            覆盖 FDTD_SLS_L
      f0_override           覆盖 FDTD_F0
      benchmark             True=只测主循环耗时,跳过 TL/绘图/保存
      disable_plot/save     功能开关(benchmark 下自动为 True)
      Nt_limit              >0 时裁剪 Nt
      case_name             benchmark 输出标签
      verbose               是否打印详细进度;benchmark 应设 False 以免 I/O 拖慢计时
    """

    # ======== device / dtype(函数级局部变量,嵌套函数通过闭包自动捕获)========
    if force_device is not None:
        device = force_device
    else:
        device = _GLOBAL_DEVICE
    device_str = device.type

    # benchmark 模式下默认关掉 plot 和 save
    if benchmark:
        disable_plot = True
        disable_save = True

    # 用 with 包裹整个函数体,实现 verbose=False 时静默
    with _quiet_if(not verbose):
        return _fdtd_elastic_bottom_impl(
            spatial_order=spatial_order,
            device=device,
            device_str=device_str,
            Rmax_override=Rmax_override,
            bottom_extra_override=bottom_extra_override,
            Delta_override=Delta_override,
            L_override=L_override,
            f0_override=f0_override,
            benchmark=benchmark,
            disable_plot=disable_plot,
            disable_save=disable_save,
            Nt_limit=Nt_limit,
            case_name=case_name,
            verbose=verbose,
        )


def _fdtd_elastic_bottom_impl(spatial_order, device, device_str,
                               Rmax_override, bottom_extra_override, Delta_override,
                               L_override, f0_override,
                               benchmark, disable_plot, disable_save,
                               Nt_limit, case_name, verbose):
    """实际实现(被 fdtd_elastic_bottom 包一层 silenced print 上下文)"""

    print('=' * 70)
    print('  FDTD柱坐标浅海声传播 - 弹性海底 + CFS-PML  [V8-SLS 黏弹性]')
    print('=' * 70)
    print()

    # ==================== 验证阶数 ====================
    if spatial_order % 2 != 0 or spatial_order < 2 or spatial_order > 8:
        raise ValueError('spatial_order必须是2, 4, 6, 8之一！')

    print(f'【空间精度】{spatial_order}阶有限差分')
    print()

    # ==================== 物理参数 ====================
    c_w = 1500.0
    rho_w = 1000.0
    H = 100.0

    cp_b = float(os.environ.get('FDTD_CP_B', '1800.0'))
    cs_b = float(os.environ.get('FDTD_CS_B', '600'))
    rho_b = 1800.0
    alpha_p_dB = float(os.environ.get('FDTD_ALPHA_P_DB', '0.5'))
    alpha_s_dB = float(os.environ.get('FDTD_ALPHA_S_DB', '1'))

    # [V8 SLS] 衰减模型选择
    atten_model = os.environ.get('FDTD_ATTEN_MODEL', 'sls').lower()
    if atten_model not in ('sls', 'maxwell'):
        raise ValueError(f"FDTD_ATTEN_MODEL 必须是 'sls' 或 'maxwell'，当前 = {atten_model}")
    sls_L = L_override if L_override is not None else int(os.environ.get('FDTD_SLS_L', '3'))
    sls_band_ratio = float(os.environ.get('FDTD_SLS_BAND', '3.0'))

    f0 = f0_override if f0_override is not None else float(os.environ.get('FDTD_F0', '30.0'))
    zs = 80.0
    Ncyc = 10

    Delta = Delta_override if Delta_override is not None else float(os.environ.get('FDTD_DELTA', '1'))
    dr = Delta
    dz = Delta
    Rmax = Rmax_override if Rmax_override is not None else float(os.environ.get('FDTD_RMAX', '8000.0'))
    Npml = int(os.environ.get('FDTD_NPML', '100'))

    # [V8] 弹性模量（Maxwell 和 SLS 分支都要用；SLS 会在后面做校准）
    mu_b = rho_b * cs_b ** 2
    lambda_b = rho_b * cp_b ** 2 - 2 * mu_b
    lambda_w = rho_w * c_w ** 2
    mu_w = 0.0

    print(f'【海水参数】 c = {c_w} m/s, rho = {rho_w} kg/m3')
    print(f'【弹性海底】 cp = {cp_b} m/s, cs = {cs_b} m/s, rho = {rho_b} kg/m3')
    print(f'           lambda = {lambda_b:.2e} Pa, mu = {mu_b:.2e} Pa')
    print(f'           alpha_p = {alpha_p_dB} dB/lambda, alpha_s = {alpha_s_dB} dB/lambda')
    print(f'【衰减模型】 {atten_model.upper()}'
          + (f' (L = {sls_L}, 频带半宽 {sls_band_ratio})' if atten_model == 'sls' else ''))
    print()

    # ==================== 差分系数 ====================
    if spatial_order == 2:
        coef = torch.tensor([1.0], device=device, dtype=dtype)
        pad = 1
    elif spatial_order == 4:
        coef = torch.tensor([9 / 8, -1 / 24], device=device, dtype=dtype)
        pad = 2
    elif spatial_order == 6:
        coef = torch.tensor([75 / 64, -25 / 384, 3 / 640], device=device, dtype=dtype)
        pad = 3
    else:
        coef = torch.tensor([1225 / 1024, -245 / 3072, 49 / 5120, -5 / 7168], device=device, dtype=dtype)
        pad = 4

    num_coef = len(coef)

    # ==================== 高阶插值系数 ====================
    print(f'【vr/r 插值系数】')
    interp_coeffs_np, interp_M = compute_lagrange_interp_coeffs(spatial_order)
    interp_coeffs = torch.tensor(interp_coeffs_np, device=device, dtype=dtype)
    n_interp = len(interp_coeffs)
    print()

    # ==================== 时间步长 ====================
    cmax = max(c_w, cp_b)
    CFL = {2: 0.60, 4: 0.50, 6: 0.45, 8: 0.40}[spatial_order]
    dt = CFL * Delta / (cmax * np.sqrt(2))

    print(f'【稳定性参数】 CFL = {CFL}, dt = {dt:.2e} s')
    print()

    # ==================== [V8 SLS] SLS 参数计算与弛豫/未弛豫模量 ====================
    # 必须在介质场构建之前完成，因为 lambda_b, mu_b 可能被 SLS 校准覆盖
    sls_active = (atten_model == 'sls') and (alpha_p_dB > 0 or alpha_s_dB > 0)

    # 默认（无 SLS 或 Maxwell 时）：未弛豫 = 弛豫（没意义）
    lambda_b_u = lambda_b
    mu_b_u = mu_b
    lambda_b_unrel = lambda_b  # 保留副本，给代码里用
    mu_b_unrel = mu_b
    tau_sigma_np = None
    Y_P_np = None
    Y_S_np = None
    A_np = None
    B_np = None
    T_P = 0.0
    T_S = 0.0

    if sls_active:
        print('=' * 70)
        print('  [V8 SLS] 计算 SLS 黏弹性参数')
        print('=' * 70)
        Q_p = db_per_wavelength_to_Q(alpha_p_dB) if alpha_p_dB > 0 else np.inf
        Q_s = db_per_wavelength_to_Q(alpha_s_dB) if alpha_s_dB > 0 else np.inf
        print(f'  α_p = {alpha_p_dB} dB/λ → Q_p = {Q_p:.3f}')
        print(f'  α_s = {alpha_s_dB} dB/λ → Q_s = {Q_s:.3f}')

        if np.isinf(Q_p) or np.isinf(Q_s):
            raise ValueError("SLS 模式下 P/S 都必须有衰减；若要无衰减请设 α=0 且用 ATTEN_MODEL=maxwell")

        sls_dict = compute_sls_params(Q_p, Q_s, f0, sls_L,
                                       band_ratio=sls_band_ratio, verbose=True)
        tau_sigma_np = sls_dict['tau_sigma']
        Y_P_np = sls_dict['Y_P']
        Y_S_np = sls_dict['Y_S']

        # Reference-frequency 校准（§3.4）
        pi_b_relaxed = calibrate_relaxed_modulus(cp_b, rho_b, tau_sigma_np, Y_P_np, f0)
        mu_b_relaxed = calibrate_relaxed_modulus(cs_b, rho_b, tau_sigma_np, Y_S_np, f0)
        lambda_b_relaxed = pi_b_relaxed - 2 * mu_b_relaxed
        print(f'  校准后海底弛豫模量（§3.4）:')
        print(f'    π_R = {pi_b_relaxed:.4e} Pa (vs ρc_p² = {rho_b*cp_b**2:.4e}, '
              f'偏差 {(pi_b_relaxed/(rho_b*cp_b**2)-1)*100:+.3f}%)')
        print(f'    μ_R = {mu_b_relaxed:.4e} Pa (vs ρc_s² = {rho_b*cs_b**2:.4e}, '
              f'偏差 {(mu_b_relaxed/(rho_b*cs_b**2)-1)*100:+.3f}%)')
        print(f'  (校准使 f₀={f0}Hz 处实际相速度 = 用户输入 cp_b/cs_b)')

        # 未弛豫模量
        T_P = float(np.sum(Y_P_np))
        T_S = float(np.sum(Y_S_np))
        pi_b_u_val = pi_b_relaxed * (1.0 + T_P)
        mu_b_u_val = mu_b_relaxed * (1.0 + T_S)
        lambda_b_u_val = pi_b_u_val - 2 * mu_b_u_val
        print(f'  未弛豫模量（高频极限）:')
        print(f'    π_u = {pi_b_u_val:.4e} Pa (T^P = {T_P*100:.3f}%)')
        print(f'    μ_u = {mu_b_u_val:.4e} Pa (T^S = {T_S*100:.3f}%)')

        # 更新 Lamé 常数：介质场将使用校准后的**弛豫**模量
        lambda_b = lambda_b_relaxed
        mu_b = mu_b_relaxed
        lambda_b_unrel = lambda_b_u_val
        mu_b_unrel = mu_b_u_val

        # 半隐式系数
        A_np, B_np = compute_semi_implicit_coeffs(tau_sigma_np, dt)
        print(f'  半隐式 A/B 系数（{sls_L} 个机制, dt={dt:.3e}）:')
        for l in range(sls_L):
            print(f'    ℓ={l}: τ_σ={tau_sigma_np[l]:.3e} s, '
                  f'A={A_np[l]:+.6f}, B={B_np[l]:.3e}, |A|<1: {abs(A_np[l])<1}')
        print()
    elif atten_model == 'maxwell':
        print(f'【衰减模型】 MAXWELL 单松弛（与 V7 一致），使用 α_p, α_s [dB/λ] 直接嵌入应力更新')
        print()
    else:
        print(f'【衰减模型】 无衰减')
        print()

    # ==================== 网格划分 ====================
    bottom_extra = (bottom_extra_override if bottom_extra_override is not None
                    else float(os.environ.get('FDTD_BOTTOM_EXTRA', '200.0')))
    rmax = Rmax + Npml * dr
    zmax = H + bottom_extra + Npml * dz

    NRt = round(rmax / dr) + 1
    NZt = round(zmax / dz) + 1
    NZw = int(round(H / dz))

    is_ = 0
    js = int(round(zs / dz))

    print(f'【网格信息】')
    print(f'  网格: {NRt}x{NZt}点, 总 = {NRt * NZt / 1e4:.2f} 万')
    print(f'  水深网格: NZw = {NZw} (H = {H}m)')
    print(f'  声源位置: is = {is_} (r=0m), js = {js} (z={js * dz:.0f}m)')
    print()

    # ==================== 介质参数场 ====================
    lam_field = torch.ones((NRt, NZt), device=device, dtype=dtype) * lambda_b
    lam_field[:, :NZw + 1] = lambda_w
    mu_field = torch.ones((NRt, NZt), device=device, dtype=dtype) * mu_b
    mu_field[:, :NZw + 1] = 0.0
    rho_field = torch.ones((NRt, NZt), device=device, dtype=dtype) * rho_b
    rho_field[:, :NZw + 1] = rho_w

    alpha_p_field = torch.zeros((NRt, NZt), device=device, dtype=dtype)
    alpha_s_field = torch.zeros((NRt, NZt), device=device, dtype=dtype)
    if alpha_p_dB > 0:
        alpha_p_field[:, NZw + 1:] = alpha_p_dB * f0 / 8.6859
    if alpha_s_dB > 0:
        alpha_s_field[:, NZw + 1:] = alpha_s_dB * f0 / 8.6859

    # ==================== CFS-PML参数 ====================
    m_pml = 3
    kappa_max = 8.0
    alpha_pml_max = 2 * np.pi * f0
    R_err = 1e-8

    sigma_max_r = (m_pml + 1) * cmax * np.log(1 / R_err) / (2 * Npml * dr)
    sigma_max_z = (m_pml + 1) * cmax * np.log(1 / R_err) / (2 * Npml * dz)

    sigma_r = torch.zeros(NRt, device=device, dtype=dtype)
    kappa_r = torch.ones(NRt, device=device, dtype=dtype)
    alpha_r_pml = torch.zeros(NRt, device=device, dtype=dtype)
    sigma_r_half = torch.zeros(NRt, device=device, dtype=dtype)
    kappa_r_half = torch.ones(NRt, device=device, dtype=dtype)
    alpha_r_pml_half = torch.zeros(NRt, device=device, dtype=dtype)

    sigma_z = torch.zeros(NZt, device=device, dtype=dtype)
    kappa_z = torch.ones(NZt, device=device, dtype=dtype)
    alpha_z_pml = torch.zeros(NZt, device=device, dtype=dtype)
    sigma_z_half = torch.zeros(NZt, device=device, dtype=dtype)
    kappa_z_half = torch.ones(NZt, device=device, dtype=dtype)
    alpha_z_pml_half = torch.zeros(NZt, device=device, dtype=dtype)

    i0_right = NRt - Npml
    pml_thickness_r = max(NRt - 1 - i0_right, 1)
    for i in range(i0_right, NRt):
        x = (i - i0_right) / pml_thickness_r
        sigma_r[i] = sigma_max_r * (x ** m_pml)
        kappa_r[i] = 1 + (kappa_max - 1) * (x ** m_pml)
        alpha_r_pml[i] = alpha_pml_max * (1 - x)
        x_half = min((i - i0_right + 0.5) / pml_thickness_r, 1.0)
        sigma_r_half[i] = sigma_max_r * (x_half ** m_pml)
        kappa_r_half[i] = 1 + (kappa_max - 1) * (x_half ** m_pml)
        alpha_r_pml_half[i] = alpha_pml_max * (1 - x_half)

    j0_bottom = NZt - Npml
    pml_thickness_z = max(NZt - 1 - j0_bottom, 1)
    for j in range(j0_bottom, NZt):
        x = (j - j0_bottom) / pml_thickness_z
        sigma_z[j] = sigma_max_z * (x ** m_pml)
        kappa_z[j] = 1 + (kappa_max - 1) * (x ** m_pml)
        alpha_z_pml[j] = alpha_pml_max * (1 - x)
        x_half = min((j - j0_bottom + 0.5) / pml_thickness_z, 1.0)
        sigma_z_half[j] = sigma_max_z * (x_half ** m_pml)
        kappa_z_half[j] = 1 + (kappa_max - 1) * (x_half ** m_pml)
        alpha_z_pml_half[j] = alpha_pml_max * (1 - x_half)

    eps = 1e-30
    b_r = torch.exp(-(sigma_r / kappa_r + alpha_r_pml) * dt)
    a_r = (sigma_r * (b_r - 1)) / ((sigma_r + kappa_r * alpha_r_pml) * kappa_r + eps)
    b_z = torch.exp(-(sigma_z / kappa_z + alpha_z_pml) * dt)
    a_z = (sigma_z * (b_z - 1)) / ((sigma_z + kappa_z * alpha_z_pml) * kappa_z + eps)
    b_r_half = torch.exp(-(sigma_r_half / kappa_r_half + alpha_r_pml_half) * dt)
    a_r_half = (sigma_r_half * (b_r_half - 1)) / (
            (sigma_r_half + kappa_r_half * alpha_r_pml_half) * kappa_r_half + eps)
    b_z_half = torch.exp(-(sigma_z_half / kappa_z_half + alpha_z_pml_half) * dt)
    a_z_half = (sigma_z_half * (b_z_half - 1)) / (
            (sigma_z_half + kappa_z_half * alpha_z_pml_half) * kappa_z_half + eps)

    # ==================== 预计算 ====================
    rho_vr = 0.5 * (rho_field[:-1, :] + rho_field[1:, :])
    rho_vz = 0.5 * (rho_field[:, :-1] + rho_field[:, 1:])

    r_for_p = torch.arange(NRt, device=device, dtype=dtype) * Delta
    r_for_p[0] = 1.0
    r_for_vr = (torch.arange(NRt - 1, device=device, dtype=dtype) + 0.5) * Delta

    # ==================== 声源（支持 sine / ricker 两种） ====================
    source_type = os.environ.get('FDTD_SOURCE_TYPE', 'ricker').lower()
    if source_type not in ('sine', 'ricker'):
        raise ValueError(f"FDTD_SOURCE_TYPE 必须是 'sine' 或 'ricker'，当前 = {source_type}")

    bb_tail_default = '1.0' if source_type == 'ricker' else '0.5'
    bb_tail = float(os.environ.get('FDTD_BB_TAIL', bb_tail_default))

    _full_modal = int(os.environ.get('FDTD_FULL_MODAL', '0'))

    if source_type == 'sine':
        # 10 周期正弦（与论文 §1.7 公式 27 一致）
        Tp = Ncyc / f0
        if _full_modal and cs_b > 0:
            c_scholte = cs_b * 0.88
            t_end = Rmax / c_scholte + Tp + bb_tail
            print('  【模式】完整模态（含Scholte波）', flush=True)
        else:
            t_end = Rmax / c_w + Tp + bb_tail
            print('  【模式】水中声场对比模式', flush=True)
        Nt = round(t_end / dt) + 1

        t_arr_np = np.arange(Nt) * dt
        source_amplitude = 2.2
        src_np = np.zeros(Nt)
        on = t_arr_np <= Tp
        src_np[on] = source_amplitude * np.sin(2 * np.pi * f0 * t_arr_np[on])

        print(f'【声源】 10周期正弦, f0 = {f0} Hz, Tp = {Tp:.3f}s')
        print(f'       振幅 = {source_amplitude}, t_end = {t_end:.3f}s, Nt = {Nt}')
    else:
        # Ricker 小波（宽带，用于 SLS 独特能力验证）
        # r(t) = A · (1 - 2π²fp²(t-td)²) · exp(-π²fp²(t-td)²)
        fp = float(os.environ.get('FDTD_RICKER_FP', '15'))
        delay_factor = float(os.environ.get('FDTD_RICKER_DELAY', '1.2'))
        t_delay = delay_factor / fp
        Tp = 2.0 * t_delay    # 主能量窗口
        if _full_modal and cs_b > 0:
            c_scholte = cs_b * 0.88
            t_end = Rmax / c_scholte + Tp + bb_tail
            print('  【模式】完整模态（含Scholte波）', flush=True)
        else:
            t_end = Rmax / c_w + Tp + bb_tail
            print('  【模式】水中声场对比模式', flush=True)
        Nt = round(t_end / dt) + 1

        t_arr_np = np.arange(Nt) * dt
        source_amplitude = 2.2
        arg = (np.pi * fp * (t_arr_np - t_delay)) ** 2
        src_np = source_amplitude * (1.0 - 2.0 * arg) * np.exp(-arg)
        src_np[t_arr_np > 5.0 * t_delay] = 0.0  # 干净清零

        print(f'【声源】 Ricker 宽带, fp = {fp:.1f} Hz, t_delay = {t_delay*1000:.2f} ms')
        print(f'       主能量窗口 = {Tp*1000:.1f} ms, 振幅 = {source_amplitude}, '
              f't_end = {t_end:.3f}s, Nt = {Nt}')

    src = torch.tensor(src_np, device=device, dtype=dtype)
    # 存档用：供 SCOOTER 端用同一个 S(f) 做合成
    src_save_np = src_np.copy()
    t_src_save_np = t_arr_np.copy()

    # ==================== 录音降采样 ====================
    rec_oversample = float(os.environ.get('FDTD_REC_OVERSAMPLE', '10'))
    fs_full = 1.0 / dt
    rec_skip = max(1, int(round(fs_full / (rec_oversample * f0))))
    fs_rec = fs_full / rec_skip

    # [V8-BENCH] benchmark 快速验证: 截断 Nt
    if Nt_limit and Nt_limit > 0 and Nt_limit < Nt:
        print(f'  [BENCHMARK] Nt {Nt} -> {Nt_limit} (按 Nt_limit 截断,仅快速验证流程用)')
        Nt = Nt_limit
        # 同步截断声源序列
        if len(src) > Nt:
            src = src[:Nt]

    Nt_rec = (Nt - 1) // rec_skip + 1

    print(f'【录音优化】')
    print(f'  FDTD采样率 = {fs_full:.0f} Hz, 录音采样率 = {fs_rec:.0f} Hz')
    print(f'  录音间隔 = 每{rec_skip}步录1次, 录音总步数 = {Nt_rec} (原{Nt}步)')
    print()

    # ==================== 扩展数组 ====================
    NRe = NRt + 2 * pad
    NZe = NZt + 2 * pad

    vr = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()
    vz = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()
    srr = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()
    szz = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()
    spp = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()
    srz = torch.zeros((NRe, NZe), device=device, dtype=dtype).contiguous()

    mem_dvr_dr = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dvz_dz = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dvr_dz = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dvz_dr = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dsrr_dr = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dsrz_dz = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dsrz_dr = torch.zeros((NRe, NZe), device=device, dtype=dtype)
    mem_dszz_dz = torch.zeros((NRe, NZe), device=device, dtype=dtype)

    def ext2d(arr):
        out = torch.zeros((NRe, NZe), device=device, dtype=dtype)
        out[pad:pad + arr.shape[0], pad:pad + arr.shape[1]] = arr
        return out

    lam_ext = ext2d(lam_field)
    mu_ext = ext2d(mu_field)
    rho_ext = ext2d(rho_field)
    alpha_p_ext = ext2d(alpha_p_field)
    alpha_s_ext = ext2d(alpha_s_field)
    lam2mu_ext = lam_ext + 2 * mu_ext

    # ==================== [V8 SLS] 未弛豫模量场 + Y 场 + 记忆变量 ====================
    if sls_active:
        # 未弛豫 Lamé 场（海水区域退化为弛豫模量 = ρ·c²）
        lam_u_field = torch.ones((NRt, NZt), device=device, dtype=dtype) * lambda_b_unrel
        lam_u_field[:, :NZw + 1] = lambda_w   # 水层无衰减，未弛豫=弛豫
        mu_u_field = torch.ones((NRt, NZt), device=device, dtype=dtype) * mu_b_unrel
        mu_u_field[:, :NZw + 1] = 0.0         # 水层 μ=0
        lam2mu_u_field = lam_u_field + 2 * mu_u_field

        lam_u_ext = ext2d(lam_u_field)
        mu_u_ext = ext2d(mu_u_field)
        lam2mu_u_ext = lam_u_ext + 2 * mu_u_ext

        # Y_P, Y_S 场：shape [L, NRe, NZe]，水层置零
        Y_P_field = torch.zeros((sls_L, NRt, NZt), device=device, dtype=dtype)
        Y_S_field = torch.zeros((sls_L, NRt, NZt), device=device, dtype=dtype)
        for l in range(sls_L):
            Y_P_field[l, :, NZw + 1:] = float(Y_P_np[l])
            Y_S_field[l, :, NZw + 1:] = float(Y_S_np[l])

        Y_P_ext = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)
        Y_S_ext = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)
        for l in range(sls_L):
            Y_P_ext[l] = ext2d(Y_P_field[l])
            Y_S_ext[l] = ext2d(Y_S_field[l])

        # 记忆变量（4 类，每类 L 个机制）
        m_rr = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)
        m_pp = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)
        m_zz = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)
        m_rz = torch.zeros((sls_L, NRe, NZe), device=device, dtype=dtype)

        # 半隐式系数 (shape [L], 广播到二维)
        A_sls = torch.tensor(A_np, device=device, dtype=dtype)    # shape [L]
        B_sls = torch.tensor(B_np, device=device, dtype=dtype)    # shape [L]
        tau_sigma_t = torch.tensor(tau_sigma_np, device=device, dtype=dtype)

        print(f'  [V8 SLS] 已分配记忆变量: 4 × {sls_L} × {NRe}×{NZe} float32, '
              f'约 {4*sls_L*NRe*NZe*4/1024/1024:.1f} MB')
    else:
        # 不激活 SLS 时，分配最小占位以避免 if 分支过多
        lam_u_ext = lam_ext
        mu_u_ext = mu_ext
        lam2mu_u_ext = lam2mu_ext
        Y_P_ext = None
        Y_S_ext = None
        m_rr = m_pp = m_zz = m_rz = None
        A_sls = B_sls = tau_sigma_t = None

    rho_vr_ext = torch.ones((NRe, NZe), device=device, dtype=dtype) * rho_w
    rho_vr_ext[pad:pad + NRt - 1, pad:pad + NZt] = rho_vr
    rho_vz_ext = torch.ones((NRe, NZe), device=device, dtype=dtype) * rho_w
    rho_vz_ext[pad:pad + NRt, pad:pad + NZt - 1] = rho_vz

    r_p_ext = torch.ones(NRe, device=device, dtype=dtype)
    r_p_ext[pad:pad + NRt] = r_for_p
    r_vr_ext = torch.ones(NRe, device=device, dtype=dtype)
    r_vr_ext[pad:pad + NRt - 1] = r_for_vr

    def ext_bk_r(arr):
        out = torch.ones(NRe, device=device, dtype=dtype)
        out[pad:pad + NRt] = arr
        return out.view(-1, 1).expand(-1, NZe)

    def ext_a_r(arr):
        out = torch.zeros(NRe, device=device, dtype=dtype)
        out[pad:pad + NRt] = arr
        return out.view(-1, 1).expand(-1, NZe)

    def ext_bk_z(arr):
        out = torch.ones(NZe, device=device, dtype=dtype)
        out[pad:pad + NZt] = arr
        return out.view(1, -1).expand(NRe, -1)

    def ext_a_z(arr):
        out = torch.zeros(NZe, device=device, dtype=dtype)
        out[pad:pad + NZt] = arr
        return out.view(1, -1).expand(NRe, -1)

    b_r_m = ext_bk_r(b_r);
    a_r_m = ext_a_r(a_r);
    k_r_m = ext_bk_r(kappa_r)
    b_z_m = ext_bk_z(b_z);
    a_z_m = ext_a_z(a_z);
    k_z_m = ext_bk_z(kappa_z)
    b_rh_m = ext_bk_r(b_r_half);
    a_rh_m = ext_a_r(a_r_half);
    k_rh_m = ext_bk_r(kappa_r_half)
    b_zh_m = ext_bk_z(b_z_half);
    a_zh_m = ext_a_z(a_z_half);
    k_zh_m = ext_bk_z(kappa_z_half)

    is_ext = is_ + pad
    js_ext = js + pad
    jintf = NZw + pad

    # ==================== 接收器 ====================
    zrec = [20, 80]
    jrec = [int(round(z / dz)) + pad for z in zrec]

    NR_physical = int(round(Rmax / dr))
    rec_stride = max(1, int(round(2 / Delta)))
    irec = list(range(1 + pad, NR_physical + pad, rec_stride))
    rrec_save = np.array([(i - pad) * dr for i in irec])
    Nrec = len(irec)

    prec = torch.zeros((Nrec, len(zrec), Nt_rec), device=device, dtype=dtype)

    i_ref = int(round(1.0 / Delta)) + pad
    j_ref = js_ext
    prec_ref = torch.zeros(Nt_rec, device=device, dtype=dtype)

    _rec_mem_MB = Nrec * len(zrec) * Nt_rec * 4 / 1e6
    print(f'【录音显存】{_rec_mem_MB:.1f} MB')

    # ==================== 【新增】单点高采样率波形录制 ====================
    waveform_r = float(os.environ.get('FDTD_WAVEFORM_R', '5000.0'))  # 记录距离 m
    waveform_z = 80.0  # 与声源同深，和论文 §2.2 一致
    # [V8-BENCH] benchmark 模式下,若 waveform_r 超出物理域则自动夹紧
    if benchmark and waveform_r >= Rmax:
        waveform_r = max(Delta * 2, Rmax * 0.5)
        print(f'[BENCHMARK] waveform_r 夹紧到 {waveform_r:.1f} m (避免越界)')
    i_wf = int(round(waveform_r / dr)) + pad
    j_wf = int(round(waveform_z / dz)) + pad
    wf_rec = torch.zeros(Nt_rec, device=device, dtype=dtype)          # 降采样录波
    _wf_full = int(os.environ.get('FDTD_WF_FULL', '0'))
    if _wf_full:
        wf_full = torch.zeros(Nt, device=device, dtype=dtype)         # 全采样率录波
        print(f'【时域波形】全采样率记录 @ r={waveform_r}m, z={waveform_z}m')
    else:
        wf_full = None
        print(f'【时域波形】降采样记录 @ r={waveform_r}m, z={waveform_z}m '
              f'(fs = {1.0/(rec_skip*dt):.0f} Hz)')
    print()

    # ==================== 索引范围 ====================
    i1_vr, i2_vr = pad, pad + NRt - 1
    j1_vr, j2_vr = pad, pad + NZt
    i1_vz, i2_vz = pad, pad + NRt
    j1_vz, j2_vz = pad, pad + NZt - 1
    i1_s, i2_s = pad + 1, pad + NRt - 1
    j1_s, j2_s = pad + 1, pad + NZt - 1
    i1_srz, i2_srz = pad, pad + NRt - 1
    j1_srz, j2_srz = pad, pad + NZt - 1

    j_range_r0 = torch.arange(j1_s, j2_s, device=device, dtype=torch.long)

    # ==================== ghost闭合 ====================
    def ghost_stress():
        srr[:, pad] = 0.0;
        szz[:, pad] = 0.0;
        spp[:, pad] = 0.0;
        srz[:, pad] = 0.0
        srr[:pad, :] = srr[pad + 1:2 * pad + 1, :].flip(0)
        szz[:pad, :] = szz[pad + 1:2 * pad + 1, :].flip(0)
        spp[:pad, :] = spp[pad + 1:2 * pad + 1, :].flip(0)
        srz[:pad, :] = -srz[pad:2 * pad, :].flip(0)
        srr[:, :pad] = -srr[:, pad + 1:2 * pad + 1].flip(1)
        szz[:, :pad] = -szz[:, pad + 1:2 * pad + 1].flip(1)
        spp[:, :pad] = -spp[:, pad + 1:2 * pad + 1].flip(1)
        srz[:, :pad] = -srz[:, pad:2 * pad].flip(1)
        srr[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0;
        szz[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0
        spp[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0;
        srz[pad + NRt - 2:pad + NRt - 2 + pad, :] = 0.0
        srr[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0;
        szz[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0
        spp[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0;
        srz[:, pad + NZt - 2:pad + NZt - 2 + pad] = 0.0

    def ghost_v():
        vr[:pad, :] = -vr[pad:2 * pad, :].flip(0)
        vz[:pad, :] = vz[pad + 1:2 * pad + 1, :].flip(0)
        vz[:, :pad] = vz[:, pad:2 * pad].flip(1)
        vr[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0;
        vz[pad + NRt:pad + NRt + pad, :] = 0.0
        vr[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0;
        vz[:, pad + NZt - 2:pad + NZt - 2 + pad] = 0.0

    # ==================== 预计算 ====================
    mu_at_srz_pre = 0.5 * (mu_ext[i1_srz:i2_srz, j1_srz:j2_srz] +
                           mu_ext[i1_srz:i2_srz, j1_srz + 1:j2_srz + 1]).contiguous()
    mu_at_srz_pre[:, NZw] = 0.0

    as_at_srz_pre = 0.5 * (alpha_s_ext[i1_srz:i2_srz, j1_srz:j2_srz] +
                           alpha_s_ext[i1_srz:i2_srz, j1_srz + 1:j2_srz + 1]).contiguous()

    # ==================== 预缓存PML切片 ====================
    _pml_vr_b_rh = b_rh_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _pml_vr_a_rh = a_rh_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _pml_vr_k_rh = k_rh_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _pml_vr_b_z = b_z_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _pml_vr_a_z = a_z_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _pml_vr_k_z = k_z_m[i1_vr:i2_vr, j1_vr:j2_vr]
    _mem_dsrr_dr_vr = mem_dsrr_dr[i1_vr:i2_vr, j1_vr:j2_vr]
    _mem_dsrz_dz_vr = mem_dsrz_dz[i1_vr:i2_vr, j1_vr:j2_vr]
    _rho_vr_sl = rho_vr_ext[i1_vr:i2_vr, j1_vr:j2_vr]

    _pml_vz_b_r = b_r_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _pml_vz_a_r = a_r_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _pml_vz_k_r = k_r_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _pml_vz_b_zh = b_zh_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _pml_vz_a_zh = a_zh_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _pml_vz_k_zh = k_zh_m[i1_vz:i2_vz, j1_vz:j2_vz]
    _mem_dsrz_dr_vz = mem_dsrz_dr[i1_vz:i2_vz, j1_vz:j2_vz]
    _mem_dszz_dz_vz = mem_dszz_dz[i1_vz:i2_vz, j1_vz:j2_vz]
    _rho_vz_sl = rho_vz_ext[i1_vz:i2_vz, j1_vz:j2_vz]

    _pml_s_b_r = b_r_m[i1_s:i2_s, j1_s:j2_s]
    _pml_s_a_r = a_r_m[i1_s:i2_s, j1_s:j2_s]
    _pml_s_k_r = k_r_m[i1_s:i2_s, j1_s:j2_s]
    _pml_s_b_z = b_z_m[i1_s:i2_s, j1_s:j2_s]
    _pml_s_a_z = a_z_m[i1_s:i2_s, j1_s:j2_s]
    _pml_s_k_z = k_z_m[i1_s:i2_s, j1_s:j2_s]
    _mem_dvr_dr_s = mem_dvr_dr[i1_s:i2_s, j1_s:j2_s]
    _mem_dvz_dz_s = mem_dvz_dz[i1_s:i2_s, j1_s:j2_s]

    _pml_srz_b_zh = b_zh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _pml_srz_a_zh = a_zh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _pml_srz_k_zh = k_zh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _pml_srz_b_rh = b_rh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _pml_srz_a_rh = a_rh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _pml_srz_k_rh = k_rh_m[i1_srz:i2_srz, j1_srz:j2_srz]
    _mem_dvr_dz_srz = mem_dvr_dz[i1_srz:i2_srz, j1_srz:j2_srz]
    _mem_dvz_dr_srz = mem_dvz_dr[i1_srz:i2_srz, j1_srz:j2_srz]

    _lam_s = lam_ext[i1_s:i2_s, j1_s:j2_s]
    _lam2mu_s = lam2mu_ext[i1_s:i2_s, j1_s:j2_s]
    _ap_s = alpha_p_ext[i1_s:i2_s, j1_s:j2_s]

    # [V8 SLS] 应力位置 (r, z centered) 处的未弛豫模量和 Y 场切片
    if sls_active:
        _lam_u_s = lam_u_ext[i1_s:i2_s, j1_s:j2_s].contiguous()
        _lam2mu_u_s = lam2mu_u_ext[i1_s:i2_s, j1_s:j2_s].contiguous()
        _mu_s = mu_ext[i1_s:i2_s, j1_s:j2_s].contiguous()       # 弛豫 μ（用于记忆变量源项）
        _pi_s = _lam2mu_s                                         # π = λ + 2μ（弛豫）
        _Y_P_s = Y_P_ext[:, i1_s:i2_s, j1_s:j2_s].contiguous()   # shape [L, nR, nZ]
        _Y_S_s = Y_S_ext[:, i1_s:i2_s, j1_s:j2_s].contiguous()
        _m_rr_s = m_rr[:, i1_s:i2_s, j1_s:j2_s]                 # 视图（可就地修改）
        _m_pp_s = m_pp[:, i1_s:i2_s, j1_s:j2_s]
        _m_zz_s = m_zz[:, i1_s:i2_s, j1_s:j2_s]

        # σ_rz 位置（z 方向偏半格）：μ 需要做 0.5*(相邻两个 j 的平均)
        _mu_rz_pre = 0.5 * (mu_ext[i1_srz:i2_srz, j1_srz:j2_srz] +
                             mu_ext[i1_srz:i2_srz, j1_srz + 1:j2_srz + 1]).contiguous()
        _mu_rz_pre[:, NZw] = 0.0    # 海水层强制零
        _mu_u_rz_pre = 0.5 * (mu_u_ext[i1_srz:i2_srz, j1_srz:j2_srz] +
                               mu_u_ext[i1_srz:i2_srz, j1_srz + 1:j2_srz + 1]).contiguous()
        _mu_u_rz_pre[:, NZw] = 0.0
        _Y_S_rz_pre = 0.5 * (Y_S_ext[:, i1_srz:i2_srz, j1_srz:j2_srz] +
                              Y_S_ext[:, i1_srz:i2_srz, j1_srz + 1:j2_srz + 1]).contiguous()
        _Y_S_rz_pre[:, :, NZw] = 0.0
        _m_rz_srz = m_rz[:, i1_srz:i2_srz, j1_srz:j2_srz]

        # 把 A/B 系数广播成 [L, 1, 1] 便于与 [L, nR, nZ] 张量运算
        A_sls_b = A_sls.view(-1, 1, 1)
        B_sls_b = B_sls.view(-1, 1, 1)
        inv_tau_sigma_b = (1.0 / tau_sigma_t).view(-1, 1, 1)

    _r_vr_2d = r_vr_ext[i1_vr:i2_vr].view(-1, 1).expand(-1, j2_vr - j1_vr)
    _r_p_vz_2d = r_p_ext[i1_vz:i2_vz].view(-1, 1).expand(-1, j2_vz - j1_vz)
    _r_s_2d = r_p_ext[i1_s:i2_s].view(-1, 1).expand(-1, j2_s - j1_s)

    _vr_region = vr[i1_vr:i2_vr, j1_vr:j2_vr]
    _vz_region = vz[i1_vz:i2_vz, j1_vz:j2_vz]
    _srr_s = srr[i1_s:i2_s, j1_s:j2_s]
    _szz_s = szz[i1_s:i2_s, j1_s:j2_s]
    _spp_s = spp[i1_s:i2_s, j1_s:j2_s]
    _srz_srz = srz[i1_srz:i2_srz, j1_srz:j2_srz]

    # ==================== 差分缓冲区 ====================
    _buf_vr = torch.empty((i2_vr - i1_vr, j2_vr - j1_vr), device=device, dtype=dtype)
    _buf_vz = torch.empty((i2_vz - i1_vz, j2_vz - j1_vz), device=device, dtype=dtype)
    _buf_s = torch.empty((i2_s - i1_s, j2_s - j1_s), device=device, dtype=dtype)
    _buf_srz = torch.empty((i2_srz - i1_srz, j2_srz - j1_srz), device=device, dtype=dtype)
    _pml_vr = torch.empty_like(_buf_vr)
    _pml_vz = torch.empty_like(_buf_vz)
    _pml_s = torch.empty_like(_buf_s)
    _pml_srz = torch.empty_like(_buf_srz)

    # ==================== 差分函数 ====================
    def diff_forward_r(f, i1, i2, j1, j2, out):
        if spatial_order == 2:
            torch.sub(f[i1 + 1:i2 + 1, j1:j2], f[i1:i2, j1:j2], out=out)
        else:
            out.zero_()
            for k in range(num_coef):
                out.add_(coef[k] * (f[i1 + k + 1:i2 + k + 1, j1:j2] - f[i1 - k:i2 - k, j1:j2]))
        out.div_(Delta)
        return out

    def diff_backward_r(f, i1, i2, j1, j2, out):
        if spatial_order == 2:
            torch.sub(f[i1:i2, j1:j2], f[i1 - 1:i2 - 1, j1:j2], out=out)
        else:
            out.zero_()
            for k in range(num_coef):
                out.add_(coef[k] * (f[i1 + k:i2 + k, j1:j2] - f[i1 - 1 - k:i2 - 1 - k, j1:j2]))
        out.div_(Delta)
        return out

    def diff_forward_z(f, i1, i2, j1, j2, out):
        if spatial_order == 2:
            torch.sub(f[i1:i2, j1 + 1:j2 + 1], f[i1:i2, j1:j2], out=out)
        else:
            out.zero_()
            for k in range(num_coef):
                out.add_(coef[k] * (f[i1:i2, j1 + k + 1:j2 + k + 1] - f[i1:i2, j1 - k:j2 - k]))
        out.div_(Delta)
        return out

    def diff_backward_z(f, i1, i2, j1, j2, out):
        if spatial_order == 2:
            torch.sub(f[i1:i2, j1:j2], f[i1:i2, j1 - 1:j2 - 1], out=out)
        else:
            out.zero_()
            for k in range(num_coef):
                out.add_(coef[k] * (f[i1:i2, j1 + k:j2 + k] - f[i1:i2, j1 - 1 - k:j2 - 1 - k]))
        out.div_(Delta)
        return out

    @torch.jit.script
    def apply_pml(mem_slice: torch.Tensor, val: torch.Tensor,
                  b_slice: torch.Tensor, a_slice: torch.Tensor,
                  k_slice: torch.Tensor) -> torch.Tensor:
        mem_slice.mul_(b_slice).add_(a_slice * val)
        return val / k_slice + mem_slice

    # ==================== 主循环 ====================
    print('=' * 70)
    print(f'  开始{spatial_order}阶弹性海底FDTD计算 [V6]')
    print('=' * 70)
    print()

    if device_str == 'cuda':
        torch.cuda.empty_cache()

    print('  JIT编译中...', flush=True)
    try:
        jit_apply_pml = torch.jit.script(apply_pml)
        apply_pml = jit_apply_pml
        print('  torch.jit.script 已启用', flush=True)
    except Exception as e:
        print(f'  JIT不可用({e})', flush=True)

    _is_windows = (os.name == 'nt')
    if not _is_windows and int(torch.__version__.split('.')[0]) >= 2 and device_str == 'cuda':
        try:
            apply_pml = torch.compile(apply_pml, mode='reduce-overhead')
            print('  torch.compile 额外启用', flush=True)
        except Exception:
            pass

    if device_str == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()

    irec_t = torch.tensor(irec, device=device, dtype=torch.long)
    jrec_t = torch.tensor(jrec, device=device, dtype=torch.long)

    torch.set_grad_enabled(False)

    progress_every = max(1, int(os.environ.get('FDTD_PROGRESS_EVERY', '2000')))
    rec_idx = 0

    for n in range(Nt):
        # Step 1: ghost
        ghost_stress()

        # Step 2: 声源
        if n < len(src):
            srr[is_ext, js_ext] -= src[n]
            szz[is_ext, js_ext] -= src[n]
            spp[is_ext, js_ext] -= src[n]

        # Step 3: vr
        dsrr_dr = diff_forward_r(srr, i1_vr, i2_vr, j1_vr, j2_vr, _buf_vr)
        dsrr_dr_pml = apply_pml(_mem_dsrr_dr_vr, dsrr_dr, _pml_vr_b_rh, _pml_vr_a_rh, _pml_vr_k_rh)
        dsrz_dz = diff_backward_z(srz, i1_vr, i2_vr, j1_vr, j2_vr, _pml_vr)
        dsrz_dz_pml = apply_pml(_mem_dsrz_dz_vr, dsrz_dz, _pml_vr_b_z, _pml_vr_a_z, _pml_vr_k_z)
        srr_at_vr = 0.5 * (srr[i1_vr:i2_vr, j1_vr:j2_vr] + srr[i1_vr + 1:i2_vr + 1, j1_vr:j2_vr])
        spp_at_vr = 0.5 * (spp[i1_vr:i2_vr, j1_vr:j2_vr] + spp[i1_vr + 1:i2_vr + 1, j1_vr:j2_vr])
        cyl_term_vr = (srr_at_vr - spp_at_vr) / _r_vr_2d
        _vr_region.add_(dt / _rho_vr_sl * (dsrr_dr_pml + dsrz_dz_pml + cyl_term_vr))

        # Step 4: vz
        dsrz_dr = diff_backward_r(srz, i1_vz, i2_vz, j1_vz, j2_vz, _buf_vz)
        dsrz_dr_pml = apply_pml(_mem_dsrz_dr_vz, dsrz_dr, _pml_vz_b_r, _pml_vz_a_r, _pml_vz_k_r)
        dszz_dz = diff_forward_z(szz, i1_vz, i2_vz, j1_vz, j2_vz, _pml_vz)
        dszz_dz_pml = apply_pml(_mem_dszz_dz_vz, dszz_dz, _pml_vz_b_zh, _pml_vz_a_zh, _pml_vz_k_zh)
        srz_at_vz = 0.5 * (srz[i1_vz - 1:i2_vz - 1, j1_vz:j2_vz] + srz[i1_vz:i2_vz, j1_vz:j2_vz])
        cyl_term_vz = srz_at_vz / _r_p_vz_2d
        _vz_region.add_(dt / _rho_vz_sl * (dsrz_dr_pml + dszz_dz_pml + cyl_term_vz))

        # Step 5: ghost v
        ghost_v()

        # Step 6: sigma_rr, sigma_zz, sigma_pp
        # 【V6修复】高阶拉格朗日插值 vr → p 位置
        dvr_dr_val = diff_backward_r(vr, i1_s, i2_s, j1_s, j2_s, _buf_s)
        dvr_dr_pml = apply_pml(_mem_dvr_dr_s, dvr_dr_val, _pml_s_b_r, _pml_s_a_r, _pml_s_k_r)
        dvz_dz_val = diff_backward_z(vz, i1_s, i2_s, j1_s, j2_s, _pml_s)
        dvz_dz_pml = apply_pml(_mem_dvz_dz_s, dvz_dz_val, _pml_s_b_z, _pml_s_a_z, _pml_s_k_z)

        # ---- 高阶vr插值到p位置 (替换原来的2阶平均) ----
        # 原: vr_at_s = 0.5 * (vr[i1_s-1:i2_s-1, :] + vr[i1_s:i2_s, :])
        # 新: 2M点拉格朗日插值
        vr_at_s = torch.zeros((i2_s - i1_s, j2_s - j1_s), device=device, dtype=dtype)
        for k in range(n_interp):
            offset = -interp_M + k  # vr[i + offset] 对应第k个插值节点
            vr_at_s.add_(interp_coeffs[k] * vr[i1_s + offset:i2_s + offset, j1_s:j2_s])
        vr_over_r = vr_at_s / _r_s_2d

        # ===== Step 6: sigma_rr/θθ/zz 应力更新 =====
        if not sls_active:
            # --- Maxwell 分支（与 V7 一致）---
            _srr_s.add_(dt * (_lam2mu_s * dvr_dr_pml + _lam_s * dvz_dz_pml + _lam_s * vr_over_r
                              - 2 * _ap_s * _srr_s))
            _szz_s.add_(dt * (_lam_s * dvr_dr_pml + _lam2mu_s * dvz_dz_pml + _lam_s * vr_over_r
                              - 2 * _ap_s * _szz_s))
            _spp_s.add_(dt * (_lam_s * dvr_dr_pml + _lam_s * dvz_dz_pml + _lam2mu_s * vr_over_r
                              - 2 * _ap_s * _spp_s))
        else:
            # --- SLS 分支 ---
            # ε 分量
            eps1 = dvr_dr_pml   # ∂v_r/∂r
            eps3 = dvz_dz_pml   # ∂v_z/∂z
            eps2 = vr_over_r    # v_r/r

            # 记忆变量源项 F（per mechanism ℓ）
            # F_rr = -(π·Y_P·ε1 + (π·Y_P - 2μ·Y_S)·(ε2+ε3)) / τ_σ
            # F_pp = -(π·Y_P·ε2 + (π·Y_P - 2μ·Y_S)·(ε1+ε3)) / τ_σ
            # F_zz = -(π·Y_P·ε3 + (π·Y_P - 2μ·Y_S)·(ε1+ε2)) / τ_σ

            # 广播: _Y_P_s shape [L, nR, nZ], eps1 shape [nR, nZ]
            pY_P = _pi_s.unsqueeze(0) * _Y_P_s          # [L, nR, nZ]
            combo = pY_P - 2 * _mu_s.unsqueeze(0) * _Y_S_s

            F_rr = -(pY_P * eps1.unsqueeze(0)
                     + combo * (eps2 + eps3).unsqueeze(0)) * inv_tau_sigma_b
            F_pp = -(pY_P * eps2.unsqueeze(0)
                     + combo * (eps1 + eps3).unsqueeze(0)) * inv_tau_sigma_b
            F_zz = -(pY_P * eps3.unsqueeze(0)
                     + combo * (eps1 + eps2).unsqueeze(0)) * inv_tau_sigma_b

            # 半隐式更新：m_new = A·m_old + B·F
            m_rr_old = _m_rr_s.clone()          # 保存 n 时刻用于平均
            m_pp_old = _m_pp_s.clone()
            m_zz_old = _m_zz_s.clone()

            _m_rr_s.mul_(A_sls_b).add_(B_sls_b * F_rr)
            _m_pp_s.mul_(A_sls_b).add_(B_sls_b * F_pp)
            _m_zz_s.mul_(A_sls_b).add_(B_sls_b * F_zz)

            # 0.5(m_old + m_new) 求和（L 个机制）
            sum_m_rr = (0.5 * (m_rr_old + _m_rr_s)).sum(dim=0)
            sum_m_pp = (0.5 * (m_pp_old + _m_pp_s)).sum(dim=0)
            sum_m_zz = (0.5 * (m_zz_old + _m_zz_s)).sum(dim=0)

            # 应力更新（未弛豫模量 + 记忆变量累加）
            # σ_rr: π_u·ε1 + λ_u·(ε2+ε3) + Σ m_rr
            # σ_θθ: π_u·ε2 + λ_u·(ε1+ε3) + Σ m_θθ
            # σ_zz: π_u·ε3 + λ_u·(ε1+ε2) + Σ m_zz
            _srr_s.add_(dt * (_lam2mu_u_s * eps1 + _lam_u_s * (eps2 + eps3) + sum_m_rr))
            _spp_s.add_(dt * (_lam2mu_u_s * eps2 + _lam_u_s * (eps1 + eps3) + sum_m_pp))
            _szz_s.add_(dt * (_lam2mu_u_s * eps3 + _lam_u_s * (eps1 + eps2) + sum_m_zz))

        # ===== Step 7: sigma_rz 应力更新 =====
        dvr_dz_val = diff_forward_z(vr, i1_srz, i2_srz, j1_srz, j2_srz, _buf_srz)
        dvr_dz_pml = apply_pml(_mem_dvr_dz_srz, dvr_dz_val, _pml_srz_b_zh, _pml_srz_a_zh, _pml_srz_k_zh)
        dvz_dr_val = diff_forward_r(vz, i1_srz, i2_srz, j1_srz, j2_srz, _pml_srz)
        dvz_dr_pml = apply_pml(_mem_dvz_dr_srz, dvz_dr_val, _pml_srz_b_rh, _pml_srz_a_rh, _pml_srz_k_rh)

        if not sls_active:
            # Maxwell 分支（与 V7 一致）
            _srz_srz.add_(dt * (mu_at_srz_pre * (dvr_dz_pml + dvz_dr_pml)
                                - 2 * as_at_srz_pre * _srz_srz))
        else:
            # SLS 分支
            eps4 = dvr_dz_pml + dvz_dr_pml

            # F_rz_ℓ = -μ · Y_S_ℓ · ε4 / τ_σ_ℓ
            F_rz = -_mu_rz_pre.unsqueeze(0) * _Y_S_rz_pre * eps4.unsqueeze(0) * inv_tau_sigma_b

            m_rz_old = _m_rz_srz.clone()
            _m_rz_srz.mul_(A_sls_b).add_(B_sls_b * F_rz)
            sum_m_rz = (0.5 * (m_rz_old + _m_rz_srz)).sum(dim=0)

            _srz_srz.add_(dt * (_mu_u_rz_pre * eps4 + sum_m_rz))

        # Step 8: 界面清零
        if n % 100 == 0:
            srz[:, pad:jintf] = 0.0
            if sls_active:
                # 海水层 m_rz 也要清零（与 σ_rz 一致）
                m_rz[:, :, pad:jintf] = 0.0

        # Step 9: r=0 洛必达
        j_v = j_range_r0
        if spatial_order == 2:
            dvr_dr_0 = vr[is_ext, j_v] / (0.5 * Delta)
            dvz_dz_0 = (vz[is_ext, j_v] - vz[is_ext, j_v - 1]) / Delta
        else:
            dvr_dr_0 = torch.zeros(len(j_v), device=device, dtype=dtype)
            dvz_dz_0 = torch.zeros(len(j_v), device=device, dtype=dtype)
            for k in range(num_coef):
                dvr_dr_0 += 2.0 * coef[k] * vr[is_ext + k, j_v]
                dvz_dz_0 += coef[k] * (vz[is_ext, j_v + k] - vz[is_ext, j_v - 1 - k])
            dvr_dr_0 /= Delta
            dvz_dz_0 /= Delta

        if not sls_active:
            # Maxwell 分支（与 V7 一致）
            # 注：r=0 处 ε2 = v_r/r → ∂v_r/∂r（洛必达），因此 ε2 = ε1 = dvr_dr_0
            lam_0 = lam_ext[is_ext, j_v]
            mu_0 = mu_ext[is_ext, j_v]
            ap_0 = alpha_p_ext[is_ext, j_v]
            srr[is_ext, j_v] += dt * ((2 * lam_0 + 2 * mu_0) * dvr_dr_0 + lam_0 * dvz_dz_0 - 2 * ap_0 * srr[is_ext, j_v])
            szz[is_ext, j_v] += dt * (2 * lam_0 * dvr_dr_0 + (lam_0 + 2 * mu_0) * dvz_dz_0 - 2 * ap_0 * szz[is_ext, j_v])
            spp[is_ext, j_v] += dt * ((2 * lam_0 + 2 * mu_0) * dvr_dr_0 + lam_0 * dvz_dz_0 - 2 * ap_0 * spp[is_ext, j_v])
        else:
            # SLS 分支：r=0 处 ε1 = ε2 = dvr_dr_0（洛必达），ε3 = dvz_dz_0
            pi_u_0 = lam2mu_u_ext[is_ext, j_v]
            lam_u_0 = lam_u_ext[is_ext, j_v]
            pi_R_0 = lam2mu_ext[is_ext, j_v]        # 弛豫
            mu_R_0 = mu_ext[is_ext, j_v]
            Y_P_0 = Y_P_ext[:, is_ext, j_v]         # shape [L, len(j_v)]
            Y_S_0 = Y_S_ext[:, is_ext, j_v]
            m_rr_0 = m_rr[:, is_ext, j_v]
            m_pp_0 = m_pp[:, is_ext, j_v]
            m_zz_0 = m_zz[:, is_ext, j_v]

            eps1_0 = dvr_dr_0  # = ε2 at r=0 by L'Hôpital
            eps3_0 = dvz_dz_0

            pY_P_0 = pi_R_0.unsqueeze(0) * Y_P_0
            combo_0 = pY_P_0 - 2 * mu_R_0.unsqueeze(0) * Y_S_0

            A_b = A_sls.view(-1, 1)
            B_b = B_sls.view(-1, 1)
            inv_tau_b = (1.0 / tau_sigma_t).view(-1, 1)

            # F_rr, F_pp, F_zz at r=0 (ε1=ε2=eps1_0)
            F_rr_0 = -(pY_P_0 * eps1_0 + combo_0 * (eps1_0 + eps3_0)) * inv_tau_b
            F_pp_0 = F_rr_0   # 对称性：r=0 处 F_rr = F_pp（因为 ε1=ε2）
            F_zz_0 = -(pY_P_0 * eps3_0 + combo_0 * (eps1_0 + eps1_0)) * inv_tau_b

            m_rr_0_old = m_rr_0.clone()
            m_pp_0_old = m_pp_0.clone()
            m_zz_0_old = m_zz_0.clone()

            m_rr[:, is_ext, j_v] = A_b * m_rr_0 + B_b * F_rr_0
            m_pp[:, is_ext, j_v] = A_b * m_pp_0 + B_b * F_pp_0
            m_zz[:, is_ext, j_v] = A_b * m_zz_0 + B_b * F_zz_0

            sum_m_rr_0 = (0.5 * (m_rr_0_old + m_rr[:, is_ext, j_v])).sum(dim=0)
            sum_m_pp_0 = (0.5 * (m_pp_0_old + m_pp[:, is_ext, j_v])).sum(dim=0)
            sum_m_zz_0 = (0.5 * (m_zz_0_old + m_zz[:, is_ext, j_v])).sum(dim=0)

            # 应力更新（ε1 = ε2 at r=0）
            # σ_rr: π_u·ε1 + λ_u·(ε1+ε3) + Σ m_rr
            # σ_zz: π_u·ε3 + λ_u·(ε1+ε1) + Σ m_zz  = π_u·ε3 + 2λ_u·ε1 + Σ m_zz
            # σ_θθ: π_u·ε2 + λ_u·(ε1+ε3) + Σ m_θθ  = π_u·ε1 + λ_u·(ε1+ε3) + Σ m_θθ = σ_rr (对称)
            srr[is_ext, j_v] += dt * (pi_u_0 * eps1_0 + lam_u_0 * (eps1_0 + eps3_0) + sum_m_rr_0)
            spp[is_ext, j_v] += dt * (pi_u_0 * eps1_0 + lam_u_0 * (eps1_0 + eps3_0) + sum_m_pp_0)
            szz[is_ext, j_v] += dt * (pi_u_0 * eps3_0 + 2 * lam_u_0 * eps1_0 + sum_m_zz_0)

        # Step 10: 海面
        srr[:, pad] = 0.0;
        szz[:, pad] = 0.0;
        spp[:, pad] = 0.0

        # Step 11: 降采样录音
        if n % rec_skip == 0 and rec_idx < Nt_rec:
            prec[:, :, rec_idx] = -szz[irec_t[:, None], jrec_t[None, :]]
            prec_ref[rec_idx] = -szz[i_ref, j_ref]
            wf_rec[rec_idx] = -szz[i_wf, j_wf]     # 单点降采样录波
            rec_idx += 1

        # 全采样率单点录波（可选）
        if wf_full is not None:
            wf_full[n] = -szz[i_wf, j_wf]

        # [V8-BENCH] 进度块整个由 verbose 控制
        # 关键:`pmax = ... .item()` 是 GPU->CPU 同步点,benchmark 计时模式必须跳过
        if verbose and (n % progress_every == 0 or n == Nt - 1):
            progress = (n + 1) / Nt * 100
            elapsed = time.time() - start_time
            eta = elapsed / (n + 1) * (Nt - n - 1) if n > 0 else 0
            if n % (progress_every * 5) == 0 or n == Nt - 1:
                pmax = torch.max(torch.abs(szz)).item()
                print(f'\r进度: {progress:5.1f}% | 已用时: {elapsed:6.1f}s | '
                      f'剩余: {eta:6.1f}s | max|szz| = {pmax:.3e}', end='', flush=True)
                if pmax > 1e20:
                    print('\n\n警告: 数值爆炸！中止计算。')
                    break
            else:
                print(f'\r进度: {progress:5.1f}% | 已用时: {elapsed:6.1f}s | '
                      f'剩余: {eta:6.1f}s', end='', flush=True)

    # [V8-BENCH] 用 device_str(局部变量)而非 torch.cuda.is_available()
    if device_str == 'cuda':
        torch.cuda.synchronize()
    comp_time = time.time() - start_time

    print(f'\n\n计算完成！用时 {comp_time:.2f} 秒 (录音{rec_idx}帧)')
    print()

    # ============================================================================
    # [V8-BENCH] benchmark 模式:到此为止,跳过 GPU->CPU 传输/TL/绘图/保存
    # ============================================================================
    if benchmark:
        # 立即释放 GPU/CPU 张量
        try:
            del vr, vz, srr, szz, spp, srz
            del mem_dvr_dr, mem_dvz_dz, mem_dvr_dz, mem_dvz_dr
            del mem_dsrr_dr, mem_dsrz_dz, mem_dsrz_dr, mem_dszz_dz
            del prec, prec_ref
        except NameError:
            pass
        if device_str == 'cuda':
            torch.cuda.empty_cache()

        return {
            'solve_time_s': comp_time,
            'comp_time': comp_time,
            'Nt': Nt,
            'grid_label': f'{NRt}x{NZt}',
            'NR_phys': int(round(Rmax / Delta)),
            'NZ_phys': int(round((H + bottom_extra) / Delta)),
            'total_grid_shape': (NRt, NZt),
            'device_str': device_str,
            'case_name': case_name,
            'dt': dt,
            'Delta': Delta,
            'Rmax': Rmax,
            'bottom_extra': bottom_extra,
            'sls_L': sls_L if sls_active else 0,
            'spatial_order': spatial_order,
            'TL': None,
            'rrec_save': None,
        }

    # ==================== 后处理 ====================
    print('【后处理】GPU->CPU传输...', flush=True)
    prec_np = prec.cpu().numpy()
    prec_ref_np = prec_ref.cpu().numpy()
    wf_rec_np = wf_rec.cpu().numpy()
    if wf_full is not None:
        wf_full_np = wf_full.cpu().numpy()
    else:
        wf_full_np = None

    print('【传播损失计算】')

    dt_rec = rec_skip * dt
    fs_rec_actual = 1.0 / dt_rec

    fft_window_duration = 1.5
    fft_window_samples = int(round(fft_window_duration / dt_rec))

    r_ref = (i_ref - pad) * Delta
    t_arr_ref = r_ref / c_w
    t1_ref = max(0.0, t_arr_ref - 0.5)
    k1_ref = max(0, int(round(t1_ref / dt_rec)))
    k2_ref = min(Nt_rec, k1_ref + fft_window_samples)

    x_ref = prec_ref_np[k1_ref:k2_ref]
    x_ref = x_ref - np.mean(x_ref)

    P_ref = np.fft.fft(x_ref)
    f_ref = np.arange(len(x_ref)) * (fs_rec_actual / len(x_ref))
    kf0_ref = np.argmin(np.abs(f_ref - f0))
    P_ref_f0 = np.abs(P_ref[kf0_ref])

    print(f'  1m参考点: |P_ref| = {P_ref_f0:.6e}')

    t_arr_all = rrec_save / c_w
    t1_all = np.maximum(0.0, t_arr_all - 0.5)
    k1_all = np.minimum(Nt_rec - fft_window_samples,
                        np.round(t1_all / dt_rec).astype(int))
    k1_all = np.maximum(0, k1_all)

    TL = np.full((Nrec, len(zrec)), np.nan)
    unique_k1 = np.unique(k1_all)
    for k1 in unique_k1:
        idx_r = np.where(k1_all == k1)[0]
        k2 = min(Nt_rec, k1 + fft_window_samples)
        x_batch = prec_np[idx_r, :, k1:k2]
        x_batch = x_batch - x_batch.mean(axis=-1, keepdims=True)
        P_batch = np.fft.rfft(x_batch, axis=-1)
        f_vec = np.fft.rfftfreq(k2 - k1, d=dt_rec)
        kf0 = np.argmin(np.abs(f_vec - f0))
        P_f0_batch = np.abs(P_batch[:, :, kf0])
        if P_ref_f0 > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                tl_batch = np.where(P_f0_batch > 0,
                                    20 * np.log10(P_f0_batch / P_ref_f0),
                                    np.nan)
            TL[idx_r, :] = tl_batch

    print('  传播损失计算完成')
    print()

    # ==================== 绘图 ====================
    _model_str = 'maxwell' if not sls_active else f'SLS_L{sls_L}'
    t_wf_rec = np.arange(rec_idx) * dt_rec

    fig = plt.figure(figsize=(14, 9))

    # (1) TL @ z=20m
    plt.subplot(2, 2, 1)
    plt.plot(rrec_save / 1000, TL[:, 0], 'b-', linewidth=1.5)
    plt.xlabel('距离 / km'); plt.ylabel('TL / dB')
    plt.title(f'TL @ z=20m, f0={int(f0)} Hz')
    plt.xlim([0, Rmax / 1000]); plt.ylim([-80, -20]); plt.grid(True)

    # (2) TL @ z=80m
    plt.subplot(2, 2, 2)
    plt.plot(rrec_save / 1000, TL[:, 1], 'b-', linewidth=1.5)
    plt.xlabel('距离 / km'); plt.ylabel('TL / dB')
    plt.title(f'TL @ z=80m, f0={int(f0)} Hz')
    plt.xlim([0, Rmax / 1000]); plt.ylim([-80, -20]); plt.grid(True)

    # (3) 单点时域波形（归一化）
    plt.subplot(2, 1, 2)
    wf_plot = wf_rec_np[:rec_idx].copy()
    wf_max = float(np.max(np.abs(wf_plot))) if rec_idx > 0 else 1.0
    wf_norm = wf_plot / wf_max if wf_max > 0 else wf_plot
    # 只绘到直达波+5Tp（或全部）
    t_arr_src = waveform_r / c_w
    t_show_end = min(t_arr_src + 5 * max(Tp, 0.1), t_wf_rec[-1] if rec_idx > 0 else 1.0)
    mask = t_wf_rec <= t_show_end
    plt.plot(t_wf_rec[mask], wf_norm[mask], 'b-', linewidth=0.9)
    plt.axvline(t_arr_src, color='r', linestyle='--', alpha=0.5,
                label=f'r/c_w = {t_arr_src:.3f} s')
    plt.xlabel('t / s'); plt.ylabel('p (归一化)')
    plt.title(f'时域波形 @ r={waveform_r:.0f} m, z={waveform_z:.0f} m '
              f'(源={source_type}, 模型={_model_str})')
    plt.legend(loc='upper right'); plt.grid(True)

    plt.suptitle(f'FDTD V8 波形 {_model_str} {spatial_order}阶 '
                 f'cp={cp_b} cs={cs_b} α_p={alpha_p_dB} α_s={alpha_s_dB}dB '
                 f'({comp_time:.1f}s)', fontsize=12)
    plt.tight_layout()

    out_tag_raw = os.environ.get('FDTD_OUT_TAG', '').strip()
    if out_tag_raw:
        safe_tag = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in out_tag_raw)
        out_tag = f'_{safe_tag}'
    else:
        out_tag = ''

    fig_filename = (f'waveform_FDTD_V8wf_{_model_str}_{source_type}_'
                    f'order{spatial_order}_f{int(f0)}Hz_cp{int(cp_b)}_cs{int(cs_b)}'
                    f'_r{int(waveform_r)}m{out_tag}.png')
    if not (disable_plot or ENV_DISABLE_PLOT):
        plt.savefig(fig_filename, dpi=150)
        print(f'图像已保存: {fig_filename}')
    else:
        print('[DISABLE_PLOT] 跳过图像保存')

    # ==================== 结果 ====================
    r_diag = 1000
    idx_diag = np.argmin(np.abs(rrec_save - r_diag))

    print()
    print('=' * 66)
    print(f'  FDTD V8 波形计算结果 [{_model_str}, source={source_type}]')
    print('=' * 66)
    print(f'  海水: c = {c_w} m/s, rho = {rho_w} kg/m3')
    print(f'  海底: cp = {cp_b} m/s, cs = {cs_b} m/s, rho = {rho_b} kg/m3')
    print(f'  衰减: α_p = {alpha_p_dB} dB/λ, α_s = {alpha_s_dB} dB/λ ({atten_model})')
    print(f'  空间精度 = {spatial_order}阶, Delta = {Delta} m, dt = {dt:.2e} s')
    print(f'  录音: 每{rec_skip}步, fs_rec = {fs_rec_actual:.0f} Hz, {rec_idx}帧')
    print(f'  计算时间 = {comp_time:.2f} 秒')
    print(f'  1m参考点: |P_ref| = {P_ref_f0:.6e}')
    print(f'  1km处: TL_20m = {TL[idx_diag, 0]:.1f} dB, TL_80m = {TL[idx_diag, 1]:.1f} dB')
    print(f'  单点波形 @ r={waveform_r}m, z={waveform_z}m: peak = {wf_max:.4e}')
    print('=' * 66)

    # ==================== 保存 MAT（对齐已有 SCOOTER 对比管道） ====================
    _atten_str = f'_ap{alpha_p_dB}as{alpha_s_dB}dB' if (alpha_p_dB > 0 or alpha_s_dB > 0) else '_noatten'
    _delta_str = f'{Delta}'.rstrip('0').rstrip('.')
    save_filename = (f'FDTD_V11wf_{_model_str}_{source_type}_order{spatial_order}_'
                     f'f{int(f0)}Hz_cp{int(cp_b)}_cs{int(cs_b)}_dx{_delta_str}m'
                     f'{_atten_str}.mat')

    # 录音矩阵截断到实际帧数（避免末尾零填充）
    prec_np_save = prec_np[:, :, :rec_idx].astype(np.float32)
    t_rec_save = (np.arange(rec_idx) * dt_rec).astype(np.float64)
    zrec_arr = np.array(zrec, dtype=np.float64)
    dt_rec_val = dt_rec

    save_dict = {
        # ---- 原有（与 Maxwell 波形脚本完全一致的字段名）----
        'rrec_save': rrec_save, 'TL': TL, 'Delta': Delta,
        'f0': f0, 'spatial_order': spatial_order,
        'comp_time': comp_time, 'Nt': Nt, 'dt': dt,
        'P_ref_f0': P_ref_f0, 'cp_b': cp_b, 'cs_b': cs_b,
        'rho_b': rho_b, 'alpha_p_dB': alpha_p_dB, 'alpha_s_dB': alpha_s_dB,
        'rec_skip': rec_skip, 'fs_rec': fs_rec_actual,
        # 单点时域波形 (r=waveform_r, z=waveform_z 处, 降采样)
        'wf_t': t_wf_rec[:rec_idx].astype(np.float64),
        'wf_p': wf_rec_np[:rec_idx].astype(np.float32),
        'wf_r': waveform_r, 'wf_z': waveform_z,
        # 完整时域录音矩阵 (Nrec, NZrec, Nt_rec)
        'prec_np': prec_np_save,
        'zrec': zrec_arr,
        't_rec': t_rec_save,
        'dt_rec': dt_rec_val,
        # ---- 新增：声源时间函数（供 SCOOTER 合成谱用）----
        'src_t': src_save_np.astype(np.float32),
        't_src': t_src_save_np.astype(np.float64),
        'source_type': source_type,
        'source_amplitude': source_amplitude,
        # ---- V8 衰减模型元数据 ----
        'atten_model': atten_model,
    }
    # 可选：全采样率单点波形
    if wf_full_np is not None:
        save_dict['wf_full_t'] = t_arr_np.astype(np.float64)
        save_dict['wf_full_p'] = wf_full_np.astype(np.float32)
    # Ricker 专用参数
    if source_type == 'ricker':
        save_dict.update({
            'ricker_fp': fp,
            'ricker_t_delay': t_delay,
        })
    # SLS 元数据
    if sls_active:
        save_dict.update({
            'sls_L': sls_L,
            'sls_tau_sigma': tau_sigma_np,
            'sls_Y_P': Y_P_np,
            'sls_Y_S': Y_S_np,
            'sls_T_P': T_P,
            'sls_T_S': T_S,
            'sls_pi_u': pi_b_u_val,
            'sls_mu_u': mu_b_u_val,
            'sls_pi_R': pi_b_relaxed,
            'sls_mu_R': mu_b_relaxed,
            'sls_band_ratio': sls_band_ratio,
        })
    if not (disable_save or ENV_DISABLE_SAVE):
        savemat(save_filename, save_dict)
        print(f'\n结果已保存: {save_filename}')
        print(f'  - 单点波形: wf_t, wf_p (r={waveform_r}m, z={waveform_z}m)')
        print(f'  - 完整录音: prec_np [{prec_np_save.shape[0]}x'
              f'{prec_np_save.shape[1]}x{prec_np_save.shape[2]}] '
              f'(距离x深度x时间)')
        print(f'  - 录音坐标: rrec_save ({len(rrec_save)}点), '
              f'zrec {list(zrec_arr)}, t_rec ({len(t_rec_save)}点)')
        print(f'  - 声源函数: src_t ({len(src_save_np)}点, source_type={source_type})')
    else:
        print('[DISABLE_SAVE] 跳过 .mat 保存')

    if not (disable_plot or ENV_DISABLE_PLOT):
        plt.show()
    return {
        'TL': TL, 'comp_time': comp_time, 'rrec_save': rrec_save,
        'wf_t': t_wf_rec[:rec_idx], 'wf_p': wf_rec_np[:rec_idx],
        'wf_r': waveform_r, 'wf_z': waveform_z,
        'dt': dt, 'fs_rec': fs_rec_actual,
        'src_t': src_save_np, 't_src': t_src_save_np,
        'source_type': source_type,
    }


# ============================================================================
# [V8-BENCH] 单次 benchmark 运行(内部辅助)
# ============================================================================
def _run_once(device_obj, case, spatial_order, nt_limit, tag, cpu_threads=1):
    """跑一次 FDTD,返回 result_dict。运行前后清理内存。
    cpu_threads: 仅在 device_obj.type == 'cpu' 时生效"""
    gc.collect()
    if device_obj.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # [V8-BENCH] 动态设置 CPU 线程数(仅 CPU 模式有效)
    # 注: PyTorch 的 set_num_threads 控制 intra-op 并行,这是主循环 tensor 操作的瓶颈
    if device_obj.type == 'cpu':
        torch.set_num_threads(cpu_threads)

    r = fdtd_elastic_bottom(
        spatial_order=spatial_order,
        force_device=device_obj,
        Rmax_override=case.get('Rmax'),
        bottom_extra_override=case.get('bottom_extra'),
        Delta_override=case.get('Delta'),
        L_override=case.get('L'),
        f0_override=case.get('f0'),
        benchmark=True,
        disable_plot=True,
        disable_save=True,
        Nt_limit=nt_limit,
        case_name=tag,
        verbose=False,
    )
    # 把当前线程数写进结果方便诊断
    r['cpu_threads_used'] = cpu_threads if device_obj.type == 'cpu' else 0

    gc.collect()
    if device_obj.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return r


# ============================================================================
# [V8-BENCH] benchmark 入口:论文 §3.3 表 + 图
# ============================================================================
def run_benchmark_v8(cases=None, spatial_order=2, nt_limit=0,
                     n_warmup=None, n_repeat=None, out_dir='.',
                     cpu_thread_configs=None):
    """
    CPU(多种线程数) vs GPU 主循环耗时对比(用于论文 §3.3 表与图)。

    设计:
      • 物理参数、数值离散、dt、Nt 完全相同
      • 每个 case 跑多种 CPU 线程数 + GPU,得到多个加速比
      • 不包含 GPU->CPU 传输、TL、绘图、文件写出
      • warm-up × n_warmup(丢弃) + 正式 × n_repeat(取均值)

    新增参数:
      cpu_thread_configs: list of int,要测试的 CPU 线程数。
                          默认 (1, 6) 即测试单线程和 6 线程。

    输出:
      benchmark_v8_raw.csv      所有运行的原始时间(每个 case × 每种线程数)
      benchmark_v8_summary.csv  论文表格汇总
      benchmark_v8_summary.txt  纯文本表格(中文友好)
    """
    if cases is None:
        # 默认 4 个网格规模(2500/5000/7500/10000)
        cases = [
            dict(name='case1_2500x500',  Rmax=2500.0,  bottom_extra=400.0, Delta=1.0, L=3),
            dict(name='case2_5000x500',  Rmax=5000.0,  bottom_extra=400.0, Delta=1.0, L=3),
            dict(name='case3_7500x500',  Rmax=7500.0,  bottom_extra=400.0, Delta=1.0, L=3),
            dict(name='case4_10000x500', Rmax=10000.0, bottom_extra=400.0, Delta=1.0, L=3),
        ]

    if n_warmup is None:
        n_warmup = BENCH_N_WARMUP
    if n_repeat is None:
        n_repeat = BENCH_N_REPEAT
    if cpu_thread_configs is None:
        # 默认: 1 线程(单线程基线) + 物理核数(公平多线程对比)
        # AMD Ryzen 5 9600X 6 物理核 / 12 逻辑核 -> 测 6
        # 用户可通过环境变量 BENCH_CPU_THREAD_CONFIGS 覆盖,例 "1,4,8"
        env_cfg = os.environ.get('BENCH_CPU_THREAD_CONFIGS', '').strip()
        if env_cfg:
            cpu_thread_configs = [int(x) for x in env_cfg.split(',') if x.strip()]
        else:
            cpu_thread_configs = [1, 6]

    has_cuda = torch.cuda.is_available()

    print()
    print('#' * 72)
    print('#  V8-SLS BENCHMARK: CPU(多线程数) vs GPU 主循环耗时')
    print('#' * 72)
    print(f'  spatial_order      = {spatial_order}')
    print(f'  CPU 线程数测试组合 = {cpu_thread_configs}')
    print(f'  GPU 可用           = {has_cuda}')
    if has_cuda:
        print(f'  GPU 名称           = {torch.cuda.get_device_name(0)}')
    print(f'  cases              = {[c["name"] for c in cases]}')
    print(f'  warm-up × {n_warmup} + 正式重复 × {n_repeat}(取均值)')
    if nt_limit > 0:
        print(f'  Nt limit           = {nt_limit}')
    print('#' * 72)
    print()

    results = []
    cpu_dev = torch.device('cpu')
    gpu_dev = torch.device('cuda') if has_cuda else None

    for case in cases:
        name = case['name']
        print(f'\n{"=" * 72}')
        print(f'  CASE = {name}   (Rmax={case["Rmax"]}, '
              f'bottom_extra={case["bottom_extra"]}, Delta={case["Delta"]}, L={case.get("L", 3)})')
        print(f'{"=" * 72}', flush=True)

        row = {
            'case_name': name,
            'Rmax': case['Rmax'],
            'bottom_extra': case['bottom_extra'],
            'Delta': case['Delta'],
            'L': case.get('L', 3),
            'spatial_order': spatial_order,
            'grid_label': None,
            'NR_phys': None,
            'NZ_phys': None,
            'total_grid_shape': None,
            'Nt': None,
            'dt': None,
            # 多线程: 每种线程数都有自己的统计
            'cpu_results': {},   # {thread_count: {times_all, times_warmup, mean, std}}
            'gpu_times_all': [],
            'gpu_times_warmup': [],
            'gpu_time_mean': None,
            'gpu_time_std': None,
            'speedups': {},      # {thread_count: speedup}
        }

        def _maybe_set_meta(r):
            """从某次 run 的结果里捞 grid/Nt 元信息(只设一次)"""
            if row['grid_label'] is None:
                row['grid_label'] = f"{r['NR_phys']}x{r['NZ_phys']}"
                row['NR_phys'] = r['NR_phys']
                row['NZ_phys'] = r['NZ_phys']
                row['total_grid_shape'] = f"{r['total_grid_shape'][0]}x{r['total_grid_shape'][1]}"
                row['Nt'] = r['Nt']
                row['dt'] = r['dt']

        # ---- CPU: 对每种线程数 跑 warmup + n_repeat ----
        for n_threads in cpu_thread_configs:
            tag_th = f'CPU{n_threads}t'
            row['cpu_results'][n_threads] = {
                'times_all': [],
                'times_warmup': [],
                'time_mean': None,
                'time_std': None,
            }
            cpu_res = row['cpu_results'][n_threads]

            print(f'\n--- [{name}] {tag_th}  (warmup×{n_warmup} + repeat×{n_repeat}) ---', flush=True)

            for k in range(n_warmup):
                t0 = time.time()
                r = _run_once(cpu_dev, case, spatial_order, nt_limit,
                              f'{name}_{tag_th}_warm{k+1}', cpu_threads=n_threads)
                wall = time.time() - t0
                cpu_res['times_warmup'].append(r['solve_time_s'])
                print(f'  [{tag_th} warmup {k+1}/{n_warmup}] solve={r["solve_time_s"]:.3f}s '
                      f'(含初始化 wall={wall:.1f}s)  [discarded]', flush=True)
                _maybe_set_meta(r)

            for k in range(n_repeat):
                r = _run_once(cpu_dev, case, spatial_order, nt_limit,
                              f'{name}_{tag_th}_rep{k+1}', cpu_threads=n_threads)
                cpu_res['times_all'].append(r['solve_time_s'])
                print(f'  [{tag_th} repeat {k+1}/{n_repeat}] solve={r["solve_time_s"]:.3f}s', flush=True)
                _maybe_set_meta(r)

            if cpu_res['times_all']:
                cpu_res['time_mean'] = float(np.mean(cpu_res['times_all']))
                cpu_res['time_std'] = float(np.std(cpu_res['times_all']))

        # ---- GPU: warmup + n_repeat ----
        if has_cuda:
            print(f'\n--- [{name}] GPU  (warmup×{n_warmup} + repeat×{n_repeat}) ---', flush=True)
            cpu_Nt = row['Nt']
            for k in range(n_warmup):
                t0 = time.time()
                r = _run_once(gpu_dev, case, spatial_order, nt_limit, f'{name}_GPU_warm{k+1}')
                wall = time.time() - t0
                row['gpu_times_warmup'].append(r['solve_time_s'])
                print(f'  [GPU warmup {k+1}/{n_warmup}] solve={r["solve_time_s"]:.3f}s '
                      f'(含编译 wall={wall:.1f}s)  [discarded]', flush=True)
                if cpu_Nt and r['Nt'] != cpu_Nt:
                    print(f'  ⚠️  Nt 不一致! CPU Nt={cpu_Nt}, GPU Nt={r["Nt"]}', flush=True)

            for k in range(n_repeat):
                r = _run_once(gpu_dev, case, spatial_order, nt_limit, f'{name}_GPU_rep{k+1}')
                row['gpu_times_all'].append(r['solve_time_s'])
                print(f'  [GPU repeat {k+1}/{n_repeat}] solve={r["solve_time_s"]:.3f}s', flush=True)

            if row['gpu_times_all']:
                row['gpu_time_mean'] = float(np.mean(row['gpu_times_all']))
                row['gpu_time_std'] = float(np.std(row['gpu_times_all']))

            # 计算每种 CPU 线程数对应的加速比
            if row['gpu_time_mean'] and row['gpu_time_mean'] > 0:
                for n_threads, cpu_res in row['cpu_results'].items():
                    if cpu_res['time_mean']:
                        row['speedups'][n_threads] = cpu_res['time_mean'] / row['gpu_time_mean']
        else:
            print(f'\n--- [{name}] GPU 不可用,跳过 ---', flush=True)

        # —— case 小结 ——
        print(f'\n[{name}] 汇总:')
        print(f'  grid = {row["grid_label"]} (含PML={row["total_grid_shape"]}), Nt = {row["Nt"]}')
        for n_threads in cpu_thread_configs:
            cpu_res = row['cpu_results'][n_threads]
            if cpu_res['time_mean']:
                runs_str = '[' + ', '.join(f'{x:.2f}' for x in cpu_res['times_all']) + ']'
                print(f'  CPU{n_threads}t  mean = {cpu_res["time_mean"]:.3f} s  '
                      f'(std={cpu_res["time_std"]:.3f} s, runs={runs_str})')
        if row['gpu_time_mean']:
            runs_str = '[' + ', '.join(f'{x:.2f}' for x in row['gpu_times_all']) + ']'
            print(f'  GPU    mean = {row["gpu_time_mean"]:.3f} s  '
                  f'(std={row["gpu_time_std"]:.3f} s, runs={runs_str})')
        for n_threads, sp in row['speedups'].items():
            print(f'  speedup vs CPU{n_threads}t = {sp:.2f} ×')

        results.append(row)

    # ======== 输出 ========
    os.makedirs(out_dir, exist_ok=True)

    def _fmt_list(lst):
        return ('[' + ','.join(f'{x:.3f}' for x in lst) + ']') if lst else ''

    # --- raw.csv ---
    raw_path = os.path.join(out_dir, 'benchmark_v8_raw.csv')
    with open(raw_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        # 动态生成列名: 每种线程数有 4 列(times_all, mean, std, speedup)
        header = [
            'case_name', 'grid_label(phys NR x NZ)', 'total_grid_shape(incl PML)',
            'Rmax_m', 'bottom_extra_m', 'Delta_m', 'L',
            'spatial_order', 'Nt', 'dt_s',
        ]
        for nt in cpu_thread_configs:
            header.extend([
                f'cpu{nt}t_times_all',
                f'cpu{nt}t_time_mean',
                f'cpu{nt}t_time_std',
                f'cpu{nt}t_times_warmup',
                f'speedup_vs_cpu{nt}t',
            ])
        header.extend([
            'gpu_times_all', 'gpu_time_mean', 'gpu_time_std',
            'gpu_times_warmup',
            'n_warmup', 'n_repeat',
        ])
        w.writerow(header)

        for r in results:
            base = [
                r['case_name'], r['grid_label'], r['total_grid_shape'],
                r['Rmax'], r['bottom_extra'], r['Delta'], r['L'],
                r['spatial_order'], r['Nt'],
                f"{r['dt']:.6e}" if r['dt'] else '',
            ]
            for nt in cpu_thread_configs:
                cpu_res = r['cpu_results'].get(nt, {})
                sp = r['speedups'].get(nt)
                base.extend([
                    _fmt_list(cpu_res.get('times_all', [])),
                    f"{cpu_res['time_mean']:.3f}" if cpu_res.get('time_mean') else '',
                    f"{cpu_res['time_std']:.3f}" if cpu_res.get('time_std') is not None else '',
                    _fmt_list(cpu_res.get('times_warmup', [])),
                    f"{sp:.3f}" if sp else '',
                ])
            base.extend([
                _fmt_list(r['gpu_times_all']),
                f"{r['gpu_time_mean']:.3f}" if r['gpu_time_mean'] else '',
                f"{r['gpu_time_std']:.3f}" if r['gpu_time_std'] is not None else '',
                _fmt_list(r['gpu_times_warmup']),
                n_warmup, n_repeat,
            ])
            w.writerow(base)
    print(f'\n✓ 原始数据已保存: {raw_path}')

    # --- summary.csv (论文表格,每种线程数 + GPU 都有列) ---
    summary_path = os.path.join(out_dir, 'benchmark_v8_summary.csv')
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        header = ['网格规模', '时间步数', 'L']
        for nt in cpu_thread_configs:
            header.append(f'CPU{nt}线程/s')
        header.append('GPU/s')
        for nt in cpu_thread_configs:
            header.append(f'加速比(vs CPU{nt}t)')
        w.writerow(header)
        for r in results:
            row_out = [r['grid_label'], r['Nt'], r['L']]
            for nt in cpu_thread_configs:
                m = r['cpu_results'].get(nt, {}).get('time_mean')
                row_out.append(f'{m:.2f}' if m else '-')
            row_out.append(f'{r["gpu_time_mean"]:.2f}' if r['gpu_time_mean'] else '-')
            for nt in cpu_thread_configs:
                sp = r['speedups'].get(nt)
                row_out.append(f'{sp:.2f}' if sp else '-')
            w.writerow(row_out)
    print(f'✓ 汇总表已保存: {summary_path}')

    # --- summary.txt (纯文本表格) ---
    txt_path = os.path.join(out_dir, 'benchmark_v8_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f'# V8-SLS  CPU(多线程数) 与 GPU 计算时间对比 (论文 §3.3)\n')
        f.write(f'# warmup×{n_warmup}(丢弃) + 正式×{n_repeat}(取均值)\n')
        f.write(f'# CPU 线程数: {cpu_thread_configs}\n')
        f.write(f'# 不包含 GPU->CPU 传输/绘图/文件写出\n')
        f.write('\n')

        # 列定义
        cols = ['网格规模', 'Nt', 'L']
        for nt in cpu_thread_configs:
            cols.append(f'CPU{nt}t/s')
        cols.append('GPU/s')
        for nt in cpu_thread_configs:
            cols.append(f'加速比(vs CPU{nt}t)')
        widths = [14, 10, 4] + [12] * len(cpu_thread_configs) + [12] + [16] * len(cpu_thread_configs)

        header = ''.join(f'{c:<{w}}' for c, w in zip(cols, widths))
        f.write(header + '\n')
        f.write('-' * len(header) + '\n')

        for r in results:
            line_parts = [r['grid_label'], str(r['Nt']), str(r['L'])]
            for nt in cpu_thread_configs:
                m = r['cpu_results'].get(nt, {}).get('time_mean')
                line_parts.append(f'{m:.2f}' if m else '-')
            line_parts.append(f'{r["gpu_time_mean"]:.2f}' if r['gpu_time_mean'] else '-')
            for nt in cpu_thread_configs:
                sp = r['speedups'].get(nt)
                line_parts.append(f'{sp:.2f}×' if sp else '-')
            line = ''.join(f'{v:<{w}}' for v, w in zip(line_parts, widths))
            f.write(line + '\n')
    print(f'✓ 表格文本已保存: {txt_path}')

    # 屏幕打印
    print()
    print('=' * 72)
    print('  V8-SLS 论文 §3.3  CPU(多线程数) 与 GPU 计算时间对比')
    print('=' * 72)
    with open(txt_path, 'r', encoding='utf-8') as f:
        print(f.read())
    print('=' * 72)

    return results


# ============================================================================
# 主入口
# ============================================================================
if __name__ == '__main__':
    if BENCHMARK_MODE:
        # benchmark 模式: 一键跑论文 §3.3 所有数据
        run_benchmark_v8(spatial_order=2, nt_limit=BENCH_NT_LIMIT)
    else:
        # 正常模式(与原 V8 行为一致): 出图、保存 .mat
        spatial_order = 2
        results = fdtd_elastic_bottom(spatial_order=spatial_order)