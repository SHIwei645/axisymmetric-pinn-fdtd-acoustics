"""
===============================================================================
  FDTD柱坐标浅海声传播 - 弹性海底版本 + CFS-PML (Python + PyTorch GPU加速)

  V6修复（基于V5）：
  【修复】vr/r 项插值精度提升到与 spatial_order 匹配
         使用拉格朗日插值从半整数点插值到整数点
         消除高阶差分被2阶插值拖后腿的瓶颈

  ---------------------------------------------------------------------------
  【V7-Stage2 P0a GPU 优化（基于 V7-Stage2-P0）】
  ---------------------------------------------------------------------------
  本版本是 Stage 2 P0 的增量补丁 (P0a). P0 实测 speedup 20-28×, 但日志里
  出现大量 `skipping cudagraphs due to mutated inputs` 告警: Inductor
  检测到 apply_pml_inplace 的第一个参数 (来自 eager 闭包捕获的 _mem_*
  张量) 被原地修改, 保守起见跳过了 CUDA Graph 录制. 也就是说:
     - Inductor 的 kernel fusion 已吃到 (speedup 从 11× 升到 20×)
     - 但 CUDA Graphs 那一层的 launch-overhead 消除还没吃到

  P0a 的唯一动作:
     在 torch.compile 之前, 对"跨步持久、地址稳定、会被 in-place 修改"的
     14 个张量调用 torch.compiler.mark_static_address (或 fallback 到
     torch._dynamo.mark_static_address), 把它们从"eager input"提升为
     "静态地址图属性", 让 CUDAGraph Trees 能够录制.

  标记的 14 个张量 (精确清单, 不多不少):
     1) 6 个主场: vr, vz, srr, szz, spp, srz
        (跨步持有物理状态, step 内会被 .add_ 原地更新)
     2) 8 个 PML memory: mem_dvr_dr, mem_dvz_dz, mem_dvr_dz, mem_dvz_dr,
                        mem_dsrr_dr, mem_dsrz_dz, mem_dsrz_dr, mem_dszz_dz
        (跨步有状态, step 内被 apply_pml_inplace 原地更新)

  明确不标记的张量:
     - _buf_* 工作缓冲: 仅 step 内部临时使用, step 退出后值无人关心,
       不会引发 mutated inputs 告警; 不标以避免浪费 Dynamo guard 配额.
     - _dt_* / _inv_r_* / _pml_*_b_* / _pml_*_a_* / _pml_*_inv_k_*:
       只读常量, 不会被 mutate, 不需要标记.

  API 检测策略 (按优先级):
     1) torch.compiler.mark_static_address   (PyTorch 2.5+ 公开 API)
     2) torch._dynamo.mark_static_address    (PyTorch 2.1-2.4 内部 API)
     3) 都没有 -> 日志提示并跳过, 维持 Stage 2 P0 的 20× 基线

  P0a 明确 NOT 做的事情:
     - 不做手动 torch.cuda.graph(...) 重构 (P0b)
     - 不做 2 阶 fast path (P1)
     - 不改 Stage 2 P0 的 compile 边界 / 闭包结构
     - 不扩大标记范围到只读常量或临时缓冲

  正确性说明:
     - mark_static_address 只是给编译器的"地址稳定"提示, 不改变任何
       数学运算, 不改变张量内容, 不改变 benchmark 口径.
     - 如果 API 不可用或标记失败, 自动回退到 Stage 2 P0 行为.
  ---------------------------------------------------------------------------
  【V7-Stage2 P0 GPU 优化（基于 V7-Stage1）】
  ---------------------------------------------------------------------------
  本版本在 Stage 1 基础上叠加 Stage 2 的 P0 改造，目标专门提升 GPU
  speedup（不是降低公共开销）。Stage 1 已经把 GPU 单步降到约 5.3 ms,
  但每步仍需 70+ 次 kernel launch, 完全是 launch-bound. P0 的核心是
  把 step 级动作打包给 torch.compile (reduce-overhead) 融合, 让 CUDA
  Graphs 把 Python ↔ CUDA 之间的 launch 排队成本一次性消除.

  Stage 2 P0 范围（严格仅做以下三类改动）：
     1) 把主循环的「速度更新核」(Step 3+4) 抽成嵌套闭包 step_velocity(),
        把「应力更新核」(Step 6+7) 抽成嵌套闭包 step_stress().
        两个闭包不接收时间步编号 n, 不做源注入, 不做录音, 不做 ghost.
     2) 对这两个闭包分别尝试 torch.compile(mode="reduce-overhead").
        Linux/CUDA 才尝试, Windows / CPU / 旧 PyTorch 自动跳过;
        compile 失败自动 fallback 到 eager 闭包.
     3) 去掉 apply_pml_inplace 上的 @torch.jit.script. 让 torch.compile
        能跨 PML 调用做 fusion. 在 eager fallback 路径上会损失 jit 脚本
        带来的少量调度优化, 但相对于 compile 收益微不足道.

  Stage 2 P0 明确 NOT 做的事情:
     - 不写 2 阶专用 fast path (P1)
     - 不删除通用阶数支持
     - 不改 spatial_order 分支结构
     - 不把 ghost / 源注入 / 录音 / 边界 / 进度打印纳入 compile
     - 不在 Windows 上强行启用 compile
     - 不改 benchmark 口径

  正确性说明:
     - 仅改变代码组织与 compile 边界, 数学公式与数值格式完全保持.
     - Stage 1 的预分配 / in-place / 常量预乘全部保留.
     - 两个闭包是「纯 step 更新」, 与原 Stage 1 内联代码逐行等价.
     - eager fallback 路径下结果应与 Stage 1 完全一致;
       compile 路径与 Stage 1 应在 float32 噪声范围内 (~1e-5).

  ---------------------------------------------------------------------------
  【V7-benchmark 扩展】用于论文 2.8 "GPU加速效果" / 表2
  ---------------------------------------------------------------------------
  论文表2的 benchmark 设计（与 2.8 节表述一致）：
     • 相同物理参数（30 Hz, cp=1800, cs=600, 无衰减）
     • 相同空间阶数、相同 dt、相同 Nt
     • 相同接收记录方式
     • 仅比较 CPU 与 GPU 主时间步循环耗时
     • 计时不包含图像绘制、快照导出、大 .mat 文件写出
     • 【CPU 端强制单线程】保证基准可复现
     • 【多次重复实验取平均】每组 case 运行 1 次 warm-up（丢弃）
       + 3 次正式运行（平均），以消除 JIT 编译、cuDNN 自动选择、
       显存碎片等首次运行开销对时间的影响。

  启用方式：
     BENCHMARK_MODE=1 python 弹性海底V7_with_benchmark.py

  输出：
     benchmark_table2_raw.csv      每次运行的原始时间
     benchmark_table2_summary.csv  论文表2汇总（只用平均值）
     benchmark_table2_summary.txt  纯文本表格（可直接复制到论文）

  网格规模定义：NR_phys × NZ_phys = Rmax/Delta × (H+bottom_extra)/Delta
  （即物理域网格点数，不含 PML；含 PML 的总网格另记 total_grid_shape）
===============================================================================
"""
print("脚本开始加载...", flush=True)

# ============================================================================
# 【benchmark 模式检测 - 必须在 import torch 之前】
# ============================================================================
# BENCHMARK_MODE 必须在 import torch 之前读取，因为 CPU 单线程设置
# (OMP / MKL / OpenBLAS / NumExpr) 必须在 torch 加载 OpenMP 运行时之前
# 设置才能生效。一旦 torch 被导入，这些环境变量对底层线程池的约束就
# 不一定再起作用。
# ============================================================================
import os
import sys

BENCHMARK_MODE = True

if BENCHMARK_MODE:
    # 论文表2 benchmark：强制 CPU 单线程运行。
    # 这些环境变量必须在任何科学计算库（torch / numpy / scipy）加载
    # OpenMP / MKL / BLAS 之前设置，否则对某些后端无效。
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'  # macOS Accelerate
    os.environ['BLIS_NUM_THREADS'] = '1'
    print("[BENCHMARK] 已设置 CPU 单线程环境变量 (OMP/MKL/OpenBLAS=1)", flush=True)

import matplotlib

#matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

import torch
import numpy as np
from scipy.io import savemat
import time
import csv
import gc

# —— torch 层面再次强制单线程（双保险）——
if BENCHMARK_MODE:
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(f"[BENCHMARK] torch 线程数 = intra:{torch.get_num_threads()}, "
              f"inter:{torch.get_num_interop_threads()}", flush=True)
    except RuntimeError as e:
        # set_num_interop_threads 必须在任何并行操作之前调用，否则会报错
        # 这种情况下 intra 线程数仍然是 1
        print(f"[BENCHMARK] torch.set_num_interop_threads 警告: {e}", flush=True)
        torch.set_num_threads(1)

# ============================================================================
# benchmark 全局开关
# ============================================================================
# FDTD_FORCE_DEVICE: 正常模式下可强制 'cpu' 或 'cuda'；空字符串=自动
_ENV_FORCE_DEVICE = os.environ.get('FDTD_FORCE_DEVICE', '').strip().lower()
ENV_DISABLE_PLOT = os.environ.get('FDTD_DISABLE_PLOT', '0') == '1'
ENV_DISABLE_SAVE = os.environ.get('FDTD_DISABLE_SAVE', '0') == '1'
# 若想快速验证 benchmark 流程，可设 BENCH_NT_LIMIT=2000（0 = 完整 Nt）
BENCH_NT_LIMIT = 0
# warm-up / 正式重复次数，默认 1 + 3
BENCH_N_WARMUP = int(os.environ.get('BENCH_N_WARMUP', '1'))
BENCH_N_REPEAT = int(os.environ.get('BENCH_N_REPEAT', '3'))

# ============================================================================
# GPU默认设置（正常模式下沿用；benchmark 模式下会按 force_device 临时改写）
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

USE_FLOAT32 = True
_GLOBAL_DTYPE = torch.float32 if USE_FLOAT32 else torch.float64
print(f"  数值精度: {'float32 (单精度)' if USE_FLOAT32 else 'float64 (双精度)'}", flush=True)

device = _GLOBAL_DEVICE
dtype = _GLOBAL_DTYPE


def compute_lagrange_interp_coeffs(spatial_order, verbose=True):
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

    if verbose:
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
                        benchmark=False,
                        disable_plot=False,
                        disable_save=False,
                        Nt_limit=0,
                        case_name='',
                        verbose=True):
    """
    柱坐标FDTD声场计算 - 弹性海底版本 V7

    新增参数：
      force_device          torch.device 或 None；None=全局自动
      Rmax_override         覆盖 FDTD_RMAX
      bottom_extra_override 覆盖 FDTD_BOTTOM_EXTRA
      Delta_override        覆盖 FDTD_DELTA
      benchmark             True=只测主循环耗时，跳过 TL/绘图/保存
      disable_plot/save     功能开关（benchmark 下自动为 True）
      Nt_limit              >0 时裁剪 Nt
      case_name             benchmark 输出标签
      verbose               是否打印详细进度；benchmark 应设 False 以免 I/O 拖慢计时

    返回 dict:
      solve_time_s          主时间步循环净耗时（秒，含 cuda.synchronize）
      Nt, grid_label, total_grid_shape, device_str, dt, Delta, Rmax, bottom_extra
      TL, rrec_save         （benchmark 模式为 None）
    """

    # ======== device / dtype（函数级局部变量，嵌套函数通过闭包自动捕获）========
    if force_device is not None:
        device = force_device
    else:
        device = _GLOBAL_DEVICE
    dtype = _GLOBAL_DTYPE
    device_str = device.type

    # benchmark 模式下默认关掉 plot 和 save
    if benchmark:
        disable_plot = True
        disable_save = True

    def _v(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    _v('=' * 70)
    _v(f'  FDTD柱坐标浅海声传播 - 弹性海底 + CFS-PML  [V7{"-BENCH" if benchmark else ""}]')
    if case_name:
        _v(f'  case = {case_name}   device = {device_str.upper()}')
    _v('=' * 70)
    _v()

    # ==================== 验证阶数 ====================
    if spatial_order % 2 != 0 or spatial_order < 2 or spatial_order > 8:
        raise ValueError('spatial_order必须是2, 4, 6, 8之一！')

    _v(f'【空间精度】{spatial_order}阶有限差分')
    _v()

    # ==================== 物理参数 ====================
    c_w = 1500.0
    rho_w = 1000.0
    H = 100.0

    cp_b = float(os.environ.get('FDTD_CP_B', '1800.0'))
    cs_b = float(os.environ.get('FDTD_CS_B', '600'))
    rho_b = 1800.0
    alpha_p_dB = float(os.environ.get('FDTD_ALPHA_P_DB', '0'))
    alpha_s_dB = float(os.environ.get('FDTD_ALPHA_S_DB', '0'))

    # benchmark 默认算例：30 Hz 弹性海底无衰减
    if benchmark:
        cp_b = float(os.environ.get('FDTD_BENCH_CP_B', '1800.0'))
        cs_b = float(os.environ.get('FDTD_BENCH_CS_B', '600.0'))
        alpha_p_dB = float(os.environ.get('FDTD_BENCH_ALPHA_P_DB', '0'))
        alpha_s_dB = float(os.environ.get('FDTD_BENCH_ALPHA_S_DB', '0'))

    f0 = float(os.environ.get('FDTD_F0', '30.0'))
    if benchmark:
        f0 = float(os.environ.get('FDTD_BENCH_F0', '30.0'))

    zs = 80.0
    Ncyc = 10

    # --- 网格离散参数（支持函数参数覆盖）---
    Delta = Delta_override if Delta_override is not None else float(os.environ.get('FDTD_DELTA', '0.5'))
    dr = Delta
    dz = Delta
    Rmax = Rmax_override if Rmax_override is not None else float(os.environ.get('FDTD_RMAX', '5000.0'))
    Npml = int(os.environ.get('FDTD_NPML', '100'))
    bottom_extra = bottom_extra_override if bottom_extra_override is not None \
        else float(os.environ.get('FDTD_BOTTOM_EXTRA', '200.0'))

    mu_b = rho_b * cs_b ** 2
    lambda_b = rho_b * cp_b ** 2 - 2 * mu_b
    lambda_w = rho_w * c_w ** 2
    mu_w = 0.0

    _v(f'【海水参数】 c = {c_w} m/s, rho = {rho_w} kg/m3')
    _v(f'【弹性海底】 cp = {cp_b} m/s, cs = {cs_b} m/s, rho = {rho_b} kg/m3')
    _v(f'           lambda = {lambda_b:.2e} Pa, mu = {mu_b:.2e} Pa')
    _v(f'           alpha_p = {alpha_p_dB} dB/lambda, alpha_s = {alpha_s_dB} dB/lambda')
    _v()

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
    _v(f'【vr/r 插值系数】')
    interp_coeffs_np, interp_M = compute_lagrange_interp_coeffs(spatial_order, verbose=verbose)
    interp_coeffs = torch.tensor(interp_coeffs_np, device=device, dtype=dtype)
    n_interp = len(interp_coeffs)
    _v()

    # ==================== 时间步长 ====================
    cmax = max(c_w, cp_b)
    CFL = {2: 0.60, 4: 0.50, 6: 0.45, 8: 0.40}[spatial_order]
    dt = CFL * Delta / (cmax * np.sqrt(2))

    _v(f'【稳定性参数】 CFL = {CFL}, dt = {dt:.2e} s')
    _v()

    # ==================== 网格划分 ====================
    rmax = Rmax + Npml * dr
    zmax = H + bottom_extra + Npml * dz

    NRt = round(rmax / dr) + 1          # 含 PML 的总计算网格水平点数
    NZt = round(zmax / dz) + 1          # 含 PML 的总计算网格垂直点数
    NZw = int(round(H / dz))

    NR_phys = int(round(Rmax / Delta))  # 物理域网格（不含 PML）
    NZ_phys = int(round((H + bottom_extra) / Delta))
    grid_label = f'{NR_phys} x {NZ_phys}'
    total_grid_shape = (NRt, NZt)

    is_ = 0
    js = int(round(zs / dz))

    _v(f'【网格信息】')
    _v(f'  物理域网格: {NR_phys} x {NZ_phys} (含PML总={NRt}x{NZt}, 共{NRt*NZt/1e4:.2f}万)')
    _v(f'  水深网格: NZw = {NZw} (H = {H}m)')
    _v(f'  声源位置: is = {is_} (r=0m), js = {js} (z={js * dz:.0f}m)')
    _v()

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

    # ==================== 声源 ====================
    Tp = Ncyc / f0
    _full_modal = int(os.environ.get('FDTD_FULL_MODAL', '0'))
    if _full_modal and cs_b > 0:
        c_scholte = cs_b * 0.88
        t_end = Rmax / c_scholte + Tp + 0.5
        _v('  【模式】完整模态（含Scholte波）', flush=True)
    else:
        t_end = Rmax / c_w + Tp + 0.5
        _v('  【模式】水中声场对比模式', flush=True)
    Nt = round(t_end / dt) + 1

    # —— benchmark 可裁剪 Nt ——
    _Nt_limit = Nt_limit if Nt_limit > 0 else BENCH_NT_LIMIT
    if _Nt_limit > 0 and Nt > _Nt_limit:
        _v(f'  【benchmark】Nt 从 {Nt} 裁剪到 {_Nt_limit}')
        Nt = _Nt_limit

    t_arr_np = np.arange(Nt) * dt
    source_amplitude = 2.2
    src_np = np.zeros(Nt)
    on = t_arr_np <= Tp
    src_np[on] = source_amplitude * np.sin(2 * np.pi * f0 * t_arr_np[on])
    src = torch.tensor(src_np, device=device, dtype=dtype)

    _v(f'【时间参数】 Tp = {Tp:.3f}s, t_end = {t_end:.3f}s, Nt = {Nt}')

    # ==================== 录音降采样 ====================
    rec_oversample = float(os.environ.get('FDTD_REC_OVERSAMPLE', '10'))
    fs_full = 1.0 / dt
    rec_skip = max(1, int(round(fs_full / (rec_oversample * f0))))
    fs_rec = fs_full / rec_skip
    Nt_rec = (Nt - 1) // rec_skip + 1

    _v(f'【录音优化】')
    _v(f'  FDTD采样率 = {fs_full:.0f} Hz, 录音采样率 = {fs_rec:.0f} Hz')
    _v(f'  录音间隔 = 每{rec_skip}步录1次, 录音总步数 = {Nt_rec} (原{Nt}步)')
    _v()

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

    b_r_m = ext_bk_r(b_r);      a_r_m = ext_a_r(a_r);      k_r_m = ext_bk_r(kappa_r)
    b_z_m = ext_bk_z(b_z);      a_z_m = ext_a_z(a_z);      k_z_m = ext_bk_z(kappa_z)
    b_rh_m = ext_bk_r(b_r_half);a_rh_m = ext_a_r(a_r_half);k_rh_m = ext_bk_r(kappa_r_half)
    b_zh_m = ext_bk_z(b_z_half);a_zh_m = ext_a_z(a_z_half);k_zh_m = ext_bk_z(kappa_z_half)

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
    _v(f'【录音显存】{_rec_mem_MB:.1f} MB')
    _v()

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
        srr[:, pad] = 0.0;  szz[:, pad] = 0.0
        spp[:, pad] = 0.0;  srz[:, pad] = 0.0
        srr[:pad, :] = srr[pad + 1:2 * pad + 1, :].flip(0)
        szz[:pad, :] = szz[pad + 1:2 * pad + 1, :].flip(0)
        spp[:pad, :] = spp[pad + 1:2 * pad + 1, :].flip(0)
        srz[:pad, :] = -srz[pad:2 * pad, :].flip(0)
        srr[:, :pad] = -srr[:, pad + 1:2 * pad + 1].flip(1)
        szz[:, :pad] = -szz[:, pad + 1:2 * pad + 1].flip(1)
        spp[:, :pad] = -spp[:, pad + 1:2 * pad + 1].flip(1)
        srz[:, :pad] = -srz[:, pad:2 * pad].flip(1)
        srr[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0
        szz[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0
        spp[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0
        srz[pad + NRt - 2:pad + NRt - 2 + pad, :] = 0.0
        srr[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0
        szz[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0
        spp[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0
        srz[:, pad + NZt - 2:pad + NZt - 2 + pad] = 0.0

    def ghost_v():
        vr[:pad, :] = -vr[pad:2 * pad, :].flip(0)
        vz[:pad, :] = vz[pad + 1:2 * pad + 1, :].flip(0)
        vz[:, :pad] = vz[:, pad:2 * pad].flip(1)
        vr[pad + NRt - 1:pad + NRt - 1 + pad, :] = 0.0
        vz[pad + NRt:pad + NRt + pad, :] = 0.0
        vr[:, pad + NZt - 1:pad + NZt - 1 + pad] = 0.0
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

    # ==================== [STAGE 1 OPT] 新增循环外预分配缓冲 ====================
    # 取消主循环里 0.5*(a+b)、(a-b)/r、a/r、torch.zeros((...)) 的每步分配
    _buf_srr_at_vr = torch.empty((i2_vr - i1_vr, j2_vr - j1_vr),
                                 device=device, dtype=dtype)
    _buf_spp_at_vr = torch.empty((i2_vr - i1_vr, j2_vr - j1_vr),
                                 device=device, dtype=dtype)
    _buf_srz_at_vz = torch.empty((i2_vz - i1_vz, j2_vz - j1_vz),
                                 device=device, dtype=dtype)
    # 取代原循环里每步 vr_at_s = torch.zeros((i2_s-i1_s, j2_s-j1_s), ...)
    _buf_vr_at_s = torch.empty((i2_s - i1_s, j2_s - j1_s),
                               device=device, dtype=dtype)
    # σ_rr / σ_zz / σ_pp 三组更新共用一个 RHS 累加缓冲
    _buf_s_rhs = torch.empty((i2_s - i1_s, j2_s - j1_s),
                             device=device, dtype=dtype)
    # r=0 边界 1D 导数缓冲
    _buf_dvr_dr_0 = torch.empty(j_range_r0.numel(), device=device, dtype=dtype)
    _buf_dvz_dz_0 = torch.empty(j_range_r0.numel(), device=device, dtype=dtype)

    # ==================== [STAGE 1 OPT] 预计算常量（不变量提到循环外） ====================
    # 数学含义不变；仅改变运算组织方式（以乘法/常量预乘替代每步 div / scalar*tensor）。
    #
    # (1) 1/r —— 把 / r 替换为 * inv_r
    _inv_r_vr_2d = (1.0 / _r_vr_2d).contiguous()
    _inv_r_p_vz_2d = (1.0 / _r_p_vz_2d).contiguous()
    _inv_r_s_2d = (1.0 / _r_s_2d).contiguous()

    # (2) PML 的 1/κ —— 必须 .contiguous() 物化成完整 2D
    # 注意：之前用 expand 不 contiguous 看似省显存，但 stride=0 的虚拟广播
    # 张量在 in-place elementwise (val.mul_(inv_k_slice)) 中会走慢路径，
    # 每步 8 次 PML 的吞吐被拖累。物化代价仅 ~50MB/case，换回 fast path 值得。
    def _make_inv_k_r(kappa_1d):
        out = torch.ones(NRe, device=device, dtype=dtype)
        out[pad:pad + NRt] = 1.0 / kappa_1d
        return out.view(-1, 1).expand(-1, NZe).contiguous()

    def _make_inv_k_z(kappa_1d):
        out = torch.ones(NZe, device=device, dtype=dtype)
        out[pad:pad + NZt] = 1.0 / kappa_1d
        return out.view(1, -1).expand(NRe, -1).contiguous()

    inv_k_r_m = _make_inv_k_r(kappa_r)
    inv_k_z_m = _make_inv_k_z(kappa_z)
    inv_k_rh_m = _make_inv_k_r(kappa_r_half)
    inv_k_zh_m = _make_inv_k_z(kappa_z_half)

    # 切片后保持 contiguous（沿连续 dim 的切片自动 contiguous）
    _pml_vr_inv_k_rh = inv_k_rh_m[i1_vr:i2_vr, j1_vr:j2_vr].contiguous()
    _pml_vr_inv_k_z = inv_k_z_m[i1_vr:i2_vr, j1_vr:j2_vr].contiguous()
    _pml_vz_inv_k_r = inv_k_r_m[i1_vz:i2_vz, j1_vz:j2_vz].contiguous()
    _pml_vz_inv_k_zh = inv_k_zh_m[i1_vz:i2_vz, j1_vz:j2_vz].contiguous()
    _pml_s_inv_k_r = inv_k_r_m[i1_s:i2_s, j1_s:j2_s].contiguous()
    _pml_s_inv_k_z = inv_k_z_m[i1_s:i2_s, j1_s:j2_s].contiguous()
    _pml_srz_inv_k_zh = inv_k_zh_m[i1_srz:i2_srz, j1_srz:j2_srz].contiguous()
    _pml_srz_inv_k_rh = inv_k_rh_m[i1_srz:i2_srz, j1_srz:j2_srz].contiguous()
    # 完整 2D 已切片提取后, 释放中间 NRe×NZe 张量
    del inv_k_r_m, inv_k_z_m, inv_k_rh_m, inv_k_zh_m

    # (3) dt × 常量场 预乘（原循环每步算 dt/rho、dt*lam 等，全部提前算好）
    _dt_over_rho_vr = (dt / _rho_vr_sl).contiguous()
    _dt_over_rho_vz = (dt / _rho_vz_sl).contiguous()
    _dt_lam_s = (dt * _lam_s).contiguous()
    _dt_lam2mu_s = (dt * _lam2mu_s).contiguous()
    _dt_2alpha_p_s = ((2.0 * dt) * _ap_s).contiguous()
    _dt_mu_at_srz = (dt * mu_at_srz_pre).contiguous()
    _dt_2alpha_s_srz = ((2.0 * dt) * as_at_srz_pre).contiguous()

    # (4) r=0 边界常量预计算（数学含义不变，只是把 dt × 系数 提前算好）
    _lam_0 = lam_ext[is_ext, j_range_r0]
    _mu_0 = mu_ext[is_ext, j_range_r0]
    _ap_0 = alpha_p_ext[is_ext, j_range_r0]
    _dt_2lam_2mu_0 = dt * (2.0 * _lam_0 + 2.0 * _mu_0)   # 用于 srr / spp 中 dvr/dr 系数
    _dt_lam_0 = dt * _lam_0                              # 用于 srr / spp 中 dvz/dz 系数
    _dt_2lam_0 = dt * (2.0 * _lam_0)                     # 用于 szz 中 dvr/dr 系数
    _dt_lam_2mu_0 = dt * (_lam_0 + 2.0 * _mu_0)          # 用于 szz 中 dvz/dz 系数
    _dt_2ap_0 = dt * (2.0 * _ap_0)                       # 三组 σ 的衰减系数

    # (5) r=0 标量除法转乘法
    _inv_half_Delta = 1.0 / (0.5 * Delta)
    _inv_Delta = 1.0 / Delta

    # (6) 把插值 / 差分系数转成 Python float 列表，
    #     循环里用 add_(other, alpha=float) 替代 tensor·scalar 乘法 + add_，
    #     可以省去每步一次 mul kernel + 一次中间分配。
    _interp_coeffs_py = [float(c) for c in interp_coeffs_np]
    _coef_py = [float(c) for c in coef.detach().cpu().tolist()]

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

    # ==================== [STAGE 1 OPT] apply_pml: in-place / out-buffer ====================
    # 原版本 apply_pml 一次调用产生 3 次新张量分配:
    #     (1) a_slice * val
    #     (2) val / k_slice
    #     (3) (val / k_slice) + mem_slice   <- 函数返回值
    # 一个时间步要调用 8 次 PML, 即每步 24 次张量分配 + 24 次 kernel launch (含释放).
    #
    # in-place 版本:
    #     mem ← b * mem + a * val      (mem_slice.mul_(b_slice).addcmul_(a_slice, val))
    #     val ← val / k + mem          (val.mul_(inv_k_slice).add_(mem_slice))
    # 把 PML 校正后的导数原地写回 val (即调用方传入的输出 buffer 本身),
    # 调用方后续直接使用 val 即可, 无需新变量承接. 0 次新分配.
    #
    # 数学上完全等价于原 apply_pml: 仅把除法 / k 替换成乘法 * inv_k (循环外预算好),
    # 仅把 a * val + mem 折叠成 addcmul_. PML 公式与 benchmark 口径不变.
    #
    # [STAGE 2 P0] 注意: 这里去掉了 @torch.jit.script 装饰器.
    # 原因: 后面 step_velocity / step_stress 会用 torch.compile 包裹,
    # compile 的 Inductor 后端只有在能"看见"被调函数体的情况下才能跨调用做 fusion.
    # 如果 apply_pml_inplace 是 jit.script 编译过的 ScriptFunction, Inductor
    # 把它当黑盒, 无法跨 8 次 PML 调用做 kernel fusion -- 这正是 P0 想要的核心收益.
    # eager fallback 路径上少了 jit.script 的少量调度优化, 但只占总时间 ~5%, 可接受.
    def apply_pml_inplace(mem_slice, val, b_slice, a_slice, inv_k_slice):
        # mem ← b*mem + a*val   (用 addcmul_ 融合 mem += a*val 的乘加, 0 次中间分配)
        mem_slice.mul_(b_slice).addcmul_(a_slice, val)
        # val ← val * inv_k + mem   (PML-corrected derivative 原地替换 val)
        val.mul_(inv_k_slice).add_(mem_slice)
        return val

    # ==================== 主循环准备 ====================
    _v('=' * 70)
    _v(f'  开始{spatial_order}阶弹性海底FDTD计算 [V7{"-BENCH" if benchmark else ""}]  device={device_str.upper()}')
    _v('=' * 70)
    _v()

    if device_str == 'cuda':
        torch.cuda.empty_cache()

    # ==================== [STAGE 2 P0] step 级闭包定义 ====================
    # 把主循环的「速度核」(Step 3+4) 和「应力核」(Step 6+7) 抽成两个嵌套闭包.
    # 闭包捕获所有 buffer / 切片视图 / 索引常量, 不接收时间步 n, 不做源注入,
    # 不做录音, 不做 ghost. 这样后面可以对它们整体上 torch.compile.
    #
    # 数学逻辑 100% 等同于 Stage 1 内联代码; 只是改变代码组织.
    # 在 eager 模式下两者结果应逐 bit 一致.
    def step_velocity():
        # ============ Step 3: vr ============
        dsrr_dr = diff_forward_r(srr, i1_vr, i2_vr, j1_vr, j2_vr, _buf_vr)
        apply_pml_inplace(_mem_dsrr_dr_vr, dsrr_dr,
                          _pml_vr_b_rh, _pml_vr_a_rh, _pml_vr_inv_k_rh)
        dsrz_dz = diff_backward_z(srz, i1_vr, i2_vr, j1_vr, j2_vr, _pml_vr)
        apply_pml_inplace(_mem_dsrz_dz_vr, dsrz_dz,
                          _pml_vr_b_z, _pml_vr_a_z, _pml_vr_inv_k_z)

        torch.add(srr[i1_vr:i2_vr, j1_vr:j2_vr],
                  srr[i1_vr + 1:i2_vr + 1, j1_vr:j2_vr], out=_buf_srr_at_vr)
        _buf_srr_at_vr.mul_(0.5)
        torch.add(spp[i1_vr:i2_vr, j1_vr:j2_vr],
                  spp[i1_vr + 1:i2_vr + 1, j1_vr:j2_vr], out=_buf_spp_at_vr)
        _buf_spp_at_vr.mul_(0.5)
        _buf_srr_at_vr.sub_(_buf_spp_at_vr).mul_(_inv_r_vr_2d)

        dsrr_dr.add_(dsrz_dz).add_(_buf_srr_at_vr)
        dsrr_dr.mul_(_dt_over_rho_vr)
        _vr_region.add_(dsrr_dr)

        # ============ Step 4: vz ============
        dsrz_dr = diff_backward_r(srz, i1_vz, i2_vz, j1_vz, j2_vz, _buf_vz)
        apply_pml_inplace(_mem_dsrz_dr_vz, dsrz_dr,
                          _pml_vz_b_r, _pml_vz_a_r, _pml_vz_inv_k_r)
        dszz_dz = diff_forward_z(szz, i1_vz, i2_vz, j1_vz, j2_vz, _pml_vz)
        apply_pml_inplace(_mem_dszz_dz_vz, dszz_dz,
                          _pml_vz_b_zh, _pml_vz_a_zh, _pml_vz_inv_k_zh)

        torch.add(srz[i1_vz - 1:i2_vz - 1, j1_vz:j2_vz],
                  srz[i1_vz:i2_vz, j1_vz:j2_vz], out=_buf_srz_at_vz)
        _buf_srz_at_vz.mul_(0.5)
        _buf_srz_at_vz.mul_(_inv_r_p_vz_2d)

        dsrz_dr.add_(dszz_dz).add_(_buf_srz_at_vz)
        dsrz_dr.mul_(_dt_over_rho_vz)
        _vz_region.add_(dsrz_dr)

    def step_stress():
        # ============ Step 6: sigma_rr / sigma_zz / sigma_pp ============
        dvr_dr_val = diff_backward_r(vr, i1_s, i2_s, j1_s, j2_s, _buf_s)
        apply_pml_inplace(_mem_dvr_dr_s, dvr_dr_val,
                          _pml_s_b_r, _pml_s_a_r, _pml_s_inv_k_r)
        dvz_dz_val = diff_backward_z(vz, i1_s, i2_s, j1_s, j2_s, _pml_s)
        apply_pml_inplace(_mem_dvz_dz_s, dvz_dz_val,
                          _pml_s_b_z, _pml_s_a_z, _pml_s_inv_k_z)

        # vr_at_s = sum_k coeff_k * vr[i+offset, j]   -> 复用 _buf_vr_at_s
        _buf_vr_at_s.zero_()
        for k in range(n_interp):
            offset = -interp_M + k
            _buf_vr_at_s.add_(vr[i1_s + offset:i2_s + offset, j1_s:j2_s],
                              alpha=_interp_coeffs_py[k])
        _buf_vr_at_s.mul_(_inv_r_s_2d)

        # σ_rr
        torch.mul(_dt_lam2mu_s, dvr_dr_val, out=_buf_s_rhs)
        _buf_s_rhs.addcmul_(_dt_lam_s, dvz_dz_val)
        _buf_s_rhs.addcmul_(_dt_lam_s, _buf_vr_at_s)
        _buf_s_rhs.addcmul_(_dt_2alpha_p_s, _srr_s, value=-1.0)
        _srr_s.add_(_buf_s_rhs)

        # σ_zz
        torch.mul(_dt_lam_s, dvr_dr_val, out=_buf_s_rhs)
        _buf_s_rhs.addcmul_(_dt_lam2mu_s, dvz_dz_val)
        _buf_s_rhs.addcmul_(_dt_lam_s, _buf_vr_at_s)
        _buf_s_rhs.addcmul_(_dt_2alpha_p_s, _szz_s, value=-1.0)
        _szz_s.add_(_buf_s_rhs)

        # σ_pp
        torch.mul(_dt_lam_s, dvr_dr_val, out=_buf_s_rhs)
        _buf_s_rhs.addcmul_(_dt_lam_s, dvz_dz_val)
        _buf_s_rhs.addcmul_(_dt_lam2mu_s, _buf_vr_at_s)
        _buf_s_rhs.addcmul_(_dt_2alpha_p_s, _spp_s, value=-1.0)
        _spp_s.add_(_buf_s_rhs)

        # ============ Step 7: sigma_rz ============
        dvr_dz_val = diff_forward_z(vr, i1_srz, i2_srz, j1_srz, j2_srz, _buf_srz)
        apply_pml_inplace(_mem_dvr_dz_srz, dvr_dz_val,
                          _pml_srz_b_zh, _pml_srz_a_zh, _pml_srz_inv_k_zh)
        dvz_dr_val = diff_forward_r(vz, i1_srz, i2_srz, j1_srz, j2_srz, _pml_srz)
        apply_pml_inplace(_mem_dvz_dr_srz, dvz_dr_val,
                          _pml_srz_b_rh, _pml_srz_a_rh, _pml_srz_inv_k_rh)

        dvr_dz_val.add_(dvz_dr_val)
        dvr_dz_val.mul_(_dt_mu_at_srz)
        dvr_dz_val.addcmul_(_dt_2alpha_s_srz, _srz_srz, value=-1.0)
        _srz_srz.add_(dvr_dz_val)

    # ==================== [STAGE 2 P0] torch.compile 平台门控 + 三层 fallback ====================
    # 1. Linux/WSL + CUDA + PyTorch 2.x: 尝试 compile, 失败回退到 eager
    # 2. Windows: 跳过 compile (torch.compile 在 Windows 原生上历史问题较多)
    # 3. CPU 模式: 跳过 compile (P0 仅针对 GPU)
    # 4. PyTorch < 2.0: 跳过 compile (没有 torch.compile)
    #
    # 用 step_velocity_fn / step_stress_fn 两个引用做"打/不打 compile"切换,
    # 主循环只调用这两个引用, 不需要每步判断.
    _is_windows = (os.name == 'nt')
    _torch_major = int(torch.__version__.split('.')[0])
    step_velocity_fn = step_velocity
    step_stress_fn = step_stress
    _compile_status = 'eager (默认)'

    # ==================== [STAGE 2 P0a] mark_static_address ====================
    # 在 torch.compile 之前, 把跨步持久 + 会被 in-place mutate 的 14 个张量
    # 标记为静态地址, 消除 "skipping cudagraphs due to mutated inputs" 告警,
    # 让 CUDAGraph Trees 真正录制.
    #
    # API 检测策略 (版本鲁棒):
    #   1. torch.compiler.mark_static_address   (2.5+ 公开 API)
    #   2. torch._dynamo.mark_static_address    (2.1-2.4 内部 API)
    #   3. 都没有 -> 跳过, 不影响现有 20× 基线
    _mark_static_fn = None
    _mark_static_api = None
    if device_str == 'cuda' and not _is_windows and _torch_major >= 2:
        try:
            _mark_static_fn = getattr(torch.compiler, 'mark_static_address', None)
            if _mark_static_fn is not None:
                _mark_static_api = 'torch.compiler.mark_static_address'
        except Exception:
            _mark_static_fn = None
        if _mark_static_fn is None:
            try:
                import torch._dynamo as _dynamo_mod
                _mark_static_fn = getattr(_dynamo_mod, 'mark_static_address', None)
                if _mark_static_fn is not None:
                    _mark_static_api = 'torch._dynamo.mark_static_address'
            except Exception:
                _mark_static_fn = None

    _mark_static_status = 'mark_static_address 跳过 (非 CUDA/Windows/旧版)'
    _mark_static_count = 0
    if _mark_static_fn is not None:
        # 只标"跨步持久 + 会被 in-place 修改"的 14 个张量, 不多不少.
        # - 6 个主场: 跨步持有物理状态, step 内会被 .add_() 累加
        # - 8 个 PML memory: 跨步有状态, step 内会被 apply_pml_inplace 更新
        # _buf_* 是 step 内临时工作缓冲, 不需要标 (不会触发 mutated-inputs 告警).
        # _dt_* / _inv_r_* / _pml_*_b_* / _pml_*_a_* / _pml_*_inv_k_* 是只读常量, 不需要标.
        _static_main_fields = [vr, vz, srr, szz, spp, srz]
        _static_pml_mems = [mem_dvr_dr, mem_dvz_dz, mem_dvr_dz, mem_dvz_dr,
                            mem_dsrr_dr, mem_dsrz_dz, mem_dsrz_dr, mem_dszz_dz]
        _static_targets = _static_main_fields + _static_pml_mems
        try:
            for _t in _static_targets:
                _mark_static_fn(_t)
                _mark_static_count += 1
            _mark_static_status = (f'{_mark_static_api} 已标记 '
                                   f'{_mark_static_count} 个张量 '
                                   f'(主场 {len(_static_main_fields)} 个 '
                                   f'+ PML memory {len(_static_pml_mems)} 个)')
        except Exception as _e_mark:
            # 标记失败也不中断流程, 继续走 Stage 2 P0 路径
            _mark_static_status = f'mark_static_address 失败, 继续 P0 路径: {_e_mark}'

    _v(f'  [STAGE 2 P0a] {_mark_static_status}', flush=True)

    if device_str != 'cuda':
        _compile_status = 'compile 跳过 (非 CUDA 模式)'
    elif _is_windows:
        _compile_status = 'compile 跳过 (Windows 平台)'
    elif _torch_major < 2:
        _compile_status = f'compile 跳过 (PyTorch {torch.__version__} < 2.0)'
    else:
        try:
            step_velocity_fn = torch.compile(step_velocity, mode='reduce-overhead')
            step_stress_fn = torch.compile(step_stress, mode='reduce-overhead')
            _compile_status = 'compile 已启用 (mode=reduce-overhead, CUDA Graphs)'
        except Exception as _e_compile:
            # 三层兜底: 任何异常立刻回到 eager 闭包, 程序继续运行
            step_velocity_fn = step_velocity
            step_stress_fn = step_stress
            _compile_status = f'compile 失败, fallback 到 eager: {_e_compile}'

    _v(f'  [STAGE 2 P0] step_velocity / step_stress -> {_compile_status}', flush=True)

    # 注: apply_pml_inplace 不再单独 jit.script (Stage 2 P0 已说明).
    # 它的执行模式取决于调用者: 在 step_velocity_fn / step_stress_fn 内被 compile
    # 时, 由 Inductor fuse; 在 eager fallback 路径上以 Python 函数方式调用.

    irec_t = torch.tensor(irec, device=device, dtype=torch.long)
    jrec_t = torch.tensor(jrec, device=device, dtype=torch.long)

    torch.set_grad_enabled(False)

    progress_every = max(1, int(os.environ.get('FDTD_PROGRESS_EVERY', '2000')))
    rec_idx = 0

    # ======== 精确计时：GPU同步后开始 ========
    if device_str == 'cuda':
        torch.cuda.synchronize()
    solve_start = time.time()

    for n in range(Nt):
        # Step 1: ghost (UNCHANGED — 不改 ghost 数学含义)
        ghost_stress()

        # Step 2: 声源 (UNCHANGED)
        if n < len(src):
            srr[is_ext, js_ext] -= src[n]
            szz[is_ext, js_ext] -= src[n]
            spp[is_ext, js_ext] -= src[n]

        # ============ [STAGE 2 P0] Step 3+4: 速度核 (compile 或 eager) ============
        # 内部含: vr 更新 + vz 更新, 以及 PML / cyl_term / dt*1/rho 预乘累加.
        # 全部 buffer / 切片 / 索引常量通过闭包捕获, 不需要传参.
        step_velocity_fn()

        # Step 5: ghost v (UNCHANGED)
        ghost_v()

        # ============ [STAGE 2 P0] Step 6+7: 应力核 (compile 或 eager) ============
        # 内部含: σ_rr / σ_zz / σ_pp 三组更新 + σ_rz 更新.
        # 含 vr/r 高阶插值循环 (n_interp 在 trace 时为 Python 常量, 会被 unroll).
        step_stress_fn()

        # Step 8: 界面清零 (UNCHANGED)
        if n % 100 == 0:
            srz[:, pad:jintf] = 0.0

        # ============ [STAGE 1 OPT] Step 9: r=0 洛必达 ============
        # 结构与原版一致 (保留 spatial_order 分支), 只把每步的 dvr_dr_0 / dvz_dz_0
        # 改用预分配的 1D 缓冲, 把 / Delta 换成 * inv_Delta, 把 dt × 系数 用预乘常量.
        j_v = j_range_r0
        if spatial_order == 2:
            torch.mul(vr[is_ext, j_v], _inv_half_Delta, out=_buf_dvr_dr_0)
            torch.sub(vz[is_ext, j_v], vz[is_ext, j_v - 1], out=_buf_dvz_dz_0)
            _buf_dvz_dz_0.mul_(_inv_Delta)
        else:
            _buf_dvr_dr_0.zero_()
            _buf_dvz_dz_0.zero_()
            for k in range(num_coef):
                _buf_dvr_dr_0.add_(vr[is_ext + k, j_v], alpha=2.0 * _coef_py[k])
                _buf_dvz_dz_0.add_(vz[is_ext, j_v + k], alpha=_coef_py[k])
                _buf_dvz_dz_0.add_(vz[is_ext, j_v - 1 - k], alpha=-_coef_py[k])
            _buf_dvr_dr_0.mul_(_inv_Delta)
            _buf_dvz_dz_0.mul_(_inv_Delta)

        # σ 更新: 数学形式不变, 只把 dt × (lam, mu, alpha) 系数全部预乘到常量上.
        # advanced indexing (j_v 为 tensor) 的写回行为与原版完全一致, 不动结构.
        srr[is_ext, j_v] += (_dt_2lam_2mu_0 * _buf_dvr_dr_0
                             + _dt_lam_0 * _buf_dvz_dz_0
                             - _dt_2ap_0 * srr[is_ext, j_v])
        szz[is_ext, j_v] += (_dt_2lam_0 * _buf_dvr_dr_0
                             + _dt_lam_2mu_0 * _buf_dvz_dz_0
                             - _dt_2ap_0 * szz[is_ext, j_v])
        spp[is_ext, j_v] += (_dt_2lam_2mu_0 * _buf_dvr_dr_0
                             + _dt_lam_0 * _buf_dvz_dz_0
                             - _dt_2ap_0 * spp[is_ext, j_v])

        # Step 10: 海面 (UNCHANGED)
        srr[:, pad] = 0.0;  szz[:, pad] = 0.0;  spp[:, pad] = 0.0

        # Step 11: 降采样录音 (UNCHANGED — 不改 benchmark 录音口径)
        if n % rec_skip == 0 and rec_idx < Nt_rec:
            prec[:, :, rec_idx] = -szz[irec_t[:, None], jrec_t[None, :]]
            prec_ref[rec_idx] = -szz[i_ref, j_ref]
            rec_idx += 1

        # —— 进度打印：benchmark 下 verbose=False，这里完全跳过，不产生任何 I/O ——
        if verbose and (n % progress_every == 0 or n == Nt - 1):
            progress = (n + 1) / Nt * 100
            elapsed = time.time() - solve_start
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

    # ======== 精确计时：GPU同步后结束 ========
    if device_str == 'cuda':
        torch.cuda.synchronize()
    solve_time_s = time.time() - solve_start

    _v(f'\n\n主循环完成！用时 {solve_time_s:.3f} 秒 (录音{rec_idx}帧)  [device={device_str.upper()}]')
    _v()

    # ======== benchmark 模式：到此为止 ========
    if benchmark:
        del vr, vz, srr, szz, spp, srz
        del mem_dvr_dr, mem_dvz_dz, mem_dvr_dz, mem_dvz_dr
        del mem_dsrr_dr, mem_dsrz_dz, mem_dsrz_dr, mem_dszz_dz
        del prec, prec_ref
        if device_str == 'cuda':
            torch.cuda.empty_cache()

        return {
            'solve_time_s': solve_time_s,
            'Nt': Nt,
            'grid_label': grid_label,
            'total_grid_shape': total_grid_shape,
            'device_str': device_str,
            'case_name': case_name,
            'dt': dt,
            'Delta': Delta,
            'Rmax': Rmax,
            'bottom_extra': bottom_extra,
            'TL': None,
            'rrec_save': None,
        }

    # ==================== 后处理（正常模式） ====================
    _v('【后处理】GPU->CPU传输...', flush=True)
    prec_np = prec.cpu().numpy()
    prec_ref_np = prec_ref.cpu().numpy()

    _v('【传播损失计算】')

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

    _v(f'  1m参考点: |P_ref| = {P_ref_f0:.6e}')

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

    _v('  传播损失计算完成')
    _v()

    # ==================== 绘图 ====================
    if not (disable_plot or ENV_DISABLE_PLOT):
        plt.figure(figsize=(14, 6))
        plt.subplot(1, 2, 1)
        plt.plot(rrec_save / 1000, TL[:, 0], 'b-', linewidth=1.5)
        plt.xlabel('距离 / km');  plt.ylabel('传播损失 / dB')
        plt.title(f'接收深度 20m (f0={int(f0)}Hz, 弹性海底)')
        plt.xlim([0, Rmax / 1000]);  plt.ylim([-80, -20]);  plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(rrec_save / 1000, TL[:, 1], 'b-', linewidth=1.5)
        plt.xlabel('距离 / km');  plt.ylabel('传播损失 / dB')
        plt.title(f'接收深度 80m (f0={int(f0)}Hz, 弹性海底)')
        plt.xlim([0, Rmax / 1000]);  plt.ylim([-80, -20]);  plt.grid(True)

        plt.suptitle(f'FDTD弹性海底V7 {spatial_order}阶 cp={cp_b} cs={cs_b} ({solve_time_s:.1f}s)', fontsize=14)
        plt.tight_layout()

        out_tag_raw = os.environ.get('FDTD_OUT_TAG', '').strip()
        if out_tag_raw:
            safe_tag = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in out_tag_raw)
            out_tag = f'_{safe_tag}'
        else:
            out_tag = ''

        fig_filename = f'TL_FDTD_elastic_V7_order{spatial_order}_cp{int(cp_b)}_cs{int(cs_b)}_{int(f0)}Hz{out_tag}.png'
        plt.savefig(fig_filename, dpi=150)
        _v(f'图像已保存: {fig_filename}')
    else:
        _v('【跳过绘图】benchmark / disable_plot=True')

    # ==================== 结果 ====================
    r_diag = 1000
    idx_diag = np.argmin(np.abs(rrec_save - r_diag))

    _v()
    _v('=' * 66)
    _v(f'  弹性海底FDTD计算结果 [V7]')
    _v('=' * 66)
    _v(f'  海水: c = {c_w} m/s, rho = {rho_w} kg/m3')
    _v(f'  海底: cp = {cp_b} m/s, cs = {cs_b} m/s, rho = {rho_b} kg/m3')
    _v(f'  空间精度 = {spatial_order}阶, Delta = {Delta} m, dt = {dt:.2e} s')
    _v(f'  录音: 每{rec_skip}步, fs_rec = {fs_rec_actual:.0f} Hz, {rec_idx}帧')
    _v(f'  device = {device_str.upper()}, 主循环耗时 = {solve_time_s:.2f} 秒')
    _v(f'  1m参考点: |P_ref| = {P_ref_f0:.6e}')
    _v(f'  1km处: TL_20m = {TL[idx_diag, 0]:.1f} dB, TL_80m = {TL[idx_diag, 1]:.1f} dB')
    _v('=' * 66)

    # ==================== 保存 .mat ====================
    if not (disable_save or ENV_DISABLE_SAVE):
        _atten_str = f'_ap{alpha_p_dB}as{alpha_s_dB}dB' if (alpha_p_dB > 0 or alpha_s_dB > 0) else '_noatten'
        _delta_str = f'{Delta}'.rstrip('0').rstrip('.')
        save_filename = (f'FDTD_elastic_V7_order{spatial_order}_f{int(f0)}Hz'
                         f'_cp{int(cp_b)}_cs{int(cs_b)}_dx{_delta_str}m{_atten_str}.mat')
        savemat(save_filename, {
            'rrec_save': rrec_save, 'TL': TL, 'Delta': Delta,
            'f0': f0, 'spatial_order': spatial_order,
            'comp_time': solve_time_s, 'Nt': Nt, 'dt': dt,
            'P_ref_f0': P_ref_f0, 'cp_b': cp_b, 'cs_b': cs_b,
            'rho_b': rho_b, 'alpha_p_dB': alpha_p_dB, 'alpha_s_dB': alpha_s_dB,
            'rec_skip': rec_skip, 'fs_rec': fs_rec_actual,
        })
        _v(f'\n结果已保存: {save_filename}')
    else:
        _v('\n【跳过 .mat 保存】benchmark / disable_save=True')

    if not (disable_plot or ENV_DISABLE_PLOT):
        plt.show()

    return {
        'solve_time_s': solve_time_s,
        'Nt': Nt,
        'grid_label': grid_label,
        'total_grid_shape': total_grid_shape,
        'device_str': device_str,
        'case_name': case_name,
        'dt': dt,
        'Delta': Delta,
        'Rmax': Rmax,
        'bottom_extra': bottom_extra,
        'TL': TL,
        'rrec_save': rrec_save,
        'comp_time': solve_time_s,
    }


# ============================================================================
# 单次 benchmark 运行（内部辅助函数）
# ============================================================================
def _run_once(device_obj, case, spatial_order, nt_limit, tag):
    """
    跑一次 FDTD benchmark，返回 (result_dict)。
    每次运行前后显式清理内存，避免多次运行间相互干扰。
    """
    # 运行前清理
    gc.collect()
    if device_obj.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    r = fdtd_elastic_bottom(
        spatial_order=spatial_order,
        force_device=device_obj,
        Rmax_override=case['Rmax'],
        bottom_extra_override=case['bottom_extra'],
        Delta_override=case['Delta'],
        benchmark=True,
        disable_plot=True,
        disable_save=True,
        Nt_limit=nt_limit,
        case_name=tag,
        verbose=False,       # 【关键】benchmark 计时时关闭所有 I/O
    )

    # 运行后清理
    gc.collect()
    if device_obj.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return r


# ============================================================================
# benchmark 入口：论文 2.8 / 表2
# ============================================================================
def run_benchmark_table2(cases=None, spatial_order=2, nt_limit=0,
                         n_warmup=None, n_repeat=None, out_dir='.'):
    """
    CPU vs GPU 主循环耗时对比（用于论文 2.8 小节 表2）。

    论文表2的 benchmark 设计：
        • 物理参数、数值离散格式、dt、Nt 完全相同
        • 仅比较 CPU 与 GPU 主求解耗时
        • 不包含图像绘制与文件写出时间
        • CPU 使用单线程（由脚本顶部环境变量强制）
        • 表中时间值使用多次重复实验的平均值：
              每 case 运行 1 次 warm-up（丢弃）+ 3 次正式运行（取均值）

    参数：
        cases        : list of dict，每个含 name/Rmax/bottom_extra/Delta
                       默认 5000x500 / 7500x500 / 10000x500 (Delta=1.0, H=100)
        spatial_order: 有限差分阶数
        nt_limit     : >0 时裁剪 Nt（用于快速验证流程）
        n_warmup     : warm-up 次数（其结果被丢弃），None 用 BENCH_N_WARMUP=1
        n_repeat     : 正式重复次数（取平均），None 用 BENCH_N_REPEAT=3
        out_dir      : 输出目录

    输出文件：
        benchmark_table2_raw.csv       所有运行的原始时间（含 warmup 标记）
        benchmark_table2_summary.csv   论文表2汇总（平均值）
        benchmark_table2_summary.txt   纯文本表格
    """
    if cases is None:
        # 默认3组：Delta=1m, H=100m, bottom_extra=400m → NZ_phys=500
        cases = [
            dict(name='case1_5000x500',  Rmax=5000.0,  bottom_extra=400.0, Delta=1.0),
            dict(name='case2_7500x500',  Rmax=7500.0,  bottom_extra=400.0, Delta=1.0),
            dict(name='case3_10000x500', Rmax=10000.0, bottom_extra=400.0, Delta=1.0),
        ]

    if n_warmup is None:
        n_warmup = BENCH_N_WARMUP
    if n_repeat is None:
        n_repeat = BENCH_N_REPEAT

    has_cuda = torch.cuda.is_available()

    print()
    print('#' * 72)
    print('#  BENCHMARK (论文 2.8 / 表2): CPU vs GPU 主循环耗时')
    print('#' * 72)
    print(f'  spatial_order = {spatial_order}')
    print(f'  CPU threads   = {torch.get_num_threads()} (单线程模式: {BENCHMARK_MODE})')
    print(f'  GPU available = {has_cuda}')
    if has_cuda:
        print(f'  GPU name      = {torch.cuda.get_device_name(0)}')
    print(f'  cases         = {[c["name"] for c in cases]}')
    print(f'  warm-up × {n_warmup}  +  正式重复 × {n_repeat}（取均值）')
    if nt_limit > 0:
        print(f'  Nt limit      = {nt_limit}')
    print('#' * 72)
    print()

    results = []
    cpu_dev = torch.device('cpu')
    gpu_dev = torch.device('cuda') if has_cuda else None

    for case in cases:
        name = case['name']
        print(f'\n{"=" * 72}')
        print(f'  CASE = {name}   (Rmax={case["Rmax"]}, '
              f'bottom_extra={case["bottom_extra"]}, Delta={case["Delta"]})')
        print(f'{"=" * 72}', flush=True)

        row = {
            'case_name': name,
            'Rmax': case['Rmax'],
            'bottom_extra': case['bottom_extra'],
            'Delta': case['Delta'],
            'spatial_order': spatial_order,
            'grid_label': None,
            'total_grid_shape': None,
            'Nt': None,
            'dt': None,
            'cpu_times_all': [],      # 正式运行（不含 warmup）
            'gpu_times_all': [],
            'cpu_times_warmup': [],
            'gpu_times_warmup': [],
            'cpu_time_mean': None,
            'gpu_time_mean': None,
            'cpu_time_std': None,
            'gpu_time_std': None,
            'speedup': None,
        }

        # ---- CPU: warmup + n_repeat ----
        print(f'\n--- [{name}] CPU  (warmup×{n_warmup} + repeat×{n_repeat}) ---', flush=True)
        for k in range(n_warmup):
            t0 = time.time()
            r = _run_once(cpu_dev, case, spatial_order, nt_limit, f'{name}_CPU_warm{k+1}')
            wall = time.time() - t0
            row['cpu_times_warmup'].append(r['solve_time_s'])
            print(f'  [CPU warmup {k+1}/{n_warmup}] solve={r["solve_time_s"]:.3f}s  '
                  f'(含初始化 wall={wall:.1f}s)  [discarded]', flush=True)
            # 首次 warmup 时记录 case 元信息
            if row['grid_label'] is None:
                row['grid_label'] = r['grid_label']
                row['total_grid_shape'] = f"{r['total_grid_shape'][0]}x{r['total_grid_shape'][1]}"
                row['Nt'] = r['Nt']
                row['dt'] = r['dt']

        for k in range(n_repeat):
            r = _run_once(cpu_dev, case, spatial_order, nt_limit, f'{name}_CPU_rep{k+1}')
            row['cpu_times_all'].append(r['solve_time_s'])
            print(f'  [CPU repeat {k+1}/{n_repeat}] solve={r["solve_time_s"]:.3f}s', flush=True)
            if row['grid_label'] is None:
                row['grid_label'] = r['grid_label']
                row['total_grid_shape'] = f"{r['total_grid_shape'][0]}x{r['total_grid_shape'][1]}"
                row['Nt'] = r['Nt']
                row['dt'] = r['dt']

        if row['cpu_times_all']:
            row['cpu_time_mean'] = float(np.mean(row['cpu_times_all']))
            row['cpu_time_std'] = float(np.std(row['cpu_times_all']))

        # ---- GPU: warmup + n_repeat ----
        if has_cuda:
            print(f'\n--- [{name}] GPU  (warmup×{n_warmup} + repeat×{n_repeat}) ---', flush=True)
            cpu_Nt = row['Nt']
            for k in range(n_warmup):
                t0 = time.time()
                r = _run_once(gpu_dev, case, spatial_order, nt_limit, f'{name}_GPU_warm{k+1}')
                wall = time.time() - t0
                row['gpu_times_warmup'].append(r['solve_time_s'])
                print(f'  [GPU warmup {k+1}/{n_warmup}] solve={r["solve_time_s"]:.3f}s  '
                      f'(含编译 wall={wall:.1f}s)  [discarded]', flush=True)
                if r['Nt'] != cpu_Nt:
                    print(f'  ⚠️  Nt 不一致！CPU Nt={cpu_Nt}, GPU Nt={r["Nt"]}', flush=True)

            for k in range(n_repeat):
                r = _run_once(gpu_dev, case, spatial_order, nt_limit, f'{name}_GPU_rep{k+1}')
                row['gpu_times_all'].append(r['solve_time_s'])
                print(f'  [GPU repeat {k+1}/{n_repeat}] solve={r["solve_time_s"]:.3f}s', flush=True)

            if row['gpu_times_all']:
                row['gpu_time_mean'] = float(np.mean(row['gpu_times_all']))
                row['gpu_time_std'] = float(np.std(row['gpu_times_all']))

            if row['cpu_time_mean'] and row['gpu_time_mean'] and row['gpu_time_mean'] > 0:
                row['speedup'] = row['cpu_time_mean'] / row['gpu_time_mean']
        else:
            print(f'\n--- [{name}] GPU 不可用，跳过 ---', flush=True)

        # —— case 小结 ——
        print(f'\n[{name}] 汇总:')
        print(f'  grid = {row["grid_label"]} (含PML={row["total_grid_shape"]}), Nt = {row["Nt"]}')
        if row['cpu_time_mean']:
            print(f'  CPU mean = {row["cpu_time_mean"]:.3f} s  '
                  f'(std={row["cpu_time_std"]:.3f} s, '
                  f'runs={[f"{x:.2f}" for x in row["cpu_times_all"]]})')
        if row['gpu_time_mean']:
            print(f'  GPU mean = {row["gpu_time_mean"]:.3f} s  '
                  f'(std={row["gpu_time_std"]:.3f} s, '
                  f'runs={[f"{x:.2f}" for x in row["gpu_times_all"]]})')
        if row['speedup']:
            print(f'  speedup  = {row["speedup"]:.2f} x')

        results.append(row)

    # ======== 输出结果 ========
    os.makedirs(out_dir, exist_ok=True)

    def _fmt_list(lst):
        if not lst:
            return ''
        return '[' + ','.join(f'{x:.3f}' for x in lst) + ']'

    # --- raw.csv ---
    raw_path = os.path.join(out_dir, 'benchmark_table2_raw.csv')
    with open(raw_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            'case_name', 'grid_label(phys NR x NZ)', 'total_grid_shape(incl PML)',
            'Rmax_m', 'bottom_extra_m', 'Delta_m',
            'spatial_order', 'Nt', 'dt_s',
            'cpu_times_all', 'cpu_time_mean', 'cpu_time_std',
            'gpu_times_all', 'gpu_time_mean', 'gpu_time_std',
            'speedup',
            'cpu_times_warmup(discarded)', 'gpu_times_warmup(discarded)',
            'n_warmup', 'n_repeat',
        ])
        for r in results:
            w.writerow([
                r['case_name'], r['grid_label'], r['total_grid_shape'],
                r['Rmax'], r['bottom_extra'], r['Delta'],
                r['spatial_order'], r['Nt'],
                f"{r['dt']:.6e}" if r['dt'] else '',
                _fmt_list(r['cpu_times_all']),
                f"{r['cpu_time_mean']:.3f}" if r['cpu_time_mean'] else '',
                f"{r['cpu_time_std']:.3f}" if r['cpu_time_std'] is not None else '',
                _fmt_list(r['gpu_times_all']),
                f"{r['gpu_time_mean']:.3f}" if r['gpu_time_mean'] else '',
                f"{r['gpu_time_std']:.3f}" if r['gpu_time_std'] is not None else '',
                f"{r['speedup']:.3f}" if r['speedup'] else '',
                _fmt_list(r['cpu_times_warmup']),
                _fmt_list(r['gpu_times_warmup']),
                n_warmup, n_repeat,
            ])
    print(f'\n✓ 原始数据已保存: {raw_path}')

    # --- summary.csv (论文表2格式，只用平均值) ---
    summary_path = os.path.join(out_dir, 'benchmark_table2_summary.csv')
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['网格规模', '时间步数', 'CPU平均时间/s', 'GPU平均时间/s', '加速比'])
        for r in results:
            w.writerow([
                r['grid_label'],
                r['Nt'],
                f"{r['cpu_time_mean']:.2f}" if r['cpu_time_mean'] else '-',
                f"{r['gpu_time_mean']:.2f}" if r['gpu_time_mean'] else '-',
                f"{r['speedup']:.2f}" if r['speedup'] else '-',
            ])
    print(f'✓ 汇总表已保存: {summary_path}')

    # --- summary.txt (论文表2纯文本) ---
    txt_path = os.path.join(out_dir, 'benchmark_table2_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f'# 论文 2.8 / 表2  CPU与GPU计算时间对比\n')
        f.write(f'# CPU 单线程；每组 warm-up×{n_warmup}（丢弃）+ 正式 ×{n_repeat}（取均值）\n')
        f.write(f'# 不包含图像绘制与文件写出时间\n')
        f.write('\n')
        header = f'{"网格规模":<14}{"时间步数":<12}{"CPU平均时间/s":<18}{"GPU平均时间/s":<18}{"加速比":<10}'
        f.write(header + '\n')
        f.write('-' * len(header) + '\n')
        for r in results:
            line = (f'{r["grid_label"]:<14}'
                    f'{r["Nt"]:<12}'
                    f'{(f"{r["cpu_time_mean"]:.2f}" if r["cpu_time_mean"] else "-"):<18}'
                    f'{(f"{r["gpu_time_mean"]:.2f}" if r["gpu_time_mean"] else "-"):<18}'
                    f'{(f"{r["speedup"]:.2f}" if r["speedup"] else "-"):<10}')
            f.write(line + '\n')
    print(f'✓ 表格文本已保存: {txt_path}')

    # 屏幕打印
    print()
    print('=' * 72)
    print('  论文 2.8 / 表2  CPU与GPU计算时间对比  (CPU单线程，均值)')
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
        # benchmark 模式：生成论文表2数据
        # 默认 warm-up×1 + 正式×3；可通过环境变量 BENCH_N_WARMUP / BENCH_N_REPEAT 覆盖
        run_benchmark_table2(spatial_order=2, nt_limit=BENCH_NT_LIMIT)
    else:
        # 正常模式（与原脚本行为一致）：出图、保存 .mat
        spatial_order = 2
        results = fdtd_elastic_bottom(spatial_order=spatial_order)