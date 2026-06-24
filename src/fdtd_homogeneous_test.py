"""
===============================================================================
  FDTD均匀介质解析解验证版本
  
  【修改内容】
  1. c_b = c_w = 1500 (均匀介质，无海底)
  2. rho_b = rho_w = 1000 (均匀介质)
  3. 注释掉海面边界条件 p[:, pad] = 0
  4. 添加与解析解对比的功能
  
  【解析解】
  均匀介质3D点源: TL = 20*log10(R_ref / R)
  其中 R = sqrt(r² + (z-zs)²)
  
  【验证标准】
  MAE < 1 dB → 代码正确
  MAE > 3 dB → 代码有问题
===============================================================================
"""
import matplotlib.pyplot as plt
import torch
import numpy as np
from scipy.io import savemat
import time

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# GPU设置
# ============================================================================
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"✅ 使用GPU加速: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device('cpu')
    print("⚠️ GPU不可用，使用CPU计算")

dtype = torch.float32


def analytical_TL(r, z, zs, r_ref=1.0):
    """计算解析解传播损失"""
    R = np.sqrt(r**2 + (z - zs)**2)
    R_ref = np.sqrt(r_ref**2 + (z - zs)**2)
    TL = 20 * np.log10(R_ref / R)
    return TL, R


def fdtd_homogeneous_test(spatial_order=2):
    """
    均匀介质FDTD测试 - 用于与解析解对比验证
    """

    print('╔' + '═'*66 + '╗')
    print('║    FDTD均匀介质解析解验证 - {}阶空间精度                        ║'.format(spatial_order))
    print('╚' + '═'*66 + '╝')
    print()

    # ==================== 验证阶数 ====================
    if spatial_order % 2 != 0 or spatial_order < 2 or spatial_order > 8:
        raise ValueError('spatial_order必须是2, 4, 6, 8之一！')

    print(f'【空间精度】{spatial_order}阶有限差分')
    print()

    # ==================== 物理参数 ====================
    # 【关键修改】均匀介质：c_b = c_w, rho_b = rho_w
    c_w = 1500.0
    c_b = 1500.0      # ← 改成与c_w相同！
    rho_w = 1000.0
    rho_b = 1000.0    # ← 改成与rho_w相同！
    
    H = 100.0         # 水深（这里其实不重要了，因为均匀介质）
    alpha_dB_per_lambda = 0.0  # 无吸收
    f0 = 30.0
    zs = 80.0
    Ncyc = 10
    Delta = 1.0
    dr = Delta
    dz = Delta
    Rmax = 5000.0
    Zmax = 200.0
    Npml = 40

    print('【均匀介质参数】')
    print(f'  声速 c = {c_w} m/s (均匀)')
    print(f'  密度 ρ = {rho_w} kg/m³ (均匀)')
    print(f'  声源频率 f0 = {f0} Hz')
    print(f'  声源深度 zs = {zs} m')
    print(f'  空间步长 Δ = {Delta} m')
    print(f'  波长 λ = {c_w/f0:.1f} m')
    print(f'  PPW = {c_w/f0/Delta:.1f}')
    print()

    # ==================== 差分系数 ====================
    if spatial_order == 2:
        coef = torch.tensor([1.0], device=device, dtype=dtype)
        pad = 1
    elif spatial_order == 4:
        coef = torch.tensor([9/8, -1/24], device=device, dtype=dtype)
        pad = 2
    elif spatial_order == 6:
        coef = torch.tensor([75/64, -25/384, 3/640], device=device, dtype=dtype)
        pad = 3
    else:  # 8阶
        coef = torch.tensor([1225/1024, -245/3072, 49/5120, -5/7168], device=device, dtype=dtype)
        pad = 4

    num_coef = len(coef)

    # ==================== CFL稳定性 ====================
    cfl_factors = {2: 0.65, 4: 0.55, 6: 0.50, 8: 0.45}
    CFL = cfl_factors[spatial_order]
    c_max = max(c_w, c_b)
    dt = CFL * Delta / (c_max * np.sqrt(2))

    print(f'【CFL稳定性】')
    print(f'  CFL因子 = {CFL}')
    print(f'  时间步长 dt = {dt*1e6:.4f} μs')
    print()

    # ==================== 网格划分 ====================
    NR_half = int(round(Rmax / dr))
    NR_total = Npml + NR_half + 1 + NR_half + Npml
    NZ = int(round(Zmax / dz))
    NZw = int(round(H / dz))
    NZt = NZ + Npml

    is_ = Npml + NR_half
    js = int(round(zs / dz))

    # 时间参数
    T_source = Ncyc / f0
    T_prop = Rmax / c_w
    T_total = T_source + T_prop + 0.5
    Nt = int(np.ceil(T_total / dt))

    print(f'【网格参数】')
    print(f'  r方向: {NR_total} (含PML)')
    print(f'  z方向: {NZt} (含PML)')
    print(f'  时间步数: {Nt}')
    print()

    # ==================== 介质参数数组 ====================
    r_for_p = (torch.arange(NR_total, device=device, dtype=dtype) - is_) * Delta
    z_for_p = torch.arange(NZt, device=device, dtype=dtype) * Delta

    # 均匀介质：整个区域都是相同的声速和密度
    c = torch.full((NR_total, NZt), c_w, device=device, dtype=dtype)
    rho = torch.full((NR_total, NZt), rho_w, device=device, dtype=dtype)

    # ==================== 预计算系数 ====================
    rho_vr = 0.5 * (rho[:-1, :] + rho[1:, :])
    coef_vr = dt / (rho_vr * Delta)
    rho_vz = 0.5 * (rho[:, :-1] + rho[:, 1:])
    coef_vz = dt / (rho_vz * Delta)
    coef_p = rho * c**2 * dt / Delta
    coef_p_cyl = rho * c**2 * dt

    # 吸收系数（设为0）
    coef_abs = torch.zeros((NR_total, NZt), device=device, dtype=dtype)

    # ==================== PML参数 ====================
    xi_r = torch.zeros(NR_total, device=device, dtype=dtype)
    xi_z = torch.zeros(NZt, device=device, dtype=dtype)
    
    R_pml = 1e-4
    g = 2
    sigma_max_r = -(g + 1) * c_max * np.log(R_pml) / (2 * Npml * Delta)
    sigma_max_z = sigma_max_r

    # r方向PML
    for i in range(Npml):
        d = (Npml - i) / Npml
        xi_r[i] = sigma_max_r * d**g
        xi_r[NR_total - 1 - i] = sigma_max_r * d**g

    # z方向PML（底部）
    for j in range(Npml):
        d = (j + 1) / Npml
        xi_z[NZ + j] = sigma_max_z * d**g

    # 【关键修改】z方向顶部也需要PML（因为没有海面边界了）
    # 在z=0附近也加PML
    for j in range(Npml):
        d = (Npml - j) / Npml
        xi_z[j] = sigma_max_z * d**g

    # ==================== 声源 ====================
    t_arr = torch.arange(Nt, device=device, dtype=dtype) * dt
    Ns = int(np.ceil(T_source / dt))
    source = torch.zeros(Nt, device=device, dtype=dtype)
    t_src = t_arr[:Ns]
    source[:Ns] = torch.sin(2 * np.pi * f0 * t_src) * (1 - torch.cos(2 * np.pi * t_src / T_source)) / 2

    # ==================== 扩展数组 ====================
    ext_r = pad
    ext_z = pad

    vr_e = torch.zeros((NR_total - 1 + 2*ext_r, NZt + 2*ext_z), device=device, dtype=dtype)
    vz_e = torch.zeros((NR_total + 2*ext_r, NZt - 1 + 2*ext_z), device=device, dtype=dtype)
    p = torch.zeros((NR_total + 2*ext_r, NZt + 2*ext_z), device=device, dtype=dtype)

    # 扩展系数数组
    def extend_array(arr, ext_r, ext_z):
        nr, nz = arr.shape
        extended = torch.zeros((nr + 2*ext_r, nz + 2*ext_z), device=device, dtype=dtype)
        extended[ext_r:ext_r+nr, ext_z:ext_z+nz] = arr
        extended[:ext_r, ext_z:ext_z+nz] = arr[0:1, :]
        extended[ext_r+nr:, ext_z:ext_z+nz] = arr[-1:, :]
        extended[:, :ext_z] = extended[:, ext_z:ext_z+1]
        extended[:, ext_z+nz:] = extended[:, ext_z+nz-1:ext_z+nz]
        return extended

    coef_vr_e = extend_array(coef_vr, ext_r, ext_z)
    coef_vz_e = extend_array(coef_vz, ext_r, ext_z)
    coef_p_e = extend_array(coef_p, ext_r, ext_z)
    coef_p_cyl_e = extend_array(coef_p_cyl, ext_r, ext_z)
    coef_abs_e = extend_array(coef_abs, ext_r, ext_z)

    xi_r_e = torch.zeros(NR_total + 2*ext_r, device=device, dtype=dtype)
    xi_r_e[ext_r:ext_r+NR_total] = xi_r
    xi_z_e = torch.zeros(NZt + 2*ext_z, device=device, dtype=dtype)
    xi_z_e[ext_z:ext_z+NZt] = xi_z

    # PML辅助变量
    ar = torch.zeros_like(vr_e)
    az = torch.zeros_like(vz_e)
    br = torch.zeros_like(p)
    bz = torch.zeros_like(p)

    # ==================== 索引 ====================
    is_ext = is_ + ext_r
    js_ext = js + ext_z

    # 接收器设置
    rrec_save = np.array([100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000], dtype=np.float64)
    zrec = np.array([20.0, 80.0])  # 两个深度
    
    irec = np.round(rrec_save / dr).astype(int)
    irec_ext = irec + is_ext
    jrec_ext = np.round(zrec / dz).astype(int) + ext_z

    Nrec = len(rrec_save)
    irec_t = torch.tensor(irec_ext, device=device, dtype=torch.long)
    jrec_t = torch.tensor(jrec_ext, device=device, dtype=torch.long)

    # 参考点（1m处）
    i_ref_ext = is_ext + 1
    j_ref_ext = js_ext

    # 记录数组
    prec = torch.zeros((Nrec, len(zrec), Nt), device=device, dtype=dtype)
    prec_ref = torch.zeros(Nt, device=device, dtype=dtype)

    # ==================== 主循环索引 ====================
    i1_vr, i2_vr = ext_r, ext_r + NR_total - 1
    j1_vr, j2_vr = ext_z, ext_z + NZt
    i1_vz, i2_vz = ext_r, ext_r + NR_total
    j1_vz, j2_vz = ext_z, ext_z + NZt - 1
    i1_p, i2_p = ext_r, ext_r + NR_total
    j1_p, j2_p = ext_z, ext_z + NZt

    idx_left = torch.arange(ext_r, is_ext, device=device, dtype=torch.long)
    idx_right = torch.arange(is_ext + 1, ext_r + NR_total, device=device, dtype=torch.long)
    idx_all = torch.cat([idx_left, idx_right])

    r_mat = r_for_p[idx_all - ext_r].unsqueeze(1).expand(-1, j2_p - j1_p)

    j_valid_start = ext_z
    j_valid_end = ext_z + NZt
    j_valid = torch.arange(j_valid_start, j_valid_end, device=device, dtype=torch.long)

    # ==================== 主时间循环 ====================
    print('【开始计算】')
    start_time = time.time()

    for n in range(Nt):
        # ===== Step 1: 注入声源 =====
        if n < Ns:
            p[is_ext, js_ext] = source[n]

        # ===== Step 2: 更新vr =====
        if spatial_order == 2:
            dp_dr = p[i1_vr+1:i2_vr+1, j1_vr:j2_vr] - p[i1_vr:i2_vr, j1_vr:j2_vr]
        else:
            dp_dr = torch.zeros((i2_vr - i1_vr, j2_vr - j1_vr), device=device, dtype=dtype)
            for k in range(num_coef):
                dp_dr += coef[k] * (p[i1_vr+k+1:i2_vr+k+1, j1_vr:j2_vr] - p[i1_vr-k:i2_vr-k, j1_vr:j2_vr])

        vr_e[i1_vr:i2_vr, j1_vr:j2_vr] -= coef_vr_e[i1_vr:i2_vr, j1_vr:j2_vr] * dp_dr

        # PML for vr
        dp_dr_pml = p[i1_vr+1:i2_vr+1, j1_vr:j2_vr] - p[i1_vr:i2_vr, j1_vr:j2_vr]
        xi_r_vr = xi_r_e[i1_vr:i2_vr].unsqueeze(1).expand(-1, j2_vr - j1_vr)
        decay_r = 1.0 - xi_r_vr * dt
        ar_slice = ar[i1_vr:i2_vr, j1_vr:j2_vr]
        ar_old = ar_slice.clone()
        ar[i1_vr:i2_vr, j1_vr:j2_vr] = decay_r * ar_slice - xi_r_vr * dt / Delta * dp_dr_pml
        pml_vr = 0.5 * dt / (rho_vr * Delta) * (ar[i1_vr:i2_vr, j1_vr:j2_vr] + ar_old)
        pml_vr = extend_array(pml_vr[:NR_total-1, :NZt], ext_r, ext_z)[i1_vr:i2_vr, j1_vr:j2_vr]
        in_pml_r = (xi_r_vr > 0).float()
        vr_e[i1_vr:i2_vr, j1_vr:j2_vr] -= pml_vr * in_pml_r

        # ===== Step 3: 更新vz =====
        if spatial_order == 2:
            dp_dz = p[i1_vz:i2_vz, j1_vz+1:j2_vz+1] - p[i1_vz:i2_vz, j1_vz:j2_vz]
        else:
            dp_dz = torch.zeros((i2_vz - i1_vz, j2_vz - j1_vz), device=device, dtype=dtype)
            for k in range(num_coef):
                dp_dz += coef[k] * (p[i1_vz:i2_vz, j1_vz+k+1:j2_vz+k+1] - p[i1_vz:i2_vz, j1_vz-k:j2_vz-k])

        vz_e[i1_vz:i2_vz, j1_vz:j2_vz] -= coef_vz_e[i1_vz:i2_vz, j1_vz:j2_vz] * dp_dz

        # PML for vz
        dp_dz_pml = p[i1_vz:i2_vz, j1_vz+1:j2_vz+1] - p[i1_vz:i2_vz, j1_vz:j2_vz]
        xi_z_vz = xi_z_e[j1_vz:j2_vz].unsqueeze(0).expand(i2_vz - i1_vz, -1)
        decay_z = 1.0 - xi_z_vz * dt
        az_slice = az[i1_vz:i2_vz, j1_vz:j2_vz]
        az_old = az_slice.clone()
        az[i1_vz:i2_vz, j1_vz:j2_vz] = decay_z * az_slice - xi_z_vz * dt / Delta * dp_dz_pml
        pml_vz = 0.5 * dt / (rho_vz * Delta) * (az[i1_vz:i2_vz, j1_vz:j2_vz] + az_old)
        pml_vz = extend_array(pml_vz[:NR_total, :NZt-1], ext_r, ext_z)[i1_vz:i2_vz, j1_vz:j2_vz]
        in_pml_z = (xi_z_vz > 0).float()
        vz_e[i1_vz:i2_vz, j1_vz:j2_vz] -= pml_vz * in_pml_z

        # ===== Step 4: 更新p (r≠0) =====
        if len(idx_all) > 0:
            if spatial_order == 2:
                dvr_dr = vr_e[idx_all, j1_p:j2_p] - vr_e[idx_all-1, j1_p:j2_p]
                dvz_dz = vz_e[idx_all, j1_p:j2_p] - vz_e[idx_all, j1_p-1:j2_p-1]
            else:
                dvr_dr = torch.zeros((len(idx_all), j2_p - j1_p), device=device, dtype=dtype)
                dvz_dz = torch.zeros((len(idx_all), j2_p - j1_p), device=device, dtype=dtype)
                for k in range(num_coef):
                    dvr_dr += coef[k] * (vr_e[idx_all+k, j1_p:j2_p] - vr_e[idx_all-k-1, j1_p:j2_p])
                    dvz_dz += coef[k] * (vz_e[idx_all, j1_p+k:j2_p+k] - vz_e[idx_all, j1_p-k-1:j2_p-k-1])

            vr_at_p = 0.5 * (vr_e[idx_all-1, j1_p:j2_p] + vr_e[idx_all, j1_p:j2_p])
            vr_over_r = vr_at_p / r_mat

            p[idx_all, j1_p:j2_p] -= (coef_p_e[idx_all, j1_p:j2_p] * (dvr_dr + dvz_dz) +
                                      coef_p_cyl_e[idx_all, j1_p:j2_p] * vr_over_r +
                                      coef_abs_e[idx_all, j1_p:j2_p] * p[idx_all, j1_p:j2_p])

        # ===== Step 5: 更新p (r=0) =====
        if n >= Ns or True:
            if spatial_order == 2:
                dvr_dr_0 = (vr_e[is_ext, j_valid] - vr_e[is_ext-1, j_valid]) / Delta
                dvz_dz_0 = (vz_e[is_ext, j_valid] - vz_e[is_ext, j_valid-1]) / Delta
            else:
                dvr_dr_0 = torch.zeros(len(j_valid), device=device, dtype=dtype)
                dvz_dz_0 = torch.zeros(len(j_valid), device=device, dtype=dtype)
                for k in range(num_coef):
                    dvr_dr_0 += coef[k] * (vr_e[is_ext+k, j_valid] - vr_e[is_ext-k-1, j_valid])
                    dvz_dz_0 += coef[k] * (vz_e[is_ext, j_valid+k] - vz_e[is_ext, j_valid-k-1])
                dvr_dr_0 /= Delta
                dvz_dz_0 /= Delta

            p[is_ext, j_valid] -= (coef_p_cyl_e[is_ext, j_valid] * (2*dvr_dr_0 + dvz_dz_0) +
                                   coef_abs_e[is_ext, j_valid] * p[is_ext, j_valid])

        # ===== Step 6: 边界条件 =====
        # 【关键修改】注释掉海面边界条件！
        # p[:, pad] = 0  # ← 注释掉这行！

        # ===== Step 7: 记录 =====
        p_rec = p[irec_t[:, None], jrec_t[None, :]]
        prec[:, :, n] = p_rec
        prec_ref[n] = p[i_ref_ext, j_ref_ext]

        # 进度显示
        if n % 2000 == 0 or n == Nt - 1:
            progress = (n + 1) / Nt * 100
            elapsed = time.time() - start_time
            eta = elapsed / (n + 1) * (Nt - n - 1) if n > 0 else 0
            print(f'\r进度: {progress:5.1f}% | 已用时: {elapsed:6.1f}s | 剩余: {eta:6.1f}s', end='', flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comp_time = time.time() - start_time

    print(f'\n\n✅ 计算完成！用时 {comp_time:.2f} 秒')
    print()

    # ==================== 后处理 ====================
    print('【传播损失计算】')

    prec_np = prec.cpu().numpy()
    prec_ref_np = prec_ref.cpu().numpy()

    NFFT = 2 ** int(np.ceil(np.log2(Nt)))
    freq = np.arange(NFFT//2 + 1) * (1/dt) / NFFT
    idx_f0 = np.argmin(np.abs(freq - f0))

    P_ref_fft = np.fft.fft(prec_ref_np, NFFT)
    P_ref_f0 = np.abs(P_ref_fft[idx_f0])

    print(f'  1m参考点: |P_ref| = {P_ref_f0:.6e}')

    TL_fdtd = np.zeros((Nrec, len(zrec)))
    for ir in range(Nrec):
        for iz in range(len(zrec)):
            P_fft = np.fft.fft(prec_np[ir, iz, :], NFFT)
            P_f0 = np.abs(P_fft[idx_f0])
            if P_f0 > 0 and P_ref_f0 > 0:
                TL_fdtd[ir, iz] = 20 * np.log10(P_f0 / P_ref_f0)
            else:
                TL_fdtd[ir, iz] = np.nan

    # ==================== 计算解析解 ====================
    print('【解析解计算】')
    TL_ana_20, R_20 = analytical_TL(rrec_save, zrec[0], zs, r_ref=1.0)
    TL_ana_80, R_80 = analytical_TL(rrec_save, zrec[1], zs, r_ref=1.0)

    # ==================== 误差分析 ====================
    print()
    print('=' * 70)
    print('【结果对比】')
    print('=' * 70)

    print(f'\n接收深度 z = {zrec[0]} m:')
    print(f'{"r [m]":>8} {"TL_ana [dB]":>12} {"TL_FDTD [dB]":>12} {"误差 [dB]":>12}')
    print('-' * 50)
    errors_20 = []
    for i in range(Nrec):
        err = TL_fdtd[i, 0] - TL_ana_20[i]
        errors_20.append(err)
        print(f'{rrec_save[i]:8.0f} {TL_ana_20[i]:12.2f} {TL_fdtd[i,0]:12.2f} {err:+12.2f}')

    print(f'\n接收深度 z = {zrec[1]} m:')
    print(f'{"r [m]":>8} {"TL_ana [dB]":>12} {"TL_FDTD [dB]":>12} {"误差 [dB]":>12}')
    print('-' * 50)
    errors_80 = []
    for i in range(Nrec):
        err = TL_fdtd[i, 1] - TL_ana_80[i]
        errors_80.append(err)
        print(f'{rrec_save[i]:8.0f} {TL_ana_80[i]:12.2f} {TL_fdtd[i,1]:12.2f} {err:+12.2f}')

    # 统计误差
    errors_all = np.array(errors_20 + errors_80)
    mae = np.mean(np.abs(errors_all))
    max_err = np.max(np.abs(errors_all))

    print()
    print('=' * 70)
    print('【误差统计】')
    print('=' * 70)
    print(f'  平均绝对误差 (MAE): {mae:.2f} dB')
    print(f'  最大误差: {max_err:.2f} dB')
    print()

    if mae < 1.0:
        print('✅ 验证通过！MAE < 1 dB，代码实现正确')
    elif mae < 3.0:
        print('⚠️ 验证警告：1 dB < MAE < 3 dB，可能有小问题')
    else:
        print('❌ 验证失败！MAE > 3 dB，代码可能有bug')

    # ==================== 绘图 ====================
    plt.figure(figsize=(14, 5))

    # 子图1：深度20m
    plt.subplot(1, 2, 1)
    plt.plot(rrec_save/1000, TL_ana_20, 'b-o', linewidth=2, markersize=8, label='Analytical')
    plt.plot(rrec_save/1000, TL_fdtd[:, 0], 'r--s', linewidth=2, markersize=6, label=f'FDTD ({spatial_order}th order)')
    plt.xlabel('Range [km]')
    plt.ylabel('Transmission Loss [dB]')
    plt.title(f'z = {zrec[0]} m (MAE = {np.mean(np.abs(errors_20)):.2f} dB)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim([0, 5.5])

    # 子图2：深度80m
    plt.subplot(1, 2, 2)
    plt.plot(rrec_save/1000, TL_ana_80, 'b-o', linewidth=2, markersize=8, label='Analytical')
    plt.plot(rrec_save/1000, TL_fdtd[:, 1], 'r--s', linewidth=2, markersize=6, label=f'FDTD ({spatial_order}th order)')
    plt.xlabel('Range [km]')
    plt.ylabel('Transmission Loss [dB]')
    plt.title(f'z = {zrec[1]} m (MAE = {np.mean(np.abs(errors_80)):.2f} dB)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim([0, 5.5])

    plt.suptitle(f'FDTD vs Analytical Solution - {spatial_order}th Order (Overall MAE = {mae:.2f} dB)', fontsize=14)
    plt.tight_layout()

    filename = f'fdtd_verification_{spatial_order}th_order.png'
    plt.savefig(filename, dpi=150)
    print(f'\n图像已保存: {filename}')

    plt.show()

    return TL_fdtd, TL_ana_20, TL_ana_80, mae


if __name__ == '__main__':
    print('\n' + '='*70)
    print('运行2阶FDTD验证')
    print('='*70)
    TL_2, _, _, mae_2 = fdtd_homogeneous_test(spatial_order=2)
    
    print('\n' + '='*70)
    print('运行8阶FDTD验证')
    print('='*70)
    TL_8, TL_ana_20, TL_ana_80, mae_8 = fdtd_homogeneous_test(spatial_order=8)
    
    print('\n' + '='*70)
    print('【总结】')
    print('='*70)
    print(f'  2阶 MAE = {mae_2:.2f} dB')
    print(f'  8阶 MAE = {mae_8:.2f} dB')
    
    if mae_2 < mae_8:
        print('\n  → 2阶比8阶误差更小！')
    else:
        print('\n  → 8阶比2阶误差更小')
