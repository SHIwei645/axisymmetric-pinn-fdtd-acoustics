"""
===============================================================================
  FDTD解析解验证脚本
  
  目的：用均匀无限介质中的3D点源球面波解析解验证FDTD代码正确性
  
  解析解：p(r, z, t) = S(t - R/c) / (4πR)
  其中 R = sqrt(r² + (z-zs)²)
  
  传播损失：TL = 20·log10(R_ref / R)
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def analytical_TL(r, z, zs, r_ref=1.0):
    """
    计算均匀介质中3D点源的解析传播损失
    
    参数：
        r: 水平距离 [m]，可以是数组
        z: 接收深度 [m]
        zs: 声源深度 [m]
        r_ref: 参考距离 [m]
    
    返回：
        TL: 传播损失 [dB]（负值表示衰减）
    """
    # 3D距离
    R = np.sqrt(r**2 + (z - zs)**2)
    R_ref = np.sqrt(r_ref**2 + (z - zs)**2)
    
    # 传播损失（球面扩展衰减）
    TL = 20 * np.log10(R_ref / R)
    
    return TL, R

def main():
    print("=" * 70)
    print("FDTD解析解验证方案")
    print("=" * 70)
    
    # ==================== 参数设置 ====================
    c = 1500.0      # 声速 [m/s]
    f0 = 30.0       # 频率 [Hz]
    zs = 80.0       # 声源深度 [m]
    
    # 接收点
    r_rec = np.array([100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000])
    z_rec_20 = 20.0  # 接收深度1
    z_rec_80 = 80.0  # 接收深度2（与声源同深度）
    
    r_ref = 1.0      # 参考距离
    
    print(f"\n参数设置：")
    print(f"  声速 c = {c} m/s")
    print(f"  频率 f0 = {f0} Hz")
    print(f"  波长 λ = {c/f0:.1f} m")
    print(f"  声源深度 zs = {zs} m")
    print(f"  参考距离 r_ref = {r_ref} m")
    
    # ==================== 计算解析解 ====================
    print("\n" + "=" * 70)
    print("解析解传播损失")
    print("=" * 70)
    
    TL_ana_20, R_20 = analytical_TL(r_rec, z_rec_20, zs, r_ref)
    TL_ana_80, R_80 = analytical_TL(r_rec, z_rec_80, zs, r_ref)
    
    print(f"\n接收深度 z = {z_rec_20} m（与声源不同深度，Δz = {abs(z_rec_20-zs)} m）：")
    print(f"{'r [m]':>8} {'R [m]':>12} {'TL [dB]':>12}")
    print("-" * 40)
    for i in range(len(r_rec)):
        print(f"{r_rec[i]:8.0f} {R_20[i]:12.2f} {TL_ana_20[i]:12.2f}")
    
    print(f"\n接收深度 z = {z_rec_80} m（与声源同深度）：")
    print(f"{'r [m]':>8} {'R [m]':>12} {'TL [dB]':>12}")
    print("-" * 40)
    for i in range(len(r_rec)):
        print(f"{r_rec[i]:8.0f} {R_80[i]:12.2f} {TL_ana_80[i]:12.2f}")
    
    # ==================== 绘图 ====================
    plt.figure(figsize=(14, 5))
    
    # 子图1：深度20m
    plt.subplot(1, 2, 1)
    plt.plot(r_rec/1000, TL_ana_20, 'b-o', linewidth=2, markersize=6, label='Analytical')
    plt.xlabel('Range [km]')
    plt.ylabel('Transmission Loss [dB]')
    plt.title(f'Receiver depth z = {z_rec_20} m\n(zs = {zs} m, dz = {abs(z_rec_20-zs)} m)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim([0, 5.5])
    
    # 子图2：深度80m
    plt.subplot(1, 2, 2)
    plt.plot(r_rec/1000, TL_ana_80, 'r-o', linewidth=2, markersize=6, label='Analytical')
    plt.xlabel('Range [km]')
    plt.ylabel('Transmission Loss [dB]')
    plt.title(f'Receiver depth z = {z_rec_80} m\n(zs = {zs} m, same depth)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim([0, 5.5])
    
    plt.suptitle('Homogeneous Medium 3D Point Source - Analytical TL', fontsize=14)
    plt.tight_layout()
    
    plt.savefig('analytical_TL_reference.png', dpi=150)
    print(f"\nFigure saved: analytical_TL_reference.png")
    
    # ==================== 打印FDTD修改建议 ====================
    print("\n" + "=" * 70)
    print("FDTD Code Modification for Verification")
    print("=" * 70)
    
    print("""
To simulate a homogeneous infinite medium, modify the FDTD code:

【Python code opt_v2.py modifications】
----------------------------------------------------------------------
1. Modify physical parameters (around line 66-71):
   c_w = 1500.0      # keep unchanged
   c_b = 1500.0      # change to same as c_w! (no seafloor)
   rho_w = 1000.0    # keep unchanged
   rho_b = 1000.0    # change to same as rho_w! (no seafloor)
   
2. Comment out sea surface boundary condition (around line 459):
   # p[:, pad] = 0   # comment out this line!
   
3. Ensure PML absorbs at both z-boundaries
   - Current code only has PML at bottom z-direction
   - Need to add PML at top z-direction as well
----------------------------------------------------------------------

【MATLAB code eight_study_version.m modifications】
----------------------------------------------------------------------
1. Modify physical parameters:
   c_b = 1500;       % change to same as c_w
   rho_b = 1000;     % change to same as rho_w
   
2. Comment out sea surface boundary (around line 463):
   % p_ext(:, pad+1) = 0;  % comment out this line
----------------------------------------------------------------------
""")
    
    # ==================== 生成对比数据文件 ====================
    print("\n" + "=" * 70)
    print("Saving analytical reference data")
    print("=" * 70)
    
    # 保存为numpy文件
    np.savez('analytical_TL_reference.npz',
             r_rec=r_rec,
             z_rec_20=z_rec_20,
             z_rec_80=z_rec_80,
             zs=zs,
             TL_ana_20=TL_ana_20,
             TL_ana_80=TL_ana_80,
             R_20=R_20,
             R_80=R_80,
             c=c,
             f0=f0)
    print("Data saved: analytical_TL_reference.npz")
    
    # 保存为文本文件（方便查看）
    with open('analytical_TL_reference.txt', 'w') as f:
        f.write("# Homogeneous medium 3D point source - Analytical TL reference\n")
        f.write(f"# Sound speed c = {c} m/s\n")
        f.write(f"# Frequency f0 = {f0} Hz\n")
        f.write(f"# Source depth zs = {zs} m\n")
        f.write(f"# Reference distance r_ref = {r_ref} m\n")
        f.write("#\n")
        f.write("# Columns: r[m], R_20[m], TL_20[dB], R_80[m], TL_80[dB]\n")
        for i in range(len(r_rec)):
            f.write(f"{r_rec[i]:8.0f} {R_20[i]:12.4f} {TL_ana_20[i]:12.4f} {R_80[i]:12.4f} {TL_ana_80[i]:12.4f}\n")
    print("Data saved: analytical_TL_reference.txt")
    
    # ==================== 验证标准 ====================
    print("\n" + "=" * 70)
    print("Verification Criteria")
    print("=" * 70)
    print("""
Criteria for comparing FDTD results with analytical solution:

PASS conditions:
   - Mean Absolute Error (MAE) < 1.0 dB
   - Maximum error < 2.0 dB
   - No systematic bias with range

CAUTION:
   - Near field (r < 100m) may have larger errors (source effects)
   - Near PML boundaries may have reflection errors
   - High frequency may have phase errors due to numerical dispersion

FAIL (indicates code bug):
   - Mean error > 3.0 dB
   - Error monotonically increases/decreases with range
   - TL slope deviates from -20 dB/decade
""")
    
    plt.show()
    
    return r_rec, TL_ana_20, TL_ana_80

if __name__ == '__main__':
    r_rec, TL_ana_20, TL_ana_80 = main()
