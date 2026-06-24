"""
===============================================================================
  多版本FDTD传播损失对比工具 - Python版

  功能：
  1. 加载多个FDTD版本的.mat结果
  2. 加载Scooter/Kraken标准解
  3. 自动计算误差统计（MAE, RMSE, Max）
  4. 生成对比图
  5. 自动处理TL符号差异

  使用方法：
  1. 在 fdtd_versions 列表中添加要对比的.mat文件
  2. 运行脚本
  3. 自动生成对比图和误差报告

  【作者】2026年1月
===============================================================================
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.interpolate import interp1d
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

print('╔════════════════════════════════════════════════════════════════╗')
print('║         多版本FDTD传播损失对比工具 (Python版)                  ║')
print('╚════════════════════════════════════════════════════════════════╝')
print()

# ==================== 配置：FDTD版本列表 ====================
# 格式：(文件名, 图例名称, 线型, 颜色)
fdtd_versions = [
    # ('文件名.mat', '图例名称', '线型', '颜色'),
    ('FDTD_GPU_v8_order8_30Hz.mat', 'v8 8阶', '-', 'blue'),
    ('FDTD_GPU_v8_order2_30Hz.mat', 'v8 2阶', '--', 'green'),
    # 可以继续添加更多版本...
]

# Scooter和Kraken文件（如果有的话）
scooter_file = 'scooter无衰减.mat'
kraken_file = 'kreken无衰减.mat'

print(f'【配置】准备加载 {len(fdtd_versions)} 个FDTD版本')
print()

# ==================== 加载FDTD数据 ====================
print('━' * 56)
print('【1/3】加载 FDTD 数据')
print('━' * 56)

fdtd_data_list = []

for i, (filename, legend_name, linestyle, color) in enumerate(fdtd_versions):
    print(f'  [{i+1}/{len(fdtd_versions)}] 尝试加载: {filename} ... ', end='')
    
    if os.path.exists(filename):
        try:
            data = loadmat(filename)
            
            if 'rrec_save' in data and 'TL' in data:
                item = {
                    'filename': filename,
                    'legend_name': legend_name,
                    'linestyle': linestyle,
                    'color': color,
                    'r': data['rrec_save'].flatten(),
                }
                
                TL_raw = data['TL']
                # 自动检测并统一TL符号
                if np.nanmean(TL_raw) > 0:
                    # TL是正值，取负
                    item['TL_20m'] = -TL_raw[:, 0]
                    item['TL_80m'] = -TL_raw[:, 1]
                    print(f'✓ 成功 ({len(item["r"])}点, TL已取负)')
                else:
                    item['TL_20m'] = TL_raw[:, 0]
                    item['TL_80m'] = TL_raw[:, 1]
                    print(f'✓ 成功 ({len(item["r"])}点)')
                
                fdtd_data_list.append(item)
            else:
                print('✗ 缺少必要字段')
        except Exception as e:
            print(f'✗ 加载失败: {e}')
    else:
        print('✗ 文件不存在')

print(f'\n  成功加载 {len(fdtd_data_list)}/{len(fdtd_versions)} 个FDTD版本')
print()

if len(fdtd_data_list) == 0:
    print('错误：未能加载任何FDTD数据，请检查文件名和路径！')
    exit(1)

# ==================== 加载Scooter数据 ====================
print('━' * 56)
print('【2/3】加载 Scooter 数据（精确解）')
print('━' * 56)

scooter_loaded = False
if os.path.exists(scooter_file):
    try:
        scooter_data = loadmat(scooter_file)
        pressure_scooter = np.squeeze(scooter_data['pressure'])
        n_depth, n_range = pressure_scooter.shape
        
        print(f'  Scooter pressure维度: {n_depth} × {n_range} (深度 × 距离)')
        
        r_scooter = np.linspace(2, 10000, n_range)
        
        # 提取20m和80m
        idx_20m = 20  # Python索引从0开始
        idx_80m = 80
        
        p_scooter_20m = np.abs(pressure_scooter[idx_20m, :])
        p_scooter_80m = np.abs(pressure_scooter[idx_80m, :])
        TL_scooter_20m = 20 * np.log10(p_scooter_20m + np.finfo(float).eps)
        TL_scooter_80m = 20 * np.log10(p_scooter_80m + np.finfo(float).eps)
        
        scooter_loaded = True
        print(f'  ✓ Scooter加载成功 ({len(r_scooter)}点)')
    except Exception as e:
        print(f'  ✗ Scooter加载失败: {e}')
else:
    print(f'  ✗ 文件不存在: {scooter_file}')

print()

# ==================== 加载Kraken数据 ====================
print('━' * 56)
print('【3/3】加载 Kraken 数据（简正波）')
print('━' * 56)

kraken_loaded = False
if os.path.exists(kraken_file):
    try:
        kraken_data = loadmat(kraken_file)
        pressure_kraken = np.squeeze(kraken_data['pressure'])
        
        if pressure_kraken.ndim == 2:
            n_rd, n_range_k = pressure_kraken.shape
            print(f'  Kraken pressure维度: {n_rd} × {n_range_k} (接收深度 × 距离)')
            
            r_kraken = np.linspace(2, 10000, n_range_k)
            
            p_kraken_20m = np.abs(pressure_kraken[0, :])
            p_kraken_80m = np.abs(pressure_kraken[1, :])
            TL_kraken_20m = 20 * np.log10(p_kraken_20m + np.finfo(float).eps)
            TL_kraken_80m = 20 * np.log10(p_kraken_80m + np.finfo(float).eps)
            
            kraken_loaded = True
            print(f'  ✓ Kraken加载成功 ({len(r_kraken)}点)')
        else:
            print(f'  ✗ Kraken维度不正确')
    except Exception as e:
        print(f'  ✗ Kraken加载失败: {e}')
else:
    print(f'  ✗ 文件不存在: {kraken_file}')

print()

# ==================== 单位转换（m → km）====================
for item in fdtd_data_list:
    item['r_km'] = item['r'] / 1000

if scooter_loaded:
    r_scooter_km = r_scooter / 1000
if kraken_loaded:
    r_kraken_km = r_kraken / 1000

# ==================== 误差统计（相对Scooter）====================
if scooter_loaded:
    print('━' * 56)
    print('【误差统计】相对于Scooter精确解')
    print('━' * 56)
    
    for item in fdtd_data_list:
        print(f'\n【{item["legend_name"]}】')
        
        # 插值到Scooter的距离网格
        f_interp_20m = interp1d(item['r'], item['TL_20m'], kind='linear', fill_value='extrapolate')
        f_interp_80m = interp1d(item['r'], item['TL_80m'], kind='linear', fill_value='extrapolate')
        
        TL_fdtd_20m_interp = f_interp_20m(r_scooter)
        TL_fdtd_80m_interp = f_interp_80m(r_scooter)
        
        # 计算误差（只在0-5km范围内）
        idx_5km = r_scooter <= 5000
        
        err_20m = TL_fdtd_20m_interp[idx_5km] - TL_scooter_20m[idx_5km]
        err_80m = TL_fdtd_80m_interp[idx_5km] - TL_scooter_80m[idx_5km]
        
        # 统计量
        mae_20m = np.mean(np.abs(err_20m))
        rmse_20m = np.sqrt(np.mean(err_20m**2))
        max_20m = np.max(np.abs(err_20m))
        
        mae_80m = np.mean(np.abs(err_80m))
        rmse_80m = np.sqrt(np.mean(err_80m**2))
        max_80m = np.max(np.abs(err_80m))
        
        print(f'  20m深度: MAE={mae_20m:.2f} dB, RMSE={rmse_20m:.2f} dB, Max={max_20m:.2f} dB')
        print(f'  80m深度: MAE={mae_80m:.2f} dB, RMSE={rmse_80m:.2f} dB, Max={max_80m:.2f} dB')
        
        # 保存误差
        item['MAE_20m'] = mae_20m
        item['MAE_80m'] = mae_80m
        item['err_20m_interp'] = err_20m
        item['err_80m_interp'] = err_80m
    
    print()

# ==================== 绘图1：传播损失对比（0-5km）====================
print('━' * 56)
print('【绘图】生成传播损失对比图')
print('━' * 56)
print()

fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ---------- 子图1: 20m深度 ----------
for item in fdtd_data_list:
    if scooter_loaded and 'MAE_20m' in item:
        label = f'{item["legend_name"]} (MAE={item["MAE_20m"]:.2f}dB)'
    else:
        label = item['legend_name']
    ax1.plot(item['r_km'], item['TL_20m'], linestyle=item['linestyle'], 
             color=item['color'], linewidth=1.5, label=label)

if kraken_loaded:
    ax1.plot(r_kraken_km, TL_kraken_20m, 'r--', linewidth=1.2, label='Kraken')
if scooter_loaded:
    ax1.plot(r_scooter_km, TL_scooter_20m, 'k:', linewidth=2, label='Scooter')

ax1.set_xlabel('距离 / km', fontsize=11)
ax1.set_ylabel('传播损失 / dB', fontsize=11)
ax1.set_xlim([0, 5])
ax1.set_ylim([-80, -20])
ax1.legend(loc='lower left', fontsize=9)
ax1.grid(True)
ax1.set_title('接收深度 20 m', fontsize=12, fontweight='bold')

# ---------- 子图2: 80m深度 ----------
for item in fdtd_data_list:
    if scooter_loaded and 'MAE_80m' in item:
        label = f'{item["legend_name"]} (MAE={item["MAE_80m"]:.2f}dB)'
    else:
        label = item['legend_name']
    ax2.plot(item['r_km'], item['TL_80m'], linestyle=item['linestyle'],
             color=item['color'], linewidth=1.5, label=label)

if kraken_loaded:
    ax2.plot(r_kraken_km, TL_kraken_80m, 'r--', linewidth=1.2, label='Kraken')
if scooter_loaded:
    ax2.plot(r_scooter_km, TL_scooter_80m, 'k:', linewidth=2, label='Scooter')

ax2.set_xlabel('距离 / km', fontsize=11)
ax2.set_ylabel('传播损失 / dB', fontsize=11)
ax2.set_xlim([0, 5])
ax2.set_ylim([-80, -20])
ax2.legend(loc='lower left', fontsize=9)
ax2.grid(True)
ax2.set_title('接收深度 80 m', fontsize=12, fontweight='bold')

fig1.suptitle('30 Hz Pekeris波导传播损失对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('TL_comparison_multi_version.png', dpi=150)
print('  ✓ 图1已保存: TL_comparison_multi_version.png')

# ==================== 绘图2：局部放大（1-2km）====================
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

for item in fdtd_data_list:
    ax1.plot(item['r_km'], item['TL_20m'], linestyle=item['linestyle'],
             color=item['color'], linewidth=1.5, label=item['legend_name'])
if kraken_loaded:
    ax1.plot(r_kraken_km, TL_kraken_20m, 'r--', linewidth=1.2, label='Kraken')
if scooter_loaded:
    ax1.plot(r_scooter_km, TL_scooter_20m, 'k:', linewidth=2, label='Scooter')

ax1.set_xlabel('距离 / km', fontsize=11)
ax1.set_ylabel('传播损失 / dB', fontsize=11)
ax1.set_xlim([1, 2])
ax1.set_ylim([-70, -45])
ax1.legend(loc='lower left', fontsize=9)
ax1.grid(True)
ax1.set_title('接收深度 20 m（局部放大1-2km）', fontsize=12, fontweight='bold')

for item in fdtd_data_list:
    ax2.plot(item['r_km'], item['TL_80m'], linestyle=item['linestyle'],
             color=item['color'], linewidth=1.5, label=item['legend_name'])
if kraken_loaded:
    ax2.plot(r_kraken_km, TL_kraken_80m, 'r--', linewidth=1.2, label='Kraken')
if scooter_loaded:
    ax2.plot(r_scooter_km, TL_scooter_80m, 'k:', linewidth=2, label='Scooter')

ax2.set_xlabel('距离 / km', fontsize=11)
ax2.set_ylabel('传播损失 / dB', fontsize=11)
ax2.set_xlim([1, 2])
ax2.set_ylim([-70, -45])
ax2.legend(loc='lower left', fontsize=9)
ax2.grid(True)
ax2.set_title('接收深度 80 m（局部放大1-2km）', fontsize=12, fontweight='bold')

fig2.suptitle('局部放大对比（1-2km）', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('TL_comparison_zoom.png', dpi=150)
print('  ✓ 图2已保存: TL_comparison_zoom.png')

# ==================== 绘图3：误差曲线（相对Scooter）====================
if scooter_loaded:
    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    idx_5km = r_scooter <= 5000
    r_plot = r_scooter[idx_5km] / 1000
    
    for item in fdtd_data_list:
        f_interp = interp1d(item['r'], item['TL_20m'], kind='linear', fill_value='extrapolate')
        err = f_interp(r_scooter[idx_5km]) - TL_scooter_20m[idx_5km]
        ax1.plot(r_plot, err, linestyle=item['linestyle'], color=item['color'],
                 linewidth=1.5, label=item['legend_name'])
    
    ax1.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax1.set_xlabel('距离 / km', fontsize=11)
    ax1.set_ylabel('误差 / dB', fontsize=11)
    ax1.set_xlim([0, 5])
    ax1.set_ylim([-5, 5])
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True)
    ax1.set_title('20m深度误差（相对Scooter）', fontsize=12, fontweight='bold')
    
    for item in fdtd_data_list:
        f_interp = interp1d(item['r'], item['TL_80m'], kind='linear', fill_value='extrapolate')
        err = f_interp(r_scooter[idx_5km]) - TL_scooter_80m[idx_5km]
        ax2.plot(r_plot, err, linestyle=item['linestyle'], color=item['color'],
                 linewidth=1.5, label=item['legend_name'])
    
    ax2.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax2.set_xlabel('距离 / km', fontsize=11)
    ax2.set_ylabel('误差 / dB', fontsize=11)
    ax2.set_xlim([0, 5])
    ax2.set_ylim([-5, 5])
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True)
    ax2.set_title('80m深度误差（相对Scooter）', fontsize=12, fontweight='bold')
    
    fig3.suptitle('FDTD相对Scooter的误差分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('TL_error_analysis.png', dpi=150)
    print('  ✓ 图3已保存: TL_error_analysis.png')

# ==================== 绘图4：误差柱状图 ====================
if scooter_loaded and len(fdtd_data_list) > 0:
    fig4, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(fdtd_data_list))
    width = 0.35
    
    mae_20m_list = [item['MAE_20m'] for item in fdtd_data_list]
    mae_80m_list = [item['MAE_80m'] for item in fdtd_data_list]
    legend_names = [item['legend_name'] for item in fdtd_data_list]
    
    bars1 = ax.bar(x - width/2, mae_20m_list, width, label='20m深度', color=[0.2, 0.6, 0.8])
    bars2 = ax.bar(x + width/2, mae_80m_list, width, label='80m深度', color=[0.8, 0.4, 0.2])
    
    ax.set_xlabel('FDTD版本', fontsize=11)
    ax.set_ylabel('平均绝对误差 / dB', fontsize=11)
    ax.set_title('各版本FDTD的平均绝对误差（相对Scooter）', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(legend_names, rotation=15)
    ax.legend()
    ax.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig('MAE_comparison_bar.png', dpi=150)
    print('  ✓ 图4已保存: MAE_comparison_bar.png')

# ==================== 总结报告 ====================
print()
print('╔════════════════════════════════════════════════════════════════╗')
print('║                      对比完成总结                               ║')
print('╠════════════════════════════════════════════════════════════════╣')
print(f'║  加载的FDTD版本: {len(fdtd_data_list)}')
for item in fdtd_data_list:
    print(f'║    - {item["legend_name"]}')
print(f'║  Scooter精确解: {"✓ 已加载" if scooter_loaded else "✗ 未加载"}')
print(f'║  Kraken简正波: {"✓ 已加载" if kraken_loaded else "✗ 未加载"}')
print('╠════════════════════════════════════════════════════════════════╣')
print('║  生成图片:')
print('║    1. TL_comparison_multi_version.png (总览)')
print('║    2. TL_comparison_zoom.png (局部放大)')
if scooter_loaded:
    print('║    3. TL_error_analysis.png (误差曲线)')
    print('║    4. MAE_comparison_bar.png (误差柱状图)')
print('╚════════════════════════════════════════════════════════════════╝')
print()
print('对比分析完成！请查看生成的图片。')

plt.show()
