# FDTD柱坐标声传播项目总结

## 项目背景

实现柱坐标下的FDTD水声传播模型，用于计算Pekeris波导中的传播损失(TL)，与Scooter/Kraken基准进行对比验证。

## 核心问题：r=0 处的处理

柱坐标波动方程中有 vr/r 项，当 r→0 时需要特殊处理。

### 声压更新公式
$$\frac{\partial p}{\partial t} = -\rho c^2 \left(\frac{\partial v_r}{\partial r} + \frac{v_r}{r} + \frac{\partial v_z}{\partial z}\right)$$

---

## 两种版本对比

### 版本1：声源在边界（the_LATEST_version.m）
- 声源在 i=1，即 r=0
- p(1) 用边界条件 p(1)=p(2)
- vr(1) 在 r=0.5Δ，vr/r 不会除零
- **结果**：和Scooter吻合较好（特别是用小步长 Δ=0.5m 时）

### 版本2：声源在中心
- 声源在 i=is（计算域中心），r=0
- 左边 r<0，右边 r>0
- p(is) 在 r=0，需要特殊处理

---

## 声源在中心的三种处理方法

### 方法A：赋值法（untitled.m）
```matlab
p(is, j) = 0.5 * (p(is-1, j) + p(is+1, j));
```
**问题**：p(is) 不通过波动方程更新，只是插值，不准确。TL曲线整体偏移约15-20dB。

### 方法B：洛必达法则（FDTD_center_Lhopital.m）
当 r→0 时，vr/r → dvr/dr，所以：
$$\frac{\partial p}{\partial t} = -\rho c^2 \left(2\frac{\partial v_r}{\partial r} + \frac{\partial v_z}{\partial z}\right)$$

```matlab
dvr_dr_center = (vr(is, j) - vr(is-1, j)) / Delta;
p(is, j) = p(is, j) - rho*c^2*dt * (2*dvr_dr_center + dvz_dz_center);
```
**问题**：系数2导致声场不对称！
- 实测 vr(is)/vr(is-1) = -2.13（应该是-1）
- p(is-1) 和 p(is+1) 不对称
- TL曲线整体偏移约14dB

### 方法C：直接法（FDTD_center_direct.m）【待验证】
p(is) 也用普通波动方程更新，vr/r 直接用 vr(is)/r_cyl_mat(is) = vr(is)/0.5Δ

```matlab
% 右半边从 is 开始，包括 r=0 那一列
i1_R = is;  % 而不是 is+1
vr_over_r_R = vr(i1_R:i2_R, j1:j2) ./ r_cyl_mat(i1_R:i2_R, j1:j2);
% 对于 i=is: vr_over_r = vr(is) / 0.5Δ
```

**理论依据**：
- vr 在半格点，vr(is) 在 r=+0.5Δ，不是 r=0
- vr/r = vr(is) / 0.5Δ 不会除零
- 不需要特殊处理，和其他点用完全相同的公式
- 参考论文：田保林《柱坐标下Euler方程数值边界条件的一种处理方法》、熊嫘《柱对称条件下地震面波波场正演研究》

---

## 关键参数

| 参数 | 值 |
|------|-----|
| 频率 f0 | 30 Hz |
| 水深 H | 100 m |
| 声源深度 zs | 80 m |
| 海水声速 c_w | 1500 m/s |
| 海底声速 c_b | 1600 m/s |
| 空间步长 Delta | 1 m |
| 时间步长 dt | 0.00035 s |
| 最大距离 Rmax | 5000 m |
| PML层数 | 40 |
| 接收深度 | 20m, 80m |
| 参考点距离 | 1m |

---

## Scooter基准数据

### 20m深度
| 距离(km) | Scooter(dB) | Kraken(dB) |
|----------|-------------|------------|
| 1.0 | -57.36 | -59.72 |
| 2.0 | -59.04 | -59.35 |
| 5.0 | -63.41 | -63.38 |

### 80m深度
| 距离(km) | Scooter(dB) | Kraken(dB) |
|----------|-------------|------------|
| 1.0 | -49.21 | -48.50 |
| 2.0 | -53.02 | -52.76 |
| 5.0 | -56.90 | -56.87 |

---

## 下一步：验证直接法

运行 FDTD_center_direct.m，检查：

1. **对称性**：代码最后会打印
   - p(is-2), p(is-1), p(is), p(is+1), p(is+2)
   - vr(is-1), vr(is), 以及比值（应该接近-1）

2. **TL曲线**：和Scooter对比，看是否吻合

3. **P_ref_f0**：参考点声压幅度，和边界版本(3.5981e+03)对比

---

## 文件列表

- `/mnt/user-data/uploads/the_LATEST_version.m` - 边界版本（已验证OK）
- `/mnt/user-data/uploads/untitled.m` - 中心版本，赋值法
- `/mnt/user-data/outputs/FDTD_center_Lhopital.m` - 中心版本，洛必达法则
- `/mnt/user-data/outputs/FDTD_center_direct.m` - 中心版本，直接法【待验证】

---

## 核心结论

1. **vr/r 不会除零**：因为 vr 在半格点（r=0.5Δ），不在 r=0

2. **洛必达的系数2有问题**：破坏了对称性

3. **直接法应该是正确的**：
   - 更新 p(is) 时，vr/r = vr(is) / 0.5Δ
   - 不需要特殊处理
   - 和论文方法一致（网格偏移半格点避免奇异性）

4. **边界版本为什么能工作**：
   - p(1) 用 p(1)=p(2) 是因为左边没有点
   - 实际上 vr/r 计算正常，没有除零问题
