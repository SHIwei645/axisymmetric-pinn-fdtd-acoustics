# FDTD柱坐标中心声源问题 - 完整技术总结

## 一、项目背景

用户正在开发**柱坐标FDTD浅海声传播模型**，参考论文为朱嘉慧等的工作。

### 两个版本对比

| 版本 | 声源位置 | r=0处理 | 计算域 | 状态 |
|------|---------|---------|--------|------|
| **边界版本** | r=0边界 (is=1) | 诺伊曼BC: p(1)=p(2) | 只算r≥0 | ✓ 正常工作 |
| **中心版本** | r=0中心 (is=5041) | 多种尝试 | 算r∈[-Rmax,+Rmax] | 有问题待解决 |

### 用户目标
希望实现**中心版本**，让声源在计算域中心，左右两边都真实计算（而不是只算右边然后镜像显示）。

---

## 二、中心版本的核心问题

### 问题1：左侧出现NaN

**现象**：左侧（r<0）的声压值爆炸到Inf，最终变成NaN

**根本原因**：两个问题叠加

#### 原因A：赋值法切断左侧能量
```matlab
p(is, :) = p(is+1, :);  % 每步都把中心设为右边的值
```
这相当于在r=0放了一面"单向墙"：
- 右边的值复制到中心 ✓
- 左边完全没有能量输入 ✗

#### 原因B：左侧差分方向错误

**右侧**（r > 0）：i增加 → r增加 → 物理外向
```matlab
dp_dr = p(i+1) - p(i)      % 正确
dvr_dr = vr(i) - vr(i-1)   % 正确
```

**左侧**（r < 0）：i增加 → r增加（从-5000到0）→ 但波传播方向是i减小！
```matlab
dp_dr = p(i+1) - p(i)      % 错误！应该翻转
dvr_dr = vr(i) - vr(i-1)   % 错误！应该翻转
```

#### 原因C：左侧PML符号错误

PML设计用于吸收外向波，但左右PML用了相同的公式：
```matlab
ar = decay_r * ar - coef_xi_r * dp_dr  % 右侧正确，左侧错误
```

左侧应该翻转符号：
```matlab
ar = decay_r * ar + coef_xi_r * dp_dr  % 左侧：+ 而非 -
```

### 问题2：洛必达版本有14dB偏差

**现象**：用洛必达法则处理r=0时，波形正确但振幅整体偏大14dB

**可能原因**（待验证）：
- 洛必达系数2导致能量过度注入
- 声源能量归一化问题
- 离散化误差

---

## 三、网格布局详解

### 中心版本的网格结构

```
索引:    1        ...      Npml    ...     is      ...    NR_total-Npml  ...  NR_total
         |                  |              |                    |              |
位置:  -Rmax-PML        -Rmax            r=0                  +Rmax        +Rmax+PML
         |                  |              |                    |              |
区域:  [----左PML----][----左物理区----][声源][----右物理区----][----右PML----]
```

### 关键索引
```matlab
NR_half = round(Rmax / dr);           % 单边物理区格点数
NR_total = Npml + NR_half + 1 + NR_half + Npml;  % 总格点数
is = Npml + NR_half + 1;              % 声源索引（r=0）
```

### 坐标定义（有符号r）
```matlab
% p(i) 在 r = (i - is) * Delta
% vr(i) 在 r = (i - is + 0.5) * Delta

r_for_p(is-2) = -2Δ    % 左边
r_for_p(is-1) = -1Δ
r_for_p(is)   = 0      % 中心
r_for_p(is+1) = +1Δ
r_for_p(is+2) = +2Δ    % 右边

r_for_vr(is-1) = -0.5Δ  % vr跨越r=0的左边
r_for_vr(is)   = +0.5Δ  % vr跨越r=0的右边
```

---

## 四、解决方案

### 方案：修复左侧差分方向 + 赋值法（取平均）

#### 修改1：vr更新（Step 2）

**左侧（i < is-1）**：
```matlab
% 翻转差分方向：p(i) - p(i+1) 而非 p(i+1) - p(i)
dp_dr_L = p(i1_L:i2_L, j1:j2) - p(i1_L+1:i2_L+1, j1:j2);  % 翻转!
vr(i1_L:i2_L, j1:j2) = vr(...) - coef_vr(...) .* dp_dr_L;

% PML修正：+ 而非 -
ar(i1_L:i2_L, j1:j2) = decay_r_mat(...) .* ar(...) + coef_xi_r_mat(...) .* dp_dr_L;
```

**vr(is-1) 和 vr(is) 单独处理**：
```matlab
% vr(is-1) 在 r = -0.5Δ，用翻转方向
dp_dr_center_L = p(is-1, j1:j2) - p(is, j1:j2);
vr(is-1, j1:j2) = vr(is-1, j1:j2) - coef_vr(is-1, j1:j2) .* dp_dr_center_L;

% vr(is) 在 r = +0.5Δ，用正常方向
dp_dr_center_R = p(is+1, j1:j2) - p(is, j1:j2);
vr(is, j1:j2) = vr(is, j1:j2) - coef_vr(is, j1:j2) .* dp_dr_center_R;
```

#### 修改2：p更新（Step 4）

**左侧（i < is）**：
```matlab
% 翻转差分方向
dvr_dr_L = vr(i1_L-1:i2_L-1, j1:j2) - vr(i1_L:i2_L, j1:j2);  % 翻转!
dvz_dz_L = vz(...) - vz(...);  % z方向不变
vr_over_r_L = vr(...) ./ r_cyl_mat(...);  % r是负数，自动处理符号

p(i1_L:i2_L, j1:j2) = p(...) - coef_p_div(...) .* (dvr_dr_L + dvz_dz_L) ...
                             - coef_p_cyl(...) .* vr_over_r_L ...
                             - coef_absorption(...) .* p(...);

% PML修正：+ 而非 -
br(i1_L:i2_L, j1:j2) = decay_r_mat(...) .* br(...) + coef_xi_r_mat(...) .* dvr_dr_L;
```

**r=0（i = is）**：跳过，在Step 5处理

**右侧（i > is）**：保持原来的公式不变

#### 修改3：r=0边界条件（Step 5）

```matlab
% 赋值法：取左右平均，让能量双向传播
p(is, :) = 0.5 * (p(is-1, :) + p(is+1, :));
```

**为什么取平均**：
- 原来的 `p(is)=p(is+1)` 只从右边取值，切断左边
- 取平均后左右都有贡献，能量可以双向传播

### 可选方案：洛必达法则

```matlab
% r=0处用洛必达法则计算（不是赋值）
% div(v)|_{r=0} = 2*dvr/dr + dvz/dz

dvr_dr_center = (vr(is, j1:j2) - vr(is-1, j1:j2)) / Delta;
dvz_dz_center = (vz(is, j1:j2) - vz(is, j1-1:j2-1)) / Delta;

p(is, j1:j2) = p(is, j1:j2) - rho*c^2*dt * (2*dvr_dr_center + dvz_dz_center) ...
             - coef_absorption * p(is, j1:j2);
```

**注意**：洛必达版本可能有14dB偏差问题，需要进一步排查。

---

## 五、物理约束和对称性

### 压力场对称性
```
p(-r, z) = p(+r, z)  （偶对称）
```
检验：`p(is-1)/p(is+1)` 应该接近 **1.0**

### 径向速度反对称性
```
vr(-r, z) = -vr(+r, z)  （奇对称）
```
检验：`vr(is-1)/vr(is+1)` 应该接近 **-1.0**

### r=0处的特殊处理

柱坐标散度：
$$\nabla \cdot \vec{v} = \frac{\partial v_r}{\partial r} + \frac{v_r}{r} + \frac{\partial v_z}{\partial z}$$

当r→0时，vr/r 项是0/0型，用洛必达法则：
$$\lim_{r \to 0} \frac{v_r}{r} = \frac{\partial v_r}{\partial r}\bigg|_{r=0}$$

所以r=0处：
$$\nabla \cdot \vec{v}\big|_{r=0} = 2\frac{\partial v_r}{\partial r} + \frac{\partial v_z}{\partial z}$$

---

## 六、声场剖面绘图方法

### 边界版本的绘图（镜像显示）

```matlab
% 1. 保存快照（主循环中）
p_snapshots{k} = p(1:NR, 1:NZ);  % 只取物理区，去掉PML

% 2. 归一化
p_99 = prctile(abs(p_all), 99);
norm_factor = clim_val / p_99;

% 3. 转置（因为imagesc要求行=y轴，列=x轴）
p_snap = p_snapshots{idx}' * norm_factor;  % (NZ, NR)

% 4. 镜像拼接
p_right = p_snap(:, idx_r);           % 右半边（实际计算）
p_left = fliplr(p_right);             % 左半边（镜像）
r_left = -fliplr(r_right);
p_full = [p_left(:,1:end-1), p_right];

% 5. 绘图
imagesc(r_full/1000, z_axis, p_full);
colormap(jet); caxis([-clim_val, clim_val]);
set(gca, 'YDir', 'reverse');  % 深度向下
```

### 中心版本的绘图（无需镜像）

```matlab
% 中心版本左右都是真实计算的，直接显示
p_snap = p_snapshots{idx}';
imagesc(r_axis/1000, z_axis, p_snap);  % r_axis包含负值
```

---

## 七、诊断和监控

### 主循环中添加监控

```matlab
% NaN/Inf检测
if any(isnan(p(:))) || any(isinf(p(:)))
    fprintf('警告: 第 %d 步检测到 NaN/Inf!\n', n);
    break;
end

% 左侧监控（每1000步）
if mod(n, 1000) == 0
    max_p_left = max(abs(p(1:is-1,:)), [], 'all');
    if isnan(max_p_left) || isinf(max_p_left)
        fprintf('警告: 第 %d 步左侧出现 NaN/Inf!\n', n);
        break;
    end
end
```

### 结束后诊断输出

```matlab
% 压力对称性
fprintf('p(is-1)/p(is+1) = %.4f (理想值: 1.0)\n', p(is-1,js)/(p(is+1,js)+eps));

% vr反对称性
fprintf('vr(is-1)/vr(is+1) = %.4f (理想值: -1.0)\n', vr(is-1,js)/(vr(is+1,js)+eps));

% 左侧最大值
fprintf('max(abs(p(1:is-1,:))) = %.6e\n', max(abs(p(1:is-1,:)), [], 'all'));
```

---

## 八、代码文件清单

| 文件名 | 描述 | 状态 |
|--------|------|------|
| `untitled.m`（边界版本） | 声源在r=0边界，只算r≥0 | ✓ 正常 |
| `FDTD_center_fixed_assign.m` | 中心版本，修复左侧差分+赋值法 | 待测试 |
| `FDTD_center_fixed_left.m` | 中心版本，修复左侧差分+洛必达 | 待测试 |

---

## 九、待解决问题

1. **验证修复后的中心版本**：运行 `FDTD_center_fixed_assign.m`，检查：
   - 左侧是否还会爆炸
   - 对称性 `p(is-1)/p(is+1)` 是否接近1.0
   - 反对称性 `vr(is-1)/vr(is+1)` 是否接近-1.0

2. **14dB偏差问题**：如果使用洛必达版本，需要排查：
   - 系数2是否正确
   - 声源能量归一化
   - 与边界版本对比TL曲线

3. **声场剖面验证**：用中心版本绘制声场剖面，检查左右是否真正对称

---

## 十、关键公式总结

### FDTD更新方程

**速度更新**：
$$v_r^{n+1} = v_r^n - \frac{\Delta t}{\rho \Delta} (p_{i+1} - p_i)$$

**压力更新**（柱坐标）：
$$p^{n+1} = p^n - \rho c^2 \Delta t \left( \frac{\partial v_r}{\partial r} + \frac{v_r}{r} + \frac{\partial v_z}{\partial z} \right)$$

### 左侧差分翻转

| 变量 | 右侧（正常） | 左侧（翻转） |
|------|------------|-------------|
| dp_dr | p(i+1) - p(i) | p(i) - p(i+1) |
| dvr_dr | vr(i) - vr(i-1) | vr(i-1) - vr(i) |
| PML ar | decay*ar - coef*dp_dr | decay*ar + coef*dp_dr |
| PML br | decay*br - coef*dvr_dr | decay*br + coef*dvr_dr |

---

*文档生成时间：2024年*
*用途：传递给下一个对话，恢复上下文记忆*
