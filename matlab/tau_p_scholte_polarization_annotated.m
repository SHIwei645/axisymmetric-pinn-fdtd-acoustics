%% ============================================================================
%  Scholte 波提取与极化分析  ——  详细注释版
%  ----------------------------------------------------------------------------
%  【这份脚本在做什么】
%  对海底地震记录的两个质点速度分量 Vx(水平)和 Vz(垂直)做处理, 目的是:
%    (1) 用 tau-p(线性 Radon)变换, 按"视速度/慢度"把 Scholte 波从其它波
%        (直达 P、水中波、边界反射等)里分离出来;
%    (2) 把分离出的 Scholte 波反变换回 7 个指定 OBS(海底地震仪)位置的时域波形;
%    (3) 对每个 OBS 的 (Vx, Vz) 做"质点运动极化分析", 求出:
%          - 直线度  rectilinearity   (1=直线运动, 0=圆)
%          - 椭率    ellipticity      (短轴/长轴)
%          - 主轴方位 angle           (椭圆长轴在 Vx-Vz 平面里的倾角)
%          - 旋转方向 rotation        (顺/逆时针 → 区分 Scholte/Rayleigh 的进/逆进)
%
%  【整体流程】
%    读 bin → 降采样+截断 → (沿走时 mute) → tau-p 正变换(只用干净孔径)
%    → 在 tau-p 域用慢度带通只留 Scholte → 反变换到各 OBS 偏移
%    → 走时窗内找峰 → 取极化窗 → 协方差特征分解 → 出极化参数与图件
%
%  【与师兄那份 tau_p_invs.m 的核心区别(详见随附技术文档)】
%    本版做了 7 处关键改造, 都写在下面的注释里; 一句话概括:
%    师兄那份是"单分量 + 绝对坐标 + 全孔径"的 tau-p 正/反变换演示(输出滤波后记录),
%    本版是"双分量 + 偏移坐标 + 孔径限制 + 慢度带通 + 极化"的完整 Scholte 提取流水线。
%
%  【相对原版(未修正版)的 7 处关键修改】
%   [1] tau-p 用"相对声源的偏移"坐标(x - src_x), 不再用绝对坐标。
%       原版用 15060~45030 的绝对坐标 → 时移 s=x*p/dt 高达 10~40s,
%       把 Scholte 能量推出 tau 网格丢掉; 改成偏移后能量落在 tau≈0 附近。
%   [2] 孔径限制: 只用 x<=x_clean_max 的"干净近中道"做正变换,
%       把靠近右边界(~40000-50000m)被污染的远道排除, 避免污染整张 p-tau。
%   [3] 时间窗延长到 35s: 远点(45030)的慢 Scholte 到时约 31s, 需要足够长
%       的 tau/输出时间轴才能容纳(尤其是外推重建)。
%   [4] 落在污染区的远点(>x_clean_max)由干净孔径的 p-tau "外推"重建。
%       介质横向均匀 → Scholte 频散处处相同, 外推站得住; 极化只看 Vx:Vz
%       的比值与相位, 外推幅度即便不准也不影响极化结论。
%   [5] 峰值搜索限制在 Scholte 理论走时窗内, 防止抓到反演/边界假象。
%   [6] 极化增加"旋转方向"(顺/逆时针)判别 —— Scholte/Rayleigh 的关键判据。
%   [7] dec_x=1: 不做空间抽样, 避免慢速/高频 Scholte 的空间假频。
%
%  【数据格式】
%    2998 道, 80000 时间步, float32, column-major(列优先) [trace, time]
%    dt=0.0005s, dx=10m, 第 0 道在 15060m (声源@10000m + 偏移 5060m)
%% ============================================================================

clear; clc; close all;   % 清变量 / 清屏 / 关所有图窗, 保证每次从干净状态开始

%% ======================== 用户参数 ========================
%  本节集中放所有可调参数。改这一节即可适配新数据, 下面正文尽量不出现"魔数"。

% ---- 文件路径 ----
vx_file = 'receivers_vx(2).bin';   % 水平分量 Vx 的二进制文件
vz_file = 'receivers_vz(2).bin';   % 垂直分量 Vz 的二进制文件

% ---- 数据参数(必须与写文件时完全一致, 否则 fread 读错、画出来全乱) ----
num_traces = 2998;     % 空间道数(接收器个数)
nt_full    = 80000;    % 每道的时间采样点数
dt_full    = 0.0005;   % 原始时间采样间隔(s) → 原始 Nyquist = 1/(2*dt) = 1000Hz
dx         = 10;       % 道间距(m)
start_m    = 15060;    % 第一道的"绝对"位置(m) = 声源 10000 + 第一道偏移 5060
src_x      = 10000;    % 声源"绝对"位置(m)  ← [修改1关键] 偏移坐标要用它做基准

% ---- 7 个目标 OBS 的绝对位置(m) ----
%  最终要在这 7 个点上重建波形并做极化。注意最远点 45030m 超出了 x_clean_max(38000),
%  所以它属于"孔径外", 将由外推得到(见 labels=extrap)。
target_distances = [15060, 20060, 25100, 29980, 35040, 40140, 45030];

% ---- 降采样 ----
dec   = 4;   % 时间降采样倍数: 每 4 个点取 1 个 → dt 变 4 倍, 正变换循环量降 4 倍
dec_x = 1;   % 空间降采样: 1=不抽。增大可加速正变换, 但慢/高频 Scholte 易空间假频, 故保持 1

% ---- 慢度网格 (s/m) ----
%  慢度 p = 1/视速度。正变换会在 [pmin, pmax] 上扫 np_slowness 个 p 值。
pmin = 0;          % 只取正慢度(对应沿 +x 远离声源传播)。沿 -x 的边界反射落在负 p, 被自动排除
pmax = 0.0015;     % 最大慢度 → 对应最小视速度 1/pmax ≈ 667 m/s(要能覆盖最慢的 Scholte)
np_slowness = 300; % p 轴点数 → 慢度分辨率 = (pmax-pmin)/(np-1)。越大越精细但越慢

% ---- Scholte 慢度带 [s/m] ----
%  这是"只保留 Scholte"的关键窗口。由远点干净到时反推:
%  Scholte ≈ 1400 m/s(35030m/25s, 30140m/22s)。把带卡在 ~1282-1481 m/s, 中心 ~1380,
%  同时避开 1500 m/s 的水中波(声波)。重跑后看 tau_p_panels.png 里 τ≈0 附近那团真
%  Scholte 能量, 再微调这两个端点。
scholte_p_lo = 0.000675;   % 带的"快端"慢度 → v = 1/p ≈ 1481 m/s(已避开 1500 水中波)
scholte_p_hi = 0.000780;   % 带的"慢端"慢度 → v = 1/p ≈ 1282 m/s
v_hi = 1 / scholte_p_lo;   % 由快端慢度得到的"快速度"(数值上 ≈1481, 注释写 1500 是约值)
v_lo = 1 / scholte_p_hi;   % 由慢端慢度得到的"慢速度"(≈1282)
%  注: v_hi/v_lo 同时用于后面 moveout_mute 的走时窗与找峰窗的上下界。

% ---- 带通滤波 (Hz) ----
%  反变换出的单道再做一次零相位带通, 去掉低频漂移和高频噪声, 突出 Scholte 主频带。
bp_f1 = 5;    % 低截止
bp_f2 = 60;   % 高截止(Scholte 主能量应落在此带内)

% ---- 孔径限制: 只用绝对位置 <= x_clean_max 的道做正变换 ----  [修改2关键]
%  远道靠近模型右边界, 含强边界反射污染; 让它们参与正变换会污染整张 p-tau 图。
%  做法: 照 original_space_time.png 里"边界能量开始侵入"的位置来设这个阈值。
x_clean_max = 38000;   % m

% ---- 时间截断 (s) ----  [修改3]
%  需足够长以容纳最远点(外推)的慢 Scholte(到时 ~31s); 否则慢波尾巴被切掉。
t_cut_s = 35;

% ---- 走时窗外能量抑制(moveout mute) ----  [修改: 原 false → 现 true]
%  因为 t_cut 延长到 35s, 会把晚到的边界反射也带进来; 必须开启此 mute:
%  它按每道偏移, 沿 Scholte 的走时(t = offset/v)开一个梯形窗, 切掉窗外的
%  早到体波(P 波)和晚到边界反射, 只保留 Scholte 走时附近的能量。
use_moveout_mute = true;
mm_pre_s   = 1.0;   % 走时窗"前缘"余量(s): 窗起点 = offset/v_hi - pre
mm_post_s  = 2.5;   % 走时窗"后缘"余量(s): 窗终点 = offset/v_lo + post
mm_taper_s = 0.6;   % 窗两侧余弦锥化宽度(s), 防止硬截断造成频谱振铃

% ---- 极化时窗半宽 (ms) ----
%  在找到的 Scholte 能量峰附近, 取 ±pol_halfwin_ms 的窗做极化(协方差)分析。
%  太窄→统计不稳; 太宽→混入其它到时, 椭圆被污染。
pol_halfwin_ms = 400;

% ---- 输出目录 ----
outdir = 'scholte_out_fixed';

%% ======================== 创建输出目录 ========================
if ~exist(outdir, 'dir')
    mkdir(outdir);   % 目录不存在就创建, 所有图件/结果存这里
end

%% ======================== 1. 读取数据 ========================
fprintf('========================================\n');
fprintf('Step 1: 读取 receivers_vx/vz.bin\n');
fprintf('========================================\n');

all_offsets = start_m + (0:num_traces-1) * dx;   % 每道的"绝对"位置(m): 15060,15070,...
fprintf('  接收器数: %d, 时间步: %d\n', num_traces, nt_full);
fprintf('  dt=%.4fs, dx=%dm\n', dt_full, dx);
fprintf('  绝对位置范围: %.0fm ~ %.0fm\n', all_offsets(1), all_offsets(end));
fprintf('  声源@%.0fm, 偏移范围 +%.0fm ~ +%.0fm\n', ...
        src_x, all_offsets(1)-src_x, all_offsets(end)-src_x);

% ---- 读取 Vx ----
%  文件是 column-major [trace, time], 即先存第 1 道的所有时间, 再存第 2 道...
%  fread 按 [num_traces, nt_full] 读出后, 行=道、列=时间; 转置成 [time, trace]
%  方便后续"行=时间、列=空间"的地震记录习惯(imagesc 纵轴时间、横轴空间)。
fid = fopen(vx_file, 'rb');
if fid < 0, error('打不开文件: %s', vx_file); end   % 文件名/路径错会在此报错
Bx = fread(fid, [num_traces, nt_full], 'float32');   % float32 = 4 字节单精度
fclose(fid);
Bx = Bx';   % [trace,time] → [time,trace]

fid = fopen(vz_file, 'rb');
if fid < 0, error('打不开文件: %s', vz_file); end
Bz = fread(fid, [num_traces, nt_full], 'float32');
fclose(fid);
Bz = Bz';

fprintf('  数据形状: [%d, %d] (time x trace)\n', size(Bx,1), size(Bx,2));

%% ======================== 2. 降采样 + 时间截断 ========================
fprintf('\n========================================\n');
fprintf('Step 2: 降采样 + 时间截断\n');
fprintf('========================================\n');

% ---- 时间降采样 ----
%  简单"每 dec 个点取 1 个"。dt 相应放大 dec 倍, 采样点数缩小 dec 倍。
if dec > 1
    Bx = Bx(1:dec:end, :);
    Bz = Bz(1:dec:end, :);
    dt = dt_full * dec;     % 新的时间采样间隔
else
    dt = dt_full;
end
% 注: 这是裸抽点, 没做抗混叠低通。但震源是 40Hz Ricker, 主能量 < ~80Hz,
%     远低于抽样后的 Nyquist(此处 1/(2*0.002)=250Hz), 所以混叠可忽略。
%     若换更高频的源或更大的 dec, 应先低通再抽点。
tn = size(Bx, 1);   % 降采样后的时间点数
fprintf('  降采样后: %d步, dt=%.4fs (Nyquist=%.0fHz)\n', tn, dt, 0.5/dt);

% ---- 时间截断到 t_cut_s, 末端余弦锥化 ----
%  把 t_cut_s 之后的样点置零, 并在截断点前 0.5s 内做余弦渐降, 避免硬截断振铃。
if ~isempty(t_cut_s)
    icut = round(t_cut_s / dt);          % 截断点对应的样点索引
    if icut < tn                          % 只有当截断点在数据内才处理
        w = min(round(0.5 / dt), icut - 1);   % 锥化宽度: 0.5s 对应的样点数
        taper = ones(tn, 1);                  % 先全 1
        if w > 0
            % 截断点前 w 个样点: 从 1 余弦降到 0(半个余弦)
            taper(icut-w+1:icut) = 0.5 * (1 + cos(pi * (1:w)' / w));
        end
        taper(icut+1:end) = 0;            % 截断点之后全 0
        Bx = Bx .* taper;                 % 逐道乘窗(广播到所有列)
        Bz = Bz .* taper;
        tn = icut;                        % 更新有效时间长度
        Bx = Bx(1:tn, :);                 % 真正裁掉尾部, 减小后续计算量
        Bz = Bz(1:tn, :);
    end
end
fprintf('  截断后: %d步, 时长=%.2fs\n', tn, tn*dt);

%% ======================== 2.5 绘制原始记录 ========================
%  画 Vx/Vz 的 (空间×时间) 灰度图, 并用绿色竖线标出孔径上限 x_clean_max,
%  方便目视确认"边界污染从哪开始", 据此回头调 x_clean_max。
x_axis = all_offsets;            % 横轴: 绝对位置(m)
t_axis = (0:tn-1)' * dt;         % 纵轴: 时间(s)

figure('Position', [100 100 1200 600]);
subplot(1,2,1);
imagesc(x_axis, t_axis, Bx); set(gca,'YDir','normal');   % YDir normal: 时间向上为正
xlabel('Space/m','FontSize',15,'FontName','Times New Roman');
ylabel('Time/s','FontSize',15,'FontName','Times New Roman');
title('Vx (Original)','FontSize',18,'FontName','Times New Roman');
set(gca,'FontSize',15,'FontWeight','bold','FontName','Times New Roman'); colorbar;
hold on; xline(x_clean_max,'g-','clean aperture','LineWidth',2);  % 孔径上限标记

subplot(1,2,2);
imagesc(x_axis, t_axis, Bz); set(gca,'YDir','normal');
xlabel('Space/m','FontSize',15,'FontName','Times New Roman');
ylabel('Time/s','FontSize',15,'FontName','Times New Roman');
title('Vz (Original)','FontSize',18,'FontName','Times New Roman');
set(gca,'FontSize',15,'FontWeight','bold','FontName','Times New Roman'); colorbar;
hold on; xline(x_clean_max,'g-','clean aperture','LineWidth',2);

saveas(gcf, fullfile(outdir, 'original_space_time.png'));
fprintf('  已保存原始记录图(含孔径上限标记)\n');

%% ======================== 3. tau-p 正变换(仅干净孔径) ========================
fprintf('\n========================================\n');
fprintf('Step 3: tau-p正变换 (孔径限制 + 偏移坐标)\n');
fprintf('========================================\n');

% ---- 挑出参与变换的"干净道", 并换算成偏移坐标 ----
ix_all    = 1:dec_x:num_traces;                 % 全部道的索引(按 dec_x 抽)
x_abs_all = start_m + (ix_all - 1) * dx;        % 这些道的绝对位置
keep      = x_abs_all <= x_clean_max;           % [修改2] 只保留 <= 孔径上限的道
ix_used   = ix_all(keep);                       % 实际参与变换的道索引
x_used    = (start_m + (ix_used - 1) * dx) - src_x;   % [修改1关键] 偏移坐标 = 绝对位置 - 声源
nx_used   = numel(ix_used);                     % 参与变换的道数
%  ★为什么必须用偏移坐标: tau-p 把事件按 t = tau + p*x 累加。Scholte 的到时
%   t = offset/v 写成 t = p_sch * offset, 即在偏移坐标下截距 tau≈0、聚焦在网格内。
%   若用绝对坐标 x_abs(从 15060 起), 截距变成 tau0 = -src_x/v ≈ -7s(负值出网格),
%   Scholte 能量就被推丢了。这正是原版的 bug。

fprintf('  参与变换的道数: %d (dec_x=%d)\n', nx_used, dec_x);
fprintf('  绝对位置: %.0fm ~ %.0fm\n', x_abs_all(find(keep,1,'first')), x_abs_all(find(keep,1,'last')));
fprintf('  对应偏移: +%.0fm ~ +%.0fm\n', x_used(1), x_used(end));

p   = linspace(pmin, pmax, np_slowness);   % 慢度轴
tau = (0:tn-1)' * dt;                      % 截距时间轴(与原始时间轴同采样)

% 取出参与变换的道(只在干净孔径内)
Bxu = Bx(:, ix_used);
Bzu = Bz(:, ix_used);

% ---- 可选: 沿 Scholte 走时开窗 mute ----  [修改]
%  在进正变换前, 先把每道里 Scholte 走时窗以外的能量(早到 P、晚到边界反射)压掉,
%  让 tau-p 域更干净。窗按 [offset/v_hi - pre, offset/v_lo + post] 逐道确定。
if use_moveout_mute
    fprintf('  应用走时窗mute: [off/%.0f-%.1fs, off/%.0f+%.1fs]\n', v_hi, mm_pre_s, v_lo, mm_post_s);
    [Bxu, Bzu] = moveout_mute(Bxu, Bzu, dt, x_used, v_hi, v_lo, mm_pre_s, mm_post_s, mm_taper_s);
end

% ---- 正变换 ----
fprintf('  Vx tau-p正变换...\n');
tpVx = taup_forward(Bxu, dt, x_used, p);   % Vx 的 tau-p 谱
fprintf('  Vz tau-p正变换...\n');
tpVz = taup_forward(Bzu, dt, x_used, p);   % Vz 的 tau-p 谱
fprintf('  tau-p域大小: [%d, %d]\n', size(tpVx,1), size(tpVx,2));

%% ======================== 4. 绘制 p-tau 图 ========================
fprintf('\n========================================\n');
fprintf('Step 4: 绘制p-tau图\n');
fprintf('========================================\n');

figure('Position', [100 100 1400 500]);
vref = [3264, 1836, 1500]; vname = {'P 3264','Vs 1836','Water 1500'};  % 参考速度(画竖线)

for c = 1:2
    if c == 1, tp = tpVx; title_str = 'Vx'; else, tp = tpVz; title_str = 'Vz'; end
    subplot(1,2,c);
    M = abs(tp);                              % 取幅度(tau-p 这里是实数, abs 即取绝对值)
    cmax = prctile(M(:), 99.5);               % 用 99.5 分位做色标上限, 抗个别极端值
    if cmax == 0, cmax = 1; end
    imagesc(p*1000, tau, M); set(gca,'YDir','normal');   % 横轴慢度(ms/m), 纵轴 tau(s)
    colormap(hot); caxis([0, cmax]); colorbar;
    xlabel('Slowness p (ms/m)','FontSize',12);
    ylabel('Tau (s)','FontSize',12);
    title(sprintf('|tau-p|  %s', title_str),'FontSize',14);
    hold on;
    % 画参考速度竖线(P、Vs、水中波各对应一个慢度 1000/v, 单位 ms/m)
    for iv = 1:numel(vref)
        pv = 1000 / vref(iv);
        if pv >= pmin*1000 && pv <= pmax*1000
            xline(pv,'--c',vname{iv},'LineWidth',1,'LabelVerticalAlignment','bottom');
        end
    end
    % 用半透明绿色方块标出 Scholte 慢度带(就是后面要保留的那条带)
    lo_ms = scholte_p_lo*1000; hi_ms = scholte_p_hi*1000;
    patch([lo_ms hi_ms hi_ms lo_ms],[tau(1) tau(1) tau(end) tau(end)], ...
          'g','FaceAlpha',0.1,'EdgeColor','none');
    hold off;
end
sgtitle(sprintf('tau-p (%d clean receivers, offset coords)', nx_used),'FontSize',13);
saveas(gcf, fullfile(outdir, 'tau_p_panels.png'));
fprintf('  已保存: tau_p_panels.png\n');

%% ======================== 5. Scholte带mute + 反变换到7个OBS ========================
fprintf('\n========================================\n');
fprintf('Step 5: Scholte带mute + 反变换到目标OBS\n');
fprintf('========================================\n');
fprintf('  Scholte慢度带: [%.6f, %.6f] s/m → v=%.0f~%.0f m/s\n', ...
        scholte_p_lo, scholte_p_hi, v_lo, v_hi);

% ---- 在 tau-p 域只保留 Scholte 慢度带(其余慢度成分置零)----
%  这一步就是"速度滤波/扇形滤波"的核心: 把 Scholte 之外的 P、水中波、边界反射
%  对应的慢度成分全部抹掉, 只留绿带内的能量。mask 两侧余弦锥化防振铃。
mask   = scholte_mask(p, scholte_p_lo, scholte_p_hi);
tpVx_m = tpVx .* mask;   % 逐列(每个 p)乘以带通权重
tpVz_m = tpVz .* mask;

obs_offset = target_distances - src_x;          % 各目标 OBS 的偏移(= 反变换坐标 xq)
summary = zeros(numel(target_distances), 4);    % 汇总表: [RL, Ellip, Angle, Rotation]
labels  = strings(numel(target_distances),1);   % 标注每点是插值(孔径内)还是外推(孔径外)

for id = 1:numel(target_distances)
    abs_pos = target_distances(id);             % 当前 OBS 绝对位置
    off     = obs_offset(id);                   % 当前 OBS 偏移
    xq      = off;                              % [关键] 反变换用偏移坐标, 与正变换一致
    is_extrap = abs_pos > x_clean_max;          % 是否在干净孔径之外
    labels(id) = ternary(is_extrap, "extrap", "interp");  % 孔径外=外推, 孔径内=插值

    fprintf('\n  OBS %dm (+%dm, %s)...\n', abs_pos, off, labels(id));

    % ---- 反变换重建单道 ----  [修改4]
    %  对单个偏移 xq 把保留下来的各慢度成分按 t = tau + p*xq 叠加回时域。
    %  当 xq 在孔径外时, 等价于"用干净孔径学到的 Scholte 频散去外推"该点波形。
    %  合理性: 介质横向均匀 → Scholte 频散处处相同; 且极化只看 Vx:Vz 比值与相位,
    %  外推幅度即便不准也不影响极化结论。
    recVx = taup_inverse_trace(tpVx_m, dt, xq, p);
    recVz = taup_inverse_trace(tpVz_m, dt, xq, p);

    % ---- 带通 ----
    %  去低频漂移/高频噪声, 突出 Scholte 主频带, 为极化做准备。
    recVx = bandpass_fft(recVx, dt, bp_f1, bp_f2);
    recVz = bandpass_fft(recVz, dt, bp_f1, bp_f2);

    % ---- 在 Scholte 理论走时窗内找能量峰 ----  [修改5]
    %  先算瞬时能量 Vx^2+Vz^2 并盒式平滑; 再只在 [off/v_hi-1, off/v_lo+2] 这个
    %  Scholte 理论到时窗里找最大值, 防止抓到反变换/边界产生的假象峰。
    en  = smooth_box(recVx.^2 + recVz.^2, round(0.02/dt));   % 20ms 盒式平滑
    tw1 = max(1,  floor((off / v_hi - 1.0) / dt));           % 窗左界(样点)
    tw2 = min(tn, ceil ((off / v_lo + 2.0) / dt));           % 窗右界(样点)
    [~, rel] = max(en(tw1:tw2));                             % 窗内峰的相对位置
    ipk = tw1 + rel - 1;                                     % 峰的绝对样点索引

    % ---- 取极化窗 ----
    %  以峰为中心, 取 ±pol_halfwin_ms 的窗做极化分析。
    hw = round(pol_halfwin_ms / 1000 / dt);   % 半宽(样点)
    i1 = max(1, ipk - hw);
    i2 = min(tn, ipk + hw);
    wvx = recVx(i1:i2);                        % 窗内 Vx
    wvz = recVz(i1:i2);                        % 窗内 Vz
    tw  = (0:numel(wvx)-1)' * dt * 1000;       % 窗内时间轴(ms), 仅供画 3D 轨迹

    % ---- 归一化 ----
    %  用 Vx、Vz 的共同最大幅度归一, 使两分量量纲一致、椭圆形状不被整体幅度影响。
    g = max(max(abs(wvx)), max(abs(wvz)));
    if g > 0, wvx = wvx/g; wvz = wvz/g; end

    % ---- 极化分析 ----  [修改6: 含旋转方向]
    %  协方差特征分解给出直线度/椭率/主轴方位; 有向面积给出旋转方向(进/逆进)。
    P = polarization_2d(wvx, wvz);

    % ---- 3D 极化轨迹图(时间-Vx-Vz)----
    plot_polarization_3d(wvx, wvz, tw, sprintf('OBS %dm (%s)', abs_pos, labels(id)), ...
                         fullfile(outdir, sprintf('scholte_pol_%dm.png', abs_pos)), P);

    % ---- 记录到汇总表并打印 ----
    summary(id,:) = [P.rectilinearity, P.ellipticity, P.angle_deg, P.rotation];
    fprintf('    RL=%.3f  Ellip=%.3f  Angle=%.1fdeg  Rot=%s  Peak@%.2fs\n', ...
            P.rectilinearity, P.ellipticity, P.angle_deg, rot_str(P.rotation), (ipk-1)*dt);

    % ---- 波形图(整道 Vx/Vz, 竖线标出找到的峰)----
    figure('Visible','off');   % 不弹窗, 直接存盘
    t_all = (0:tn-1)' * dt;
    subplot(2,1,1);
    plot(t_all, recVx, 'b-', 'LineWidth', 0.5); ylabel('Vx');
    title(sprintf('Scholte Vx - OBS %dm (%s)', abs_pos, labels(id)));
    grid on; set(gca,'GridAlpha',0.3); hold on;
    xline((ipk-1)*dt, 'k--');
    subplot(2,1,2);
    plot(t_all, recVz, 'r-', 'LineWidth', 0.5); ylabel('Vz'); xlabel('Time (s)');
    title(sprintf('Scholte Vz - OBS %dm (%s)', abs_pos, labels(id)));
    grid on; set(gca,'GridAlpha',0.3); hold on; xline((ipk-1)*dt, 'k--');
    saveas(gcf, fullfile(outdir, sprintf('waveform_%dm.png', abs_pos)));
    close;
end

%% ======================== 6. 汇总 ========================
%  把 7 个 OBS 的极化参数打成一张表, 便于横向对比(同一 Scholte 波场各点应一致)。
fprintf('\n========================================\n');
fprintf('SCHOLTE WAVE POLARIZATION SUMMARY\n');
fprintf('========================================\n');
fprintf('%9s  %7s  %7s  %7s  %9s  %7s\n','Abs(m)','Off(m)','RL','Ellip','Angle','Rot');
fprintf('-----------------------------------------------------------\n');
for id = 1:numel(target_distances)
    fprintf('%9d  %7d  %7.3f  %7.3f  %9.1f  %7s\n', ...
            target_distances(id), obs_offset(id), ...
            summary(id,1), summary(id,2), summary(id,3), rot_str(summary(id,4)));
end
fprintf('========================================\n');
fprintf('  Rot: CCW/CW = 在(Vx,Vz)平面内的旋转方向\n');
fprintf('       进/逆进取决于你的z轴正向与传播方向约定; 同一波场各点应保持一致\n');
fprintf('图件保存在: %s\n', outdir);
fprintf('===== DONE =====\n');


%% ======================== 局部函数 ========================
%  以下为本脚本用到的所有子函数。MATLAB 中脚本末尾可定义 local functions。

function tp = taup_forward(data, dt, x, p)
% -------------------------------------------------------------------------
% 线性 Radon(tau-p / 倾斜叠加)正变换
%   数学定义:  tp(tau, p) = Σ_x  data(t = tau + p*x,  x)
%   物理意义:  对每个慢度 p, 沿一族斜率为 p 的直线 t=tau+p*x 把各道叠加。
%             一个视速度=1/p、截距时间=tau0 的平面波(线性同相轴)会在
%             (tau0, p0) 处"聚焦"成一个亮点。
%   输入:  data [nt×nx] 时间×空间; dt 采样间隔; x 各道偏移; p 慢度数组
%   输出:  tp   [nt×np] 截距×慢度
%   注意:  这是"叠加"(伴随算子), 不是严格可逆变换 —— 详见技术文档 Q&A。
% -------------------------------------------------------------------------
    [nt, nx] = size(data);
    npv = numel(p);
    tp = zeros(nt, npv);
    for k = 1:npv                 % 遍历每个慢度
        pk = p(k);
        for ix = 1:nx             % 遍历每道, 把该道按时移 s 叠到 tp 的第 k 列
            s = round(x(ix) * pk / dt);   % 该道在慢度 pk 下的整数样点时移 s = p*x/dt
            if s >= 0
                % 正时移: tp(tau) += data(tau+s); tau 从 1 到 nt-s 有效
                j2 = nt - s;
                if j2 >= 1
                    tp(1:j2, k) = tp(1:j2, k) + data(s+1:s+j2, ix);
                end
            else
                % 负时移(p 或 x 为负时): tp(tau) += data(tau+s), 边界另一侧对齐
                j1 = 1 - s;
                if j1 <= nt
                    tp(j1:nt, k) = tp(j1:nt, k) + data(j1+s:nt+s, ix);
                end
            end
        end
    end
end


function rec = taup_inverse_trace(tp, dt, xq, p)
% -------------------------------------------------------------------------
% tau-p 反变换(只重建"单个偏移 xq"的一道)
%   数学定义:  rec(t) = Σ_p  tp(tau = t - p*xq,  p)
%   物理意义:  把 tau-p 域里(已带通只剩 Scholte 的)各慢度成分, 按各自斜率
%             p"喷"回到偏移 xq 这一道的时间轴上叠加, 还原该点时域波形。
%   外推:     xq 可取任意值 —— 取孔径外的偏移时, 即用已学到的频散外推该点。
%   输入:  tp [nt×np]; dt; xq 目标偏移(标量); p 慢度数组
%   输出:  rec [nt×1] 该偏移处的重建时域道
% -------------------------------------------------------------------------
    [nt, npv] = size(tp);
    rec = zeros(nt, 1);
    for k = 1:npv
        s = round(xq * p(k) / dt);    % 该慢度成分在 xq 处的时移
        if s >= 0
            j1 = s + 1;
            if j1 <= nt
                rec(j1:nt) = rec(j1:nt) + tp(1:nt-s, k);
            end
        else
            j2 = nt + s;
            if j2 >= 1
                rec(1:j2) = rec(1:j2) + tp(-s+1:nt, k);
            end
        end
    end
end


function [Bx, Bz] = moveout_mute(Bx, Bz, dt, off, v_hi, v_lo, pre_s, post_s, tap_s)
% -------------------------------------------------------------------------
% 沿 Scholte 走时逐道开"梯形+余弦锥化"窗(moveout mute)
%   对第 ix 道(偏移 off(ix)), 保留时间区间:
%       [ off/v_hi - pre_s ,  off/v_lo + post_s ]
%   即把窗口中心沿 t=offset/v 这条走时曲线随偏移移动 → 跟着 Scholte 走。
%   作用: 在正变换前压掉早到体波/晚到边界反射, 净化 tau-p 域。
% -------------------------------------------------------------------------
    [nt, nx] = size(Bx);
    t = (0:nt-1)' * dt;
    for ix = 1:nx
        t1 = off(ix)/v_hi - pre_s;        % 窗起点(用快速度 → 偏早)
        t2 = off(ix)/v_lo + post_s;       % 窗终点(用慢速度 → 偏晚)
        m = trap_window(t, t1, t2, tap_s);% 生成该道的窗
        Bx(:,ix) = Bx(:,ix) .* m;
        Bz(:,ix) = Bz(:,ix) .* m;
    end
end


function m = trap_window(t, t1, t2, tap)
% -------------------------------------------------------------------------
% 梯形窗 + 两侧余弦锥化: [t1,t2] 内为 1, 两侧各 tap 宽度内余弦过渡到 0。
%   余弦锥化(而非硬 0/1)是为了避免乘窗在频域引入振铃(Gibbs)。
% -------------------------------------------------------------------------
    m = zeros(size(t));
    m(t >= t1 & t <= t2) = 1;             % 平顶区
    if tap > 0
        r = (t >= t1 - tap) & (t < t1);   % 左侧上升沿: 0→1
        m(r) = 0.5 * (1 - cos(pi * (t(r) - (t1 - tap)) / tap));
        f = (t > t2) & (t <= t2 + tap);   % 右侧下降沿: 1→0
        m(f) = 0.5 * (1 + cos(pi * (t(f) - t2) / tap));
    end
end


function mask = scholte_mask(p, plo, phi)
% -------------------------------------------------------------------------
% 慢度带通权重(余弦锥化): [plo,phi] 内为 1, 两侧各 10% 带宽余弦过渡到 0。
%   用于在 tau-p 域只保留 Scholte 慢度带、压掉其它波。锥化同样为防振铃。
% -------------------------------------------------------------------------
    bw = phi - plo;          % 带宽
    tw = 0.1 * bw;           % 过渡带宽 = 10% 带宽
    mask = zeros(size(p));
    mask(p >= plo & p <= phi) = 1;
    if tw > 0
        b1 = (p >= plo - tw) & (p < plo);   % 低端过渡
        mask(b1) = 0.5 * (1 - cos(pi * (p(b1) - (plo - tw)) / tw));
        b2 = (p > phi) & (p <= phi + tw);   % 高端过渡
        mask(b2) = 0.5 * (1 + cos(pi * (p(b2) - phi) / tw));
    end
end


function y = bandpass_fft(x, dt, f1, f2)
% -------------------------------------------------------------------------
% 零相位带通滤波(频域实现)
%   做法: 对信号取 FFT, 在 [f1,f2] 内乘 1、外乘 0(两侧余弦锥化), 再 ifft。
%   "零相位": 滤波器是实偶对称的幅度谱(不引入相位移动), 故不改变到时 ——
%             这对极化(看相位关系)很重要。
%   fbin = min(fpos, fs-fpos): 把频率折叠成 0~Nyquist, 让正负频率对称处理。
% -------------------------------------------------------------------------
    x = x(:); n = numel(x);
    X = fft(x); fs = 1/dt;
    k = (0:n-1)'; fpos = k*fs/n; fbin = min(fpos, fs - fpos);  % 物理频率(对称)
    tw = 0.2 * (f2 - f1);     % 过渡带 = 20% 通带宽
    H = zeros(n,1);
    H(fbin >= f1 & fbin <= f2) = 1;
    if tw > 0
        b1 = (fbin >= f1 - tw) & (fbin < f1);
        H(b1) = 0.5 * (1 - cos(pi * (fbin(b1) - (f1 - tw)) / tw));
        b2 = (fbin > f2) & (fbin <= f2 + tw);
        H(b2) = 0.5 * (1 + cos(pi * (fbin(b2) - f2) / tw));
    end
    y = real(ifft(X .* H));   % 取实部(理论上虚部应为数值误差)
end


function y = smooth_box(x, w)
% -------------------------------------------------------------------------
% 盒式滑动平均(等权移动平均, 窗宽 w 个样点)。用于平滑瞬时能量曲线再找峰。
% -------------------------------------------------------------------------
    w = max(1, round(w));
    y = conv(x(:), ones(w,1)/w, 'same');   % 'same' 保持长度不变
end


function P = polarization_2d(vx, vz)
% -------------------------------------------------------------------------
% 2D 质点运动极化分析(协方差矩阵特征分解 + 旋转方向)
%   原理: 把窗内每个时刻的 (Vx,Vz) 看作平面上一团点, 它们的 2×2 协方差矩阵
%         C 的特征向量给出椭圆主轴方向, 特征值给出沿主轴的方差(=半轴长平方)。
%   输出结构体 P:
%     .rectilinearity = 1 - λ2/λ1   直线度: λ1≈λ2(圆)→0; λ2≪λ1(直线)→1
%     .ellipticity    = sqrt(λ2/λ1) 椭率: 短轴/长轴
%     .angle_deg      = 长轴在 (Vx,Vz) 平面的倾角(deg)
%     .rotation       = 质点绕行方向(+1 逆时针 CCW / -1 顺时针 CW), 由有向面积定
%     .lambda/.v1/.cov 备查的特征值/主特征向量/协方差矩阵
%   物理判据: 体波(P/S)质点运动近直线 → RL≈1; Scholte/Rayleigh 为椭圆且有
%             固定绕行方向(进/逆进) → RL<1 且 rotation 一致。
% -------------------------------------------------------------------------
    vx = vx(:); vz = vz(:);
    % 退化保护: 样点太少或某分量恒为 0, 返回中性结果, 避免 eig 出错
    if numel(vx) < 2 || all(vx == 0) || all(vz == 0)
        P = struct('rectilinearity',0,'ellipticity',0,'angle_deg',0, ...
                   'rotation',0,'lambda',[0;0],'v1',[1;0],'cov',eye(2));
        return;
    end
    u = vx - mean(vx);    % 去均值(极化看的是相对运动, 不是绝对偏置)
    w = vz - mean(vz);
    % 2×2 协方差矩阵 C = (1/N) * [Σu²  Σuw; Σwu  Σw²]
    C = [sum(u.*u), sum(u.*w); sum(w.*u), sum(w.*w)] / numel(u);
    [V, D] = eig(C);              % 特征分解(C 对称半正定, 特征值非负)
    ev = diag(D);
    [ev, idx] = sort(ev, 'descend');   % 特征值降序: ev(1)=λ1(大)、ev(2)=λ2(小)
    V = V(:, idx);
    lambda1 = ev(1); lambda2 = ev(2); v1 = V(:,1);   % v1 = 长轴方向(主特征向量)
    if lambda1 > 0
        P.rectilinearity = 1 - lambda2/lambda1;   % 0=圆, 1=直线
        P.ellipticity    = sqrt(lambda2/lambda1); % 短轴/长轴
    else
        P.rectilinearity = 0; P.ellipticity = 0;
    end
    P.angle_deg = atan2d(v1(2), v1(1));   % 长轴倾角: 相对 +Vx 轴, 范围 (-180,180]
    % 旋转方向 = 质点轨迹的"有向面积"符号(鞋带公式 / 格林定理):
    %   area = Σ ( u_k·w_{k+1} - w_k·u_{k+1} )
    %   >0: 在 (Vx,Vz) 平面内逆时针(CCW); <0: 顺时针(CW)。这是进/逆进的判据。
    area = sum(u(1:end-1).*w(2:end) - w(1:end-1).*u(2:end));
    P.rotation = sign(area);
    P.lambda = ev; P.v1 = v1; P.cov = C;
end


function plot_polarization_3d(vx, vz, t, title_str, save_path, P)
% -------------------------------------------------------------------------
% 画 3D 极化轨迹: 横轴时间, 纵轴 Vx, 竖轴 Vz; 蓝线为质点轨迹, 黑虚线为长轴方向。
%   黑虚线长度按 sqrt(λ1) 标定, 直观显示主轴朝向与椭圆"胖瘦"。
% -------------------------------------------------------------------------
    fig = figure('Visible','off','Position',[100 100 900 700]);
    ax = axes(fig);
    plot3(ax, t, vx, vz, 'b-', 'LineWidth', 0.8); hold on;   % 质点运动轨迹
    L = 1.6 * sqrt(max(P.lambda(1), 0));                     % 主轴半长(放大 1.6 便于看)
    tc = mean(t); cx = mean(vx); cz = mean(vz);              % 轨迹中心
    plot3(ax, [tc tc], [cx - L*P.v1(1), cx + L*P.v1(1)], ... % 沿 v1 画主轴线
                       [cz - L*P.v1(2), cz + L*P.v1(2)], 'k--', 'LineWidth', 2);
    xlabel(ax,'Time (ms)','FontSize',12);
    ylabel(ax,'Vx (normalized)','FontSize',12);
    zlabel(ax,'Vz (normalized)','FontSize',12);
    title(ax, sprintf('%s\nRL=%.3f  Ellip=%.3f  Angle=%.1f deg  Rot=%s', ...
          title_str, P.rectilinearity, P.ellipticity, P.angle_deg, rot_str(P.rotation)), ...
          'FontSize',11);
    grid on; view(ax, 45, 30);    % 设置 3D 视角
    saveas(fig, save_path); close(fig);
end


function s = rot_str(r)
% 把旋转方向符号(+1/-1/0)转成可读字符串
    if r > 0,     s = 'CCW';   % 逆时针
    elseif r < 0, s = 'CW';    % 顺时针
    else,         s = '-';     % 未定义(退化)
    end
end


function out = ternary(cond, a, b)
% 简易三目运算: cond 为真返回 a, 否则返回 b(MATLAB 无内置三目, 故自定义)
    if cond, out = a; else, out = b; end
end
