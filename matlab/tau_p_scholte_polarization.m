%% Scholte波提取与极化分析 (修正版)
%  对 receivers_vx/vz.bin 做 tau-p 变换, 提取 Scholte 波, 在 7 个 OBS 做极化
%
%  本版相对原版的关键修改:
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
%  数据格式: 2998道, 80000时间步, float32, column-major [trace,time]
%    dt=0.0005s, dx=10m, 第0道在15060m(声源@10000m + 偏移5060m)

clear; clc; close all;

%% ======================== 用户参数 ========================

% 文件路径
vx_file = 'receivers_vx(2).bin';
vz_file = 'receivers_vz(2).bin';

% 数据参数
num_traces = 2998;
nt_full    = 80000;
dt_full    = 0.0005;   % s
dx         = 10;       % m
start_m    = 15060;    % 第一道绝对位置(m) = 声源10000 + 偏移5060
src_x      = 10000;    % 声源绝对位置(m)  [新增]

% 7个目标OBS绝对位置(m)
target_distances = [15060, 20060, 25100, 29980, 35040, 40140, 45030];

% 降采样
dec   = 4;             % 时间降采样
dec_x = 1;             % 空间降采样(1=不抽; 增大可加速正变换, 但慢/高频Scholte可能空间假频)

% 慢度网格 (s/m)
pmin = 0;              % 只取正慢度(沿+x远离声源传播); 沿-x的边界反射落在负p,被自动压掉
pmax = 0.0015;
np_slowness = 300;

% Scholte慢度带 [s/m]
% 由远点(40140/45030)干净到时实测: Scholte ≈ 1400 m/s(35030/25s, 30140/22s)。
% 故把带卡在 ~1282-1481 m/s, 中心~1380, 同时避开1500水中波。
% 重跑(mute已开)后看tau_p_panels.png里τ≈0附近聚焦的那团真Scholte, 再微调此带。
scholte_p_lo = 0.000675;   % v ≈ 1481 m/s (快端, 已避开1500水中波)
scholte_p_hi = 0.000780;   % v ≈ 1282 m/s (慢端)
v_hi = 1 / scholte_p_lo;   % 1500 m/s (Scholte带快端)
v_lo = 1 / scholte_p_hi;   % 1111 m/s (Scholte带慢端)

% 带通滤波 (Hz)
bp_f1 = 5;
bp_f2 = 60;

% 孔径限制: 只用绝对位置<=x_clean_max的道做正变换  [新增]
%   照 original_space_time.png 里边界能量开始侵入的位置来调这个值
x_clean_max = 38000;   % m

% 时间截断 (s): 需足够长以容纳远点(外推)的慢Scholte(~31s)  [改]
t_cut_s = 35;

% 走时窗外的能量抑制: 因 t_cut 延长到35s 会把边界能量带回, 这里必须开启,
%   它按每道偏移沿 Scholte 走时开窗, 切掉窗外的早到体波/晚到边界反射  [改: false→true]
use_moveout_mute = true;
mm_pre_s   = 1.0;      % Scholte走时窗前缘余量(s)
mm_post_s  = 2.5;      % 后缘余量(s)
mm_taper_s = 0.6;      % 边缘余弦锥化(s)

% 极化时窗半宽 (ms)
pol_halfwin_ms = 400;

% 输出目录
outdir = 'scholte_out_fixed';

%% ======================== 创建输出目录 ========================
if ~exist(outdir, 'dir')
    mkdir(outdir);
end

%% ======================== 1. 读取数据 ========================
fprintf('========================================\n');
fprintf('Step 1: 读取 receivers_vx/vz.bin\n');
fprintf('========================================\n');

all_offsets = start_m + (0:num_traces-1) * dx;   % 各道绝对位置(m)
fprintf('  接收器数: %d, 时间步: %d\n', num_traces, nt_full);
fprintf('  dt=%.4fs, dx=%dm\n', dt_full, dx);
fprintf('  绝对位置范围: %.0fm ~ %.0fm\n', all_offsets(1), all_offsets(end));
fprintf('  声源@%.0fm, 偏移范围 +%.0fm ~ +%.0fm\n', ...
        src_x, all_offsets(1)-src_x, all_offsets(end)-src_x);

% 读取Vx (column-major [trace, time]) → 转置为 [time, trace]
fid = fopen(vx_file, 'rb');
if fid < 0, error('打不开文件: %s', vx_file); end
Bx = fread(fid, [num_traces, nt_full], 'float32');
fclose(fid);
Bx = Bx';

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

if dec > 1
    Bx = Bx(1:dec:end, :);
    Bz = Bz(1:dec:end, :);
    dt = dt_full * dec;
else
    dt = dt_full;
end
% 注: 简单抽点未做抗混叠, 但源为40Hz Ricker, 能量远低于抽样后Nyquist(%.0fHz), 影响可忽略
tn = size(Bx, 1);
fprintf('  降采样后: %d步, dt=%.4fs (Nyquist=%.0fHz)\n', tn, dt, 0.5/dt);

if ~isempty(t_cut_s)
    icut = round(t_cut_s / dt);
    if icut < tn
        w = min(round(0.5 / dt), icut - 1);
        taper = ones(tn, 1);
        if w > 0
            taper(icut-w+1:icut) = 0.5 * (1 + cos(pi * (1:w)' / w));
        end
        taper(icut+1:end) = 0;
        Bx = Bx .* taper;
        Bz = Bz .* taper;
        tn = icut;
        Bx = Bx(1:tn, :);
        Bz = Bz(1:tn, :);
    end
end
fprintf('  截断后: %d步, 时长=%.2fs\n', tn, tn*dt);

%% ======================== 2.5 绘制原始记录 ========================
x_axis = all_offsets;
t_axis = (0:tn-1)' * dt;

figure('Position', [100 100 1200 600]);
subplot(1,2,1);
imagesc(x_axis, t_axis, Bx); set(gca,'YDir','normal');
xlabel('Space/m','FontSize',15,'FontName','Times New Roman');
ylabel('Time/s','FontSize',15,'FontName','Times New Roman');
title('Vx (Original)','FontSize',18,'FontName','Times New Roman');
set(gca,'FontSize',15,'FontWeight','bold','FontName','Times New Roman'); colorbar;
hold on; xline(x_clean_max,'g-','clean aperture','LineWidth',2);  % 标出孔径上限

subplot(1,2,2);
imagesc(x_axis, t_axis, Bz); set(gca,'YDir','normal');
xlabel('Space/m','FontSize',15,'FontName','Times New Roman');
ylabel('Time/s','FontSize',15,'FontName','Times New Roman');
title('Vz (Original)','FontSize',18,'FontName','Times New Roman');
set(gca,'FontSize',15,'FontWeight','bold','FontName','Times New Roman'); colorbar;
hold on; xline(x_clean_max,'g-','clean aperture','LineWidth',2);

saveas(gcf, fullfile(outdir, 'original_space_time.png'));
fprintf('  已保存原始记录图(含孔径上限标记)\n');

%% ======================== 3. tau-p正变换(仅干净孔径) ========================
fprintf('\n========================================\n');
fprintf('Step 3: tau-p正变换 (孔径限制 + 偏移坐标)\n');
fprintf('========================================\n');

ix_all    = 1:dec_x:num_traces;
x_abs_all = start_m + (ix_all - 1) * dx;        % 绝对位置
keep      = x_abs_all <= x_clean_max;           % 只保留干净道
ix_used   = ix_all(keep);
x_used    = (start_m + (ix_used - 1) * dx) - src_x;   % [关键] 偏移坐标(相对声源)
nx_used   = numel(ix_used);

fprintf('  参与变换的道数: %d (dec_x=%d)\n', nx_used, dec_x);
fprintf('  绝对位置: %.0fm ~ %.0fm\n', x_abs_all(find(keep,1,'first')), x_abs_all(find(keep,1,'last')));
fprintf('  对应偏移: +%.0fm ~ +%.0fm\n', x_used(1), x_used(end));

p   = linspace(pmin, pmax, np_slowness);
tau = (0:tn-1)' * dt;

% 取出参与变换的道
Bxu = Bx(:, ix_used);
Bzu = Bz(:, ix_used);

% 可选: 沿Scholte走时开窗, 抑制窗外(早到体波/晚到边界反射)能量
if use_moveout_mute
    fprintf('  应用走时窗mute: [off/%.0f-%.1fs, off/%.0f+%.1fs]\n', v_hi, mm_pre_s, v_lo, mm_post_s);
    [Bxu, Bzu] = moveout_mute(Bxu, Bzu, dt, x_used, v_hi, v_lo, mm_pre_s, mm_post_s, mm_taper_s);
end

fprintf('  Vx tau-p正变换...\n');
tpVx = taup_forward(Bxu, dt, x_used, p);
fprintf('  Vz tau-p正变换...\n');
tpVz = taup_forward(Bzu, dt, x_used, p);
fprintf('  tau-p域大小: [%d, %d]\n', size(tpVx,1), size(tpVx,2));

%% ======================== 4. 绘制p-tau图 ========================
fprintf('\n========================================\n');
fprintf('Step 4: 绘制p-tau图\n');
fprintf('========================================\n');

figure('Position', [100 100 1400 500]);
vref = [3264, 1836, 1500]; vname = {'P 3264','Vs 1836','Water 1500'};

for c = 1:2
    if c == 1, tp = tpVx; title_str = 'Vx'; else, tp = tpVz; title_str = 'Vz'; end
    subplot(1,2,c);
    M = abs(tp);
    cmax = prctile(M(:), 99.5); if cmax == 0, cmax = 1; end
    imagesc(p*1000, tau, M); set(gca,'YDir','normal');
    colormap(hot); caxis([0, cmax]); colorbar;
    xlabel('Slowness p (ms/m)','FontSize',12);
    ylabel('Tau (s)','FontSize',12);
    title(sprintf('|tau-p|  %s', title_str),'FontSize',14);
    hold on;
    for iv = 1:numel(vref)
        pv = 1000 / vref(iv);
        if pv >= pmin*1000 && pv <= pmax*1000
            xline(pv,'--c',vname{iv},'LineWidth',1,'LabelVerticalAlignment','bottom');
        end
    end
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

mask   = scholte_mask(p, scholte_p_lo, scholte_p_hi);
tpVx_m = tpVx .* mask;
tpVz_m = tpVz .* mask;

obs_offset = target_distances - src_x;   % 各目标点相对声源的偏移(=反变换坐标)
summary = zeros(numel(target_distances), 4);  % [RL, Ellip, Angle, Rotation]
labels  = strings(numel(target_distances),1);

for id = 1:numel(target_distances)
    abs_pos = target_distances(id);
    off     = obs_offset(id);
    xq      = off;                              % [关键] 偏移坐标, 与正变换一致
    is_extrap = abs_pos > x_clean_max;          % 是否在孔径外(外推)
    labels(id) = ternary(is_extrap, "extrap", "interp");

    fprintf('\n  OBS %dm (+%dm, %s)...\n', abs_pos, off, labels(id));

    % 反变换重建单道(孔径外即沿Scholte慢度外推)
    recVx = taup_inverse_trace(tpVx_m, dt, xq, p);
    recVz = taup_inverse_trace(tpVz_m, dt, xq, p);

    % 带通
    recVx = bandpass_fft(recVx, dt, bp_f1, bp_f2);
    recVz = bandpass_fft(recVz, dt, bp_f1, bp_f2);

    % 在Scholte理论走时窗内找能量峰(防止抓到反演/边界假象)
    en  = smooth_box(recVx.^2 + recVz.^2, round(0.02/dt));
    tw1 = max(1,  floor((off / v_hi - 1.0) / dt));
    tw2 = min(tn, ceil ((off / v_lo + 2.0) / dt));
    [~, rel] = max(en(tw1:tw2));
    ipk = tw1 + rel - 1;

    % 极化窗
    hw = round(pol_halfwin_ms / 1000 / dt);
    i1 = max(1, ipk - hw);
    i2 = min(tn, ipk + hw);
    wvx = recVx(i1:i2);
    wvz = recVz(i1:i2);
    tw  = (0:numel(wvx)-1)' * dt * 1000;   % ms

    % 归一化
    g = max(max(abs(wvx)), max(abs(wvz)));
    if g > 0, wvx = wvx/g; wvz = wvz/g; end

    % 极化分析
    P = polarization_2d(wvx, wvz);

    % 3D极化图
    plot_polarization_3d(wvx, wvz, tw, sprintf('OBS %dm (%s)', abs_pos, labels(id)), ...
                         fullfile(outdir, sprintf('scholte_pol_%dm.png', abs_pos)), P);

    summary(id,:) = [P.rectilinearity, P.ellipticity, P.angle_deg, P.rotation];
    fprintf('    RL=%.3f  Ellip=%.3f  Angle=%.1fdeg  Rot=%s  Peak@%.2fs\n', ...
            P.rectilinearity, P.ellipticity, P.angle_deg, rot_str(P.rotation), (ipk-1)*dt);

    % 波形图
    figure('Visible','off');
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

function tp = taup_forward(data, dt, x, p)
% 线性Radon正变换  tp(tau,p) = Σ_x data(tau + p*x, x)
    [nt, nx] = size(data);
    npv = numel(p);
    tp = zeros(nt, npv);
    for k = 1:npv
        pk = p(k);
        for ix = 1:nx
            s = round(x(ix) * pk / dt);
            if s >= 0
                j2 = nt - s;
                if j2 >= 1
                    tp(1:j2, k) = tp(1:j2, k) + data(s+1:s+j2, ix);
                end
            else
                j1 = 1 - s;
                if j1 <= nt
                    tp(j1:nt, k) = tp(j1:nt, k) + data(j1+s:nt+s, ix);
                end
            end
        end
    end
end


function rec = taup_inverse_trace(tp, dt, xq, p)
% 反变换重建单道  rec(t) = Σ_p tp(t - p*xq, p)
% xq在孔径外时即沿各慢度成分外推
    [nt, npv] = size(tp);
    rec = zeros(nt, 1);
    for k = 1:npv
        s = round(xq * p(k) / dt);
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
% 沿Scholte走时开梯形窗(余弦锥化), 保留 [off/v_hi - pre, off/v_lo + post]
    [nt, nx] = size(Bx);
    t = (0:nt-1)' * dt;
    for ix = 1:nx
        t1 = off(ix)/v_hi - pre_s;
        t2 = off(ix)/v_lo + post_s;
        m = trap_window(t, t1, t2, tap_s);
        Bx(:,ix) = Bx(:,ix) .* m;
        Bz(:,ix) = Bz(:,ix) .* m;
    end
end


function m = trap_window(t, t1, t2, tap)
% 梯形+余弦锥化窗
    m = zeros(size(t));
    m(t >= t1 & t <= t2) = 1;
    if tap > 0
        r = (t >= t1 - tap) & (t < t1);
        m(r) = 0.5 * (1 - cos(pi * (t(r) - (t1 - tap)) / tap));
        f = (t > t2) & (t <= t2 + tap);
        m(f) = 0.5 * (1 + cos(pi * (t(f) - t2) / tap));
    end
end


function mask = scholte_mask(p, plo, phi)
% 慢度带通(余弦锥化)
    bw = phi - plo;
    tw = 0.1 * bw;
    mask = zeros(size(p));
    mask(p >= plo & p <= phi) = 1;
    if tw > 0
        b1 = (p >= plo - tw) & (p < plo);
        mask(b1) = 0.5 * (1 - cos(pi * (p(b1) - (plo - tw)) / tw));
        b2 = (p > phi) & (p <= phi + tw);
        mask(b2) = 0.5 * (1 + cos(pi * (p(b2) - phi) / tw));
    end
end


function y = bandpass_fft(x, dt, f1, f2)
% 零相位带通(FFT域)
    x = x(:); n = numel(x);
    X = fft(x); fs = 1/dt;
    k = (0:n-1)'; fpos = k*fs/n; fbin = min(fpos, fs - fpos);
    tw = 0.2 * (f2 - f1);
    H = zeros(n,1);
    H(fbin >= f1 & fbin <= f2) = 1;
    if tw > 0
        b1 = (fbin >= f1 - tw) & (fbin < f1);
        H(b1) = 0.5 * (1 - cos(pi * (fbin(b1) - (f1 - tw)) / tw));
        b2 = (fbin > f2) & (fbin <= f2 + tw);
        H(b2) = 0.5 * (1 + cos(pi * (fbin(b2) - f2) / tw));
    end
    y = real(ifft(X .* H));
end


function y = smooth_box(x, w)
% 盒式滑动平均
    w = max(1, round(w));
    y = conv(x(:), ones(w,1)/w, 'same');
end


function P = polarization_2d(vx, vz)
% 2D极化分析(协方差特征分解 + 旋转方向)
    vx = vx(:); vz = vz(:);
    if numel(vx) < 2 || all(vx == 0) || all(vz == 0)
        P = struct('rectilinearity',0,'ellipticity',0,'angle_deg',0, ...
                   'rotation',0,'lambda',[0;0],'v1',[1;0],'cov',eye(2));
        return;
    end
    u = vx - mean(vx);
    w = vz - mean(vz);
    C = [sum(u.*u), sum(u.*w); sum(w.*u), sum(w.*w)] / numel(u);
    [V, D] = eig(C);
    ev = diag(D);
    [ev, idx] = sort(ev, 'descend');
    V = V(:, idx);
    lambda1 = ev(1); lambda2 = ev(2); v1 = V(:,1);
    if lambda1 > 0
        P.rectilinearity = 1 - lambda2/lambda1;   % 0=圆, 1=直线
        P.ellipticity    = sqrt(lambda2/lambda1); % 短轴/长轴
    else
        P.rectilinearity = 0; P.ellipticity = 0;
    end
    P.angle_deg = atan2d(v1(2), v1(1));
    % 旋转方向: 质点运动有向面积 Σ(u_k * w_{k+1} - w_k * u_{k+1})
    area = sum(u(1:end-1).*w(2:end) - w(1:end-1).*u(2:end));
    P.rotation = sign(area);   % +1: (Vx,Vz)平面逆时针(CCW); -1: 顺时针(CW)
    P.lambda = ev; P.v1 = v1; P.cov = C;
end


function plot_polarization_3d(vx, vz, t, title_str, save_path, P)
% 3D极化轨迹图: 时间为横轴, 质点(Vx,Vz)绕"时间轴"螺旋前进, 螺旋的横截面即极化椭圆
    fig = figure('Visible','off','Position',[100 100 900 700]);
    ax = axes(fig);
    plot3(ax, t, vx, vz, 'b-', 'LineWidth', 0.8); hold on;

    tc = mean(t); cx = mean(vx); cz = mean(vz);

    % [改] 黑色参考轴改为"平行于时间轴": 沿 Time 方向穿过椭圆中心 (cx,cz) 的螺旋中心轴。
    %      原版把它画在 X=tc 的 Vx-Vz 平面内 (与时间垂直), 像一根横插的棍子;
    %      改成与时间平行后, 蓝色轨迹就像绕这根轴缠绕的弹簧, 每一圈横截面更像椭圆。
    plot3(ax, [t(1) t(end)], [cx cx], [cz cz], 'k--', 'LineWidth', 2);

    % 极化主轴方向(特征向量)仍以洋红线标在中点处的 Vx-Vz 平面内, 不丢失极化方向信息
    L = 1.6 * sqrt(max(P.lambda(1), 0));
    plot3(ax, [tc tc], [cx - L*P.v1(1), cx + L*P.v1(1)], ...
                       [cz - L*P.v1(2), cz + L*P.v1(2)], 'm-', 'LineWidth', 1.5);

    xlabel(ax,'Time (ms)','FontSize',12);
    ylabel(ax,'Vx (normalized)','FontSize',12);
    zlabel(ax,'Vz (normalized)','FontSize',12);
    title(ax, sprintf('%s\nRL=%.3f  Ellip=%.3f  Angle=%.1f deg  Rot=%s', ...
          title_str, P.rectilinearity, P.ellipticity, P.angle_deg, rot_str(P.rotation)), ...
          'FontSize',11);
    grid on;

    % [改] 让 Vx 与 Vz 等比例显示, 椭圆才不会被纵横拉伸成"假椭圆";
    %      时间轴单独取较长的比例, 使弹簧沿时间方向自然展开。
    tspan = max(t(end) - t(1), eps);
    daspect(ax, [tspan/3, 1, 1]);

    view(ax, 45, 20);
    legend(ax, {'Particle motion','Helix axis (\parallel Time)','Major axis (Vx-Vz)'}, ...
           'Location','best','FontSize',8);
    saveas(fig, save_path); close(fig);
end


function s = rot_str(r)
    if r > 0,     s = 'CCW';
    elseif r < 0, s = 'CW';
    else,         s = '-';
    end
end


function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end