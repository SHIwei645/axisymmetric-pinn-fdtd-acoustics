%% =======================================================================
%  scholte_polarization.m
%  端到端: 密集线 Vx/Vz 二进制 -> tau-p 正变换 -> 在慢度域只留 Scholte 带
%          -> tau-p 反变换(只重建 7 个 OBS 道) -> 带通 -> 三维极化
%
%  依赖: 同文件夹下需有 polarization_3d.m
%
%  【两步走 / 必读】
%   第1次运行: 把下面 scholte_p_lo / scholte_p_hi 留空([]).
%              脚本会载入数据、做 tau-p 正变换(较慢,会自动缓存)、弹出
%              |tau-p| 图。你在图上找到 Scholte 那条能量带(它在水速
%              1500 m/s 参考线的"右边",即慢度 p 更大/速度更低一侧),
%              读出它的 p 下界和上界。
%   第2次运行: 把读到的两个值填进 scholte_p_lo / scholte_p_hi, 再跑一次.
%              这次会直接用缓存的正变换结果(很快),完成 mute->反变换->
%              带通->极化,并保存每个 OBS 的极化图.
%% =======================================================================
clear; clc; close all;

%% ----------------------- 用户参数 (按需修改) -----------------------
fileVx = 'Vxk_line.bin';      % X 分量密集线 (来自 FDTD)
fileVz = 'Vzk_line.bin';      % Z 分量密集线
nx_full = 5995;               % 道数  (见 receiver_line_info.txt: num_traces)
nt_full = 80000;              % 时间样点 (nt)
dt_full = 0.0005;             % 时间采样 (s)
dx      = 5;                  % 道间距 (m)

% 7 个实际 OBS 的偏移距(m). 密集线第一道 = 第一个 OBS(5060m).
distances = [5060 10060 15100 19980 25040 30140 35030];

% --- 时间抽samples(降采样)以让 tau-p 跑得动 ---
% 震源 40 Hz, 在 dt=0.5ms(fs=2000Hz)下被严重过采样, 取 dec=4
% (-> fs=500Hz, Nyquist 250Hz) 安全且快约 4 倍. 要全分辨率设 dec=1.
dec = 4;

% --- 空间抽道(仅用于"正变换求和", 不影响 OBS 重建) ---
% 用每 dec_x 道做斜叠加, 慢度谱基本不变但更快. 要用满道设 dec_x=1.
dec_x = 2;

% --- 慢度网格 (s/m) ---  覆盖快 P(小 p) 到慢 Scholte(大 p)
pmin = 0;
pmax = 0.0015;                % 速度低至 ~667 m/s
np   = 300;

% --- Scholte 慢度带 [s/m] ---  第1次留空, 看图后再填
scholte_p_lo = [];            % 例: 0.00070
scholte_p_hi = [];            % 例: 0.00085

% --- 极化前带通 (Hz) ---  Scholte 为低频, 按震源主频调
bp_f1 = 5;
bp_f2 = 60;

% --- 极化时窗: 以 Scholte 到时为中心的半窗宽 (ms) ---
pol_halfwin_ms = 400;

% --- 输出 ---
outdir = 'scholte_out';       % 图件输出文件夹
cacheFile = 'taup_forward_cache.mat';
%% -------------------------------------------------------------------

if ~exist(outdir,'dir'); mkdir(outdir); end

% 派生量
dt = dt_full*dec;
obs_off = distances - distances(1);          % 各 OBS 相对密集线首道的偏移(m)
p  = linspace(pmin, pmax, np);
sig = [nx_full nt_full dt_full dx dec dec_x pmin pmax np];   % 缓存签名

% ---------------- 正变换 (载入 + 计算, 带缓存) ----------------
needCompute = true;
if exist(cacheFile,'file')
    S = load(cacheFile);
    if isfield(S,'sig') && numel(S.sig)==numel(sig) && all(S.sig==sig)
        tpVx = S.tpVx;  tpVz = S.tpVz;  tau = S.tau;
        needCompute = false;
        fprintf('已载入缓存的 tau-p 正变换结果 (%s).\n', cacheFile);
    end
end

if needCompute
    ix_used = 1:dec_x:nx_full;                % 参与正变换的道
    x_used  = (ix_used-1)*dx;                 % 这些道的偏移(相对首道,m)

    % --- Vx: 载入(单精度省内存) -> 降采样 -> 正变换 ---
    fprintf('载入 %s ...\n', fileVx);
    fid = fopen(fileVx,'rb');
    assert(fid>0, '打不开 %s', fileVx);
    Bx = fread(fid, [nx_full, nt_full], 'float=>single');  % [道, 时间]
    fclose(fid);
    Bx = Bx.';                                % -> [时间, 道]
    if dec>1, Bx = Bx(1:dec:end, :); end
    Bx = Bx(:, ix_used);
    nt = size(Bx,1);
    fprintf('Vx 正变换 (nt=%d, 道=%d, np=%d) ...\n', nt, numel(ix_used), np);
    tpVx = taup_forward(Bx, dt, x_used, p);
    clear Bx;

    % --- Vz ---
    fprintf('载入 %s ...\n', fileVz);
    fid = fopen(fileVz,'rb');
    assert(fid>0, '打不开 %s', fileVz);
    Bz = fread(fid, [nx_full, nt_full], 'float=>single');
    fclose(fid);
    Bz = Bz.';
    if dec>1, Bz = Bz(1:dec:end, :); end
    Bz = Bz(:, ix_used);
    fprintf('Vz 正变换 ...\n');
    tpVz = taup_forward(Bz, dt, x_used, p);
    clear Bz;

    nt = size(tpVx,1);
    tau = (0:nt-1)'*dt;
    save(cacheFile, 'tpVx','tpVz','tau','sig','-v7.3');
    fprintf('已保存缓存: %s\n', cacheFile);
end
nt = numel(tau);

% ---------------- 画 p-tau 图 (用于挑 Scholte 带) ----------------
vref = [3264 1836 1500];  vname = {'P 3264','Vs 1836','水 1500'};
figure('Name','tau-p (|amp|)','Color','w','Position',[80 80 1100 460]);
for c = 1:2
    if c==1, M = abs(tpVx); ttl='Vx'; else, M = abs(tpVz); ttl='Vz'; end
    subplot(1,2,c);
    imagesc(p, tau, M); axis xy;            % axis xy: tau 向上
    cmax = prctile(M(:), 99.5); if cmax<=0, cmax=max(M(:))+eps; end
    caxis([0 cmax]); colormap(hot); colorbar;
    xlabel('Slowness p (s/m)'); ylabel('\tau (s)');
    title(sprintf('|tau-p|  %s', ttl));
    hold on;
    for v = 1:numel(vref)
        pv = 1/vref(v);
        if pv>=pmin && pv<=pmax
            plot([pv pv], [tau(1) tau(end)], 'c--', 'LineWidth',1);
            text(pv, tau(round(0.05*nt)), [' ' vname{v}], 'Color','c', ...
                 'FontSize',9, 'Rotation',90, 'VerticalAlignment','bottom');
        end
    end
    hold off;
end
sgtitle('Scholte 在 "水 1500" 线右侧(p 更大/速度更低)处的相干能量带','FontSize',11);
saveas(gcf, fullfile(outdir,'tau_p_panels.png'));

% ---------------- 没填 Scholte 带就停在这里 ----------------
if isempty(scholte_p_lo) || isempty(scholte_p_hi)
    fprintf(['\n[第1步完成] 已弹出并保存 p-tau 图: %s\n', ...
        '请在图上读出 Scholte 能量带的慢度上下界, 填到脚本顶部的\n', ...
        '  scholte_p_lo / scholte_p_hi  然后重新运行(会用缓存,很快).\n'], ...
        fullfile(outdir,'tau_p_panels.png'));
    return;
end
fprintf('\n[第2步] 使用 Scholte 带 p = [%.6f, %.6f] s/m (v≈%.0f..%.0f m/s)\n', ...
    scholte_p_lo, scholte_p_hi, 1/scholte_p_hi, 1/scholte_p_lo);

% ---------------- 在慢度域 mute(带余弦锥化) ----------------
mask = scholte_mask(p, scholte_p_lo, scholte_p_hi);   % 1 x np, 0..1
tpVx_m = bsxfun(@times, tpVx, mask);
tpVz_m = bsxfun(@times, tpVz, mask);

% ---------------- 逐 OBS: 反变换(单道) -> 带通 -> 加窗 -> 极化 ----------------
summary = zeros(numel(distances), 3);   % [RL  ellip  angle]
for id = 1:numel(distances)
    xq = obs_off(id);

    % 只重建这一个 OBS 道的 Scholte 波形
    recVx = taup_inverse_trace(tpVx_m, dt, xq, p);
    recVz = taup_inverse_trace(tpVz_m, dt, xq, p);

    % 带通(零相位 FFT)
    recVx = bandpass_fft(recVx, dt, bp_f1, bp_f2);
    recVz = bandpass_fft(recVz, dt, bp_f1, bp_f2);

    % 以能量峰(=Scholte 到时)为中心取窗
    en = recVx.^2 + recVz.^2;
    en = smooth_box(en, round(0.02/dt));            % ~20ms 平滑
    [~, ipk] = max(en);
    hw = round(pol_halfwin_ms/1000/dt);
    i1 = max(1, ipk-hw);  i2 = min(nt, ipk+hw);
    wvx = recVx(i1:i2);   wvz = recVz(i1:i2);
    tw  = (0:(i2-i1))'*dt*1000;                      % ms

    % 联合归一化(保持 H/V 椭圆形状), 仅为出图美观
    g = max([max(abs(wvx)), max(abs(wvz)), eps]);
    wvx = wvx/g;  wvz = wvz/g;

    % 三维极化(调用你已有的函数)
    figure('Name', sprintf('Scholte 极化 %dm', distances(id)), 'Color','w');
    P = polarization_3d(wvx, wvz, tw, ...
            'XLabel','Vx (Scholte, 归一)', ...
            'ZLabel','Vz (Scholte, 归一)', ...
            'TLabel','时间 (ms)', ...
            'NTicks',4, 'Sci',false, 'View',[-37.5 16], ...
            'ShowAxis','fit', 'Integrate',false);
    title(sprintf('OBS %d m   RL=%.3f  ellip=%.3f  ang=%.1f^\\circ', ...
        distances(id), P.rectilinearity, P.ellipticity, P.angle_deg), ...
        'FontName','Microsoft YaHei');
    saveas(gcf, fullfile(outdir, sprintf('scholte_pol_%dm.png', distances(id))));

    summary(id,:) = [P.rectilinearity, P.ellipticity, P.angle_deg];
    fprintf('  OBS %5dm : RL=%.3f  ellip=%.3f  angle=%.1f deg  (峰@%.2fs)\n', ...
        distances(id), summary(id,1), summary(id,2), summary(id,3), (ipk-1)*dt);
end

% ---------------- 汇总 ----------------
fprintf('\n===== 各 OBS Scholte 极化参数汇总 =====\n');
fprintf('  偏移(m)   直线度RL   椭圆度    极化角(deg)\n');
for id = 1:numel(distances)
    fprintf('  %6d    %.3f     %.3f     %7.1f\n', ...
        distances(id), summary(id,1), summary(id,2), summary(id,3));
end
fprintf('图件已保存到文件夹: %s\n', outdir);
disp('===== 全部完成 =====');


%% ======================= 局部函数 (需 MATLAB R2016b+) =======================

function tp = taup_forward(data, dt, x, p)
% 线性 Radon / 斜叠加正变换.  data:[nt x nx], x:1xnx, p:1xnp
% tp(tau,p) = sum_x data(tau + p*x, x)
    [nt, nx] = size(data);
    npv = numel(p);
    tp = zeros(nt, npv);
    step = max(1, round(npv/10));
    for k = 1:npv
        if mod(k,step)==0, fprintf('   forward %3.0f%%\n', 100*k/npv); end
        pk = p(k);
        for ix = 1:nx
            s = round(x(ix)*pk/dt);
            if s >= 0
                j2 = nt - s;
                if j2 >= 1
                    tp(1:j2, k) = tp(1:j2, k) + data((1:j2)+s, ix);
                end
            else
                j1 = 1 - s;                 % s<0
                if j1 <= nt
                    tp(j1:nt, k) = tp(j1:nt, k) + data((j1:nt)+s, ix);
                end
            end
        end
    end
end

function rec = taup_inverse_trace(tp, dt, xq, p)
% 反变换(伴随), 只重建偏移 xq 处的单道.
% rec(t) = sum_p tp(t - p*xq, p)
    [nt, npv] = size(tp);
    rec = zeros(nt,1);
    for k = 1:npv
        s = round(xq*p(k)/dt);
        if s >= 0
            j1 = s+1;
            if j1 <= nt
                rec(j1:nt) = rec(j1:nt) + tp((j1:nt)-s, k);
            end
        else
            j2 = nt + s;
            if j2 >= 1
                rec(1:j2) = rec(1:j2) + tp((1:j2)-s, k);
            end
        end
    end
end

function mask = scholte_mask(p, plo, phi)
% 慢度带通(0..1), 边缘做余弦锥化以减小振铃.
    p = p(:)';  np = numel(p);
    bw = phi - plo;
    tw = 0.1*bw;                 % 每侧锥化宽度
    mask = zeros(1, np);
    mask(p>=plo & p<=phi) = 1;
    b1 = p>=plo-tw & p<plo;
    if tw>0, mask(b1) = 0.5*(1 - cos(pi*(p(b1)-(plo-tw))/tw)); end
    b2 = p>phi & p<=phi+tw;
    if tw>0, mask(b2) = 0.5*(1 + cos(pi*(p(b2)-phi)/tw)); end
end

function y = bandpass_fft(x, dt, f1, f2)
% 零相位带通(FFT 域, 余弦锥化), 无需信号处理工具箱.
    x = x(:);  n = numel(x);
    X = fft(x);  fs = 1/dt;  k = (0:n-1)';
    fpos = k*fs/n;  fbin = min(fpos, fs - fpos);    % 每个频点的 |f|
    tw = 0.2*(f2 - f1);  H = zeros(n,1);
    H(fbin>=f1 & fbin<=f2) = 1;
    b1 = fbin>=f1-tw & fbin<f1;  if tw>0, H(b1) = 0.5*(1 - cos(pi*(fbin(b1)-(f1-tw))/tw)); end
    b2 = fbin>f2 & fbin<=f2+tw;  if tw>0, H(b2) = 0.5*(1 + cos(pi*(fbin(b2)-f2)/tw)); end
    y = real(ifft(X .* H));
end

function y = smooth_box(x, w)
% 盒式滑动平均(便于在老版本/Octave 上运行).
    w = max(1, round(w));  k = ones(w,1)/w;
    y = conv(x(:), k, 'same');
end
