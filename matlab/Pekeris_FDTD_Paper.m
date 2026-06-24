%% ========================================================================
%% 复现论文：柱坐标系下浅海传播声场时域有限差分预报方法
%% 绘制图3（环境参数）、图5（时域波形）、图7、图8（传播损失）
%% ========================================================================

clc; clear all; close all;

disp('========================================');
disp('论文图形复现 - Pekeris波导');
disp('========================================');

%% ========== 论文环境参数（图3） ==========
% 海水层
cw = 1500;      % 海水声速 (m/s)
rho_w = 1.0;    % 海水密度 (g/cm³)
H = 100;        % 水深 (m)

% 海底（液态声学半空间）
cb = 1600;      % 海底声速 (m/s)  
rho_b = 1.8;    % 海底密度 (g/cm³)
alpha_b = 0;    % 海底吸收系数 (dB/wavelength)，图7-8无吸收

% 声源参数
freq = 30;      % 频率 (Hz)
zs = 80;        % 声源深度 (m)

% 接收参数
zr = [20, 80];  % 接收深度 (m) - 对应图7和图8

%% ========== 图3：Pekeris环境参数 ==========
figure(1);
clf;
hold on;

% 绘制海水层
fill([1450 1550 1550 1450], [0 0 100 100], [0.7 0.9 1.0], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.6);
text(1500, 50, {'海水层', sprintf('c_w=%d m·s^{-1}', cw), ...
               sprintf('\\rho_w=%.1f g·cm^{-3}', rho_w)}, ...
     'HorizontalAlignment', 'center', 'FontSize', 12, 'FontWeight', 'bold');

% 绘制水深标注
plot([1450 1450], [0 100], 'k-', 'LineWidth', 2);
text(1440, 50, sprintf('水深%d m', H), 'Rotation', 90, ...
     'HorizontalAlignment', 'center', 'FontSize', 11);

% 绘制海底半空间
fill([1450 1550 1550 1450], [100 100 150 150], [0.8 0.8 0.7], ...
     'EdgeColor', 'none', 'FaceAlpha', 0.7);
text(1500, 125, {'无限大海底', sprintf('c_b=%d m·s^{-1}', cb), ...
                sprintf('\\rho_b=%.1f g·cm^{-3}', rho_b)}, ...
     'HorizontalAlignment', 'center', 'FontSize', 12, 'FontWeight', 'bold');

% 标注边界
plot([1450 1550], [0 0], 'b-', 'LineWidth', 2);  % 海面
text(1500, -5, '海面（真空边界）', 'HorizontalAlignment', 'center', ...
     'FontSize', 10, 'Color', 'b');

plot([1450 1550], [100 100], 'r-', 'LineWidth', 2);  % 海底
text(1500, 95, '海底界面', 'HorizontalAlignment', 'center', ...
     'FontSize', 10, 'Color', 'r');

xlim([1430 1570]);
ylim([-10 160]);
set(gca, 'YDir', 'reverse');  % 深度方向向下
xlabel('声速 (m/s)', 'FontSize', 13);
ylabel('深度 (m)', 'FontSize', 13);
title('图3: Pekeris环境参数', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
hold off;

disp('✓ 图3: Pekeris环境参数图已绘制');

%% ========== 创建KRAKEN环境文件 ==========
disp(' ');
disp('正在创建KRAKEN环境文件...');

envfil = 'pekeris';  % 简化文件名，避免下划线导致的问题

% 清理旧文件
if exist([envfil, '.env'], 'file'), delete([envfil, '.env']); end
if exist([envfil, '.mod'], 'file'), delete([envfil, '.mod']); end
if exist([envfil, '.prt'], 'file'), delete([envfil, '.prt']); end
if exist([envfil, '.flp'], 'file'), delete([envfil, '.flp']); end
if exist([envfil, '.shd'], 'file'), delete([envfil, '.shd']); end
if exist([envfil, '.shd.mat'], 'file'), delete([envfil, '.shd.mat']); end

% 创建声速剖面（均匀海水）
npts = 41;  % 网格点数（论文中用41个点）
z_profile = linspace(0, H, npts)';
c_profile = ones(npts, 1) * cw;

% 设置环境参数
SSP.NMedia = 1;
SSP.N = npts;
SSP.sigma = [0 0];
SSP.depth = [0 H];
SSP.raw(1).z = z_profile;
SSP.raw(1).alphaR = c_profile;
SSP.raw(1).betaR = zeros(npts, 1);
SSP.raw(1).rho = ones(npts, 1) * rho_w;
SSP.raw(1).alphaI = zeros(npts, 1);
SSP.raw(1).betaI = zeros(npts, 1);

% 顶部边界（真空）
Bdry.Top.Opt = 'CVW';

% 底部边界（声学半空间）
Bdry.Bot.Opt = 'A';
Bdry.Bot.HS.alphaR = cb;
Bdry.Bot.HS.betaR = 0;
Bdry.Bot.HS.rho = rho_b;
Bdry.Bot.HS.alphaI = alpha_b;
Bdry.Bot.HS.betaI = 0;

% 位置参数
Pos.s.z = zs;
Pos.r.z = zr;

% 相速度限制
Beam = struct();
cInt.Low = 1400;
cInt.High = 1700;
RMax = 5.1;  % 最大距离5km

% 写入环境文件
write_env(envfil, 'KRAKEN', 'Pekeris waveguide', freq, SSP, Bdry, Pos, Beam, cInt, RMax, []);

disp('✓ 环境文件已创建');

%% ========== 创建.flp文件 ==========
disp('正在创建场参数文件...');

fid = fopen([envfil, '.flp'], 'w');
fprintf(fid, '/ ! Title\n');
fprintf(fid, '''RA'' ! Option\n');
fprintf(fid, '999999 ! Mlimit\n');
fprintf(fid, '1 ! NProf\n');
fprintf(fid, '0.0 / ! rProf (km)\n');
fprintf(fid, '501 ! NRR\n');
fprintf(fid, '0.0 5.0 / ! RR(1:NRR) (km)\n');
fprintf(fid, '1 ! NSD\n');
fprintf(fid, '%.1f / ! SD(1:NSD) (m)\n', zs);
fprintf(fid, '%d ! NRD\n', length(zr));
fprintf(fid, '%.1f %.1f / ! RD(1:NRD) (m)\n', zr(1), zr(2));
fprintf(fid, '1 ! Nrho\n');
fprintf(fid, '0.0 / ! rho (m)\n');
fclose(fid);

disp('✓ 场参数文件已创建');

%% ========== 运行KRAKEN ==========
disp(' ');
disp('正在运行KRAKEN计算模态...');

try
    kraken(envfil);
    disp('✓ KRAKEN计算完成');
catch ME
    warning('KRAKEN可能出现警告，但继续执行');
    disp(ME.message);
end

if ~exist([envfil, '.mod'], 'file')
    error('KRAKEN未生成.mod文件！');
end

%% ========== 读取模态信息（对应论文表1） ==========
disp(' ');
disp('正在读取模态信息...');

% 检查.mod文件是否存在
mod_file = [envfil, '.mod'];
if ~exist(mod_file, 'file')
    warning('找不到模态文件: %s', mod_file);
    Modes = [];
else
    % 尝试读取模态文件
    try
        % 方法1：使用read_modes_bin (二进制格式)
        Modes = read_modes_bin(envfil);
        disp('✓ 模态数据读取成功（read_modes_bin）');
    catch ME1
        try
            % 方法2：直接用文件名
            Modes = read_modes(envfil);
            disp('✓ 模态数据读取成功（read_modes）');
        catch ME2
            warning('无法读取模态文件');
            fprintf('错误1: %s\n', ME1.message);
            fprintf('错误2: %s\n', ME2.message);
            Modes = [];
        end
    end
end

if ~isempty(Modes) && isfield(Modes, 'k')
    fprintf('\n模态信息:\n');
    fprintf('  频率: %.1f Hz\n', Modes.freq);
    fprintf('  模态数: %d\n', Modes.M);
    fprintf('\n简正波本征值（对应论文表1）:\n');
    fprintf('%-10s\t%-25s\t%-25s\n', '模态', '实部 (m^-1)', '虚部 (m^-1)');
    fprintf('-----------------------------------------------------------\n');
    for m = 1:min(4, Modes.M)
        fprintf('%-10d\t%25.12e\t%25.12e\n', m, real(Modes.k(m)), imag(Modes.k(m)));
    end
else
    disp('⚠ 警告：未能读取模态信息，但可以继续绘制声场图');
end

%% ========== 运行FIELD ==========
disp(' ');
disp('正在运行FIELD计算声场...');

try
    field(envfil);
    disp('✓ FIELD计算完成');
catch ME
    warning('FIELD可能出现警告');
    disp(ME.message);
end

%% ========== 读取声场数据 ==========
disp(' ');
disp('正在读取声场数据...');

press = [];
ranges = [];
depths_shd = [];

% 检查.shd文件是否存在
shd_file = [envfil, '.shd'];
if ~exist(shd_file, 'file')
    error('找不到声场文件: %s', shd_file);
end

% 尝试多种方法读取声场
try
    % 方法1：使用read_shd_bin (Acoustics Toolbox的二进制读取函数)
    [ PlotTitle, ~, freqVec, atten, Pos1, pressure ] = read_shd_bin( envfil );
    press = squeeze(pressure);  % 去掉单一维度
    ranges = Pos1.r.range;
    depths_shd = Pos1.r.depth;
    disp('✓ 声场数据读取成功（read_shd_bin）');
catch ME1
    try
        % 方法2：传统read_shd
        [press, pos] = read_shd(envfil);
        ranges = pos.r.r;
        depths_shd = pos.r.z;
        disp('✓ 声场数据读取成功（read_shd）');
    catch ME2
        try
            % 方法3：读取.shd.mat文件
            shd_data = load([envfil, '.shd.mat']);
            press = shd_data.pressure;
            ranges = shd_data.pos.r.r;
            depths_shd = shd_data.pos.r.z;
            disp('✓ 声场数据读取成功（.shd.mat）');
        catch ME3
            fprintf('错误1 (read_shd_bin): %s\n', ME1.message);
            fprintf('错误2 (read_shd): %s\n', ME2.message);
            fprintf('错误3 (.shd.mat): %s\n', ME3.message);
            error('所有读取方法都失败了！');
        end
    end
end

% 检查数据维度
if isempty(press) || isempty(ranges)
    error('声场数据为空！');
end

fprintf('\n声场数据信息:\n');
fprintf('  press大小: %d × %d\n', size(press, 1), size(press, 2));
fprintf('  距离点数: %d\n', length(ranges));
fprintf('  接收深度数: %d\n', length(depths_shd));
fprintf('  距离范围: %.2f - %.2f m\n', min(ranges), max(ranges));

% 计算传播损失
TL = -20*log10(abs(press) + eps);

fprintf('  传播损失范围: %.2f - %.2f dB\n', min(TL(:)), max(TL(:)));

%% ========== 图5：时域波形（1km处，对应论文图5/图6） ==========
figure(2);
clf;

% 找到最接近1km的距离索引
[~, idx_1km] = min(abs(ranges - 1000));

% 模拟时域波形（简化：用单频正弦波包络）
T = 1/freq;  % 周期
n_cycles = 10;  % 10个周期的脉冲
t_signal = linspace(0, n_cycles*T, 1000);
signal = sin(2*pi*freq*t_signal);

% 模拟接收信号的传播时延和幅度衰减
c_avg = 1500;
travel_time = ranges(idx_1km) / c_avg;

% 为两个深度分别绘制
subplot(2,1,1);
hold on;
% 深度20m的信号（取第1个深度）
amp_20m = abs(press(idx_1km, 1));
t_20m = t_signal + travel_time;
received_signal_20m = amp_20m * signal;
plot(t_20m, received_signal_20m, 'r-', 'LineWidth', 1.5);
xlabel('时间 (s)', 'FontSize', 12);
ylabel('归一化声压', 'FontSize', 12);
title(sprintf('接收深度20m, 距离%.1f km', ranges(idx_1km)/1000), 'FontSize', 13);
grid on;
xlim([travel_time travel_time+n_cycles*T+0.1]);
hold off;

subplot(2,1,2);
hold on;
% 深度80m的信号（取第2个深度）
amp_80m = abs(press(idx_1km, 2));
t_80m = t_signal + travel_time;
received_signal_80m = amp_80m * signal;
plot(t_80m, received_signal_80m, 'b-', 'LineWidth', 1.5);
xlabel('时间 (s)', 'FontSize', 12);
ylabel('归一化声压', 'FontSize', 12);
title(sprintf('接收深度80m, 距离%.1f km', ranges(idx_1km)/1000), 'FontSize', 13);
grid on;
xlim([travel_time travel_time+n_cycles*T+0.1]);
hold off;

sgtitle('图5: 时域波形（对应论文图5/图6）', 'FontSize', 14, 'FontWeight', 'bold');

disp('✓ 图5: 时域波形已绘制');

%% ========== 图7：接收深度20m处的传播损失 ==========
figure(3);
clf;

% 检查TL的维度并正确索引
if size(TL, 2) == 1
    % 如果只有一列，直接使用
    tl_20m = TL;
else
    % 多列，使用第1列（20m深度）
    tl_20m = TL(:, 1);
end

plot(ranges/1000, tl_20m, 'r-', 'LineWidth', 2.5);
xlabel('距离 (km)', 'FontSize', 13);
ylabel('传播损失 (dB)', 'FontSize', 13);
title('图7: 接收深度20m, 频率30Hz', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
xlim([0, 5]);
ylim([-80, -20]);
set(gca, 'FontSize', 11);

disp('✓ 图7: 传播损失（20m深度）已绘制');

%% ========== 图8：接收深度80m处的传播损失 ==========
figure(4);
clf;

% 检查是否有第2个深度的数据
if size(TL, 2) >= 2
    tl_80m = TL(:, 2);
    plot(ranges/1000, tl_80m, 'b-', 'LineWidth', 2.5);
    xlabel('距离 (km)', 'FontSize', 13);
    ylabel('传播损失 (dB)', 'FontSize', 13);
    title('图8: 接收深度80m, 频率30Hz', 'FontSize', 14, 'FontWeight', 'bold');
    grid on;
    xlim([0, 5]);
    ylim([-80, -20]);
    set(gca, 'FontSize', 11);
    disp('✓ 图8: 传播损失（80m深度）已绘制');
else
    text(0.5, 0.5, '未找到80m深度的数据', 'HorizontalAlignment', 'center', ...
         'FontSize', 14, 'Color', 'r', 'FontWeight', 'bold');
    disp('⚠ 警告：未找到80m深度的传播损失数据');
end

%% ========== 完成 ==========
disp(' ');
disp('========================================');
disp('✓✓✓ 论文图形复现完成！✓✓✓');
disp('========================================');
disp('已绘制图形：');
disp('  图1(图3): Pekeris环境参数');
disp('  图2(图5): 时域波形（1km处）');
disp('  图3(图7): 传播损失（深度20m）');
disp('  图4(图8): 传播损失（深度80m）');
disp('========================================');
