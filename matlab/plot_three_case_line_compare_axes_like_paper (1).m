%% plot_three_case_line_compare_axes_like_paper.m
% 三种海底：KRAKENC/FDTD 折线对比图
% 坐标轴按论文图风格设置：x=0~5 km，y=-30~30 dB 左右，y轴反向，刻度 -20/0/20

clear; clc; close all;

%% ===================== 需要你改的参数 =====================
plot_depth_m = 80.0;             % 取哪个接收深度的折线，单位 m
x_lim_km = [0 5];                % 横坐标范围：0~5 km
x_ticks_km = 0:1:5;              % 横坐标刻度

y_lim_db = [-30 30];             % 纵坐标范围。配合 YDir=reverse，-30 在上，30 在下
y_ticks_db = -20:20:20;          % 纵坐标刻度：-20, 0, 20

save_png = true;
out_png = 'three_case_line_compare_axes_like_paper.png';

% true：画成截图那种负 dB 曲线，例如 -20, 0, 20
% false：画传统正传播损失 TL，例如 20, 40, 60
plot_negative_db = true;

% 是否画红色虚线参考线；不需要就设为 false
plot_red_reference_line = false;
red_reference_y = [-10, 0, -10];  % 三个子图各自的红线值，仅在 plot_red_reference_line=true 时生效

%% ===================== KRAKENC 结果放这里 =====================
% 每行：{shd.mat 文件名, 图标题, 图例名称}
kraken_cases = {
    'elastic_mud.shd.mat',   '(a)粘土质', '声波方程';
    'elastic_silty.shd.mat', '(b)粉砂质', '声波方程';
    'elastic_sand.shd.mat',  '(c)砂质',   '声波方程'
};

%% ===================== FDTD 结果放这里 =====================
% 每行对应上面的三种海底：{FDTD 文件名, 图例名称}
% 如果某一种暂时没有 FDTD 结果，把文件名留空 ''，程序会自动跳过。
%
% 例子：
% fdtd_cases = {
%     'FDTD_mud.mat',   '流固耦合方程';
%     'FDTD_silty.mat', '流固耦合方程';
%     'FDTD_sand.mat',  '流固耦合方程'
% };

fdtd_cases = {
    '', '流固耦合方程';
    '', '流固耦合方程';
    '', '流固耦合方程'
};

% 如果你想先用当前这个 FDTD 文件试画，把上面的 fdtd_cases 改成下面这样：
% fdtd_cases = {
%     'FDTD_V11wf_maxwell_sine_order2_f30Hz_cp1800_cs600_dx1m_noatten.mat', '流固耦合方程';
%     'FDTD_V11wf_maxwell_sine_order2_f30Hz_cp1800_cs600_dx1m_noatten.mat', '流固耦合方程';
%     'FDTD_V11wf_maxwell_sine_order2_f30Hz_cp1800_cs600_dx1m_noatten.mat', '流固耦合方程'
% };

% FDTD 距离单位换算：如果 rrec_save 是 m，用 1/1000；如果已经是 km，用 1
fdtd_range_to_km = 1 / 1000;

%% ===================== 开始绘图 =====================
figure('Color', 'w', 'Position', [100 100 1250 420]);
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

for icase = 1:3
    nexttile;
    hold on; grid on; box on;

    % ---------- KRAKENC 曲线 ----------
    shdmat_file = kraken_cases{icase, 1};
    sub_title   = kraken_cases{icase, 2};
    kr_label    = kraken_cases{icase, 3};

    if isfile(shdmat_file)
        [r_km, y_db, z_used] = read_kraken_shdmat_line(shdmat_file, plot_depth_m, plot_negative_db);
        plot(r_km, y_db, '--', 'Color', [0.000 0.447 0.741], 'LineWidth', 1.6, ...
            'DisplayName', sprintf('%s', kr_label));
    else
        warning('找不到 KRAKENC 文件：%s，已跳过。', shdmat_file);
        z_used = plot_depth_m;
    end

    % ---------- FDTD 曲线 ----------
    fdtd_file  = fdtd_cases{icase, 1};
    fdtd_label = fdtd_cases{icase, 2};

    if ~isempty(fdtd_file)
        if isfile(fdtd_file)
            [r_fdtd_km, y_fdtd_db, z_fdtd_used] = read_fdtd_mat_line( ...
                fdtd_file, plot_depth_m, fdtd_range_to_km, plot_negative_db);
            plot(r_fdtd_km, y_fdtd_db, '-', 'Color', [0.850 0.325 0.098], 'LineWidth', 1.6, ...
                'DisplayName', sprintf('%s', fdtd_label));
        else
            warning('找不到 FDTD 文件：%s，已跳过。', fdtd_file);
        end
    end

    % ---------- 可选红色参考线 ----------
    if plot_red_reference_line
        yline(red_reference_y(icase), ':', 'Color', [1 0 0], 'LineWidth', 1.5, ...
            'HandleVisibility', 'off');
    end

    % ---------- 坐标轴按截图设置 ----------
    xlim(x_lim_km);
    xticks(x_ticks_km);
    ylim(y_lim_db);
    yticks(y_ticks_db);
    set(gca, 'YDir', 'reverse');  % 让 -20 在上，20 在下，和截图一致

    xlabel('距离/km', 'FontSize', 12);
    ylabel('传播损失/dB', 'FontSize', 12);
    title(sub_title, 'FontSize', 14, 'FontWeight', 'normal');

    legend('Location', 'southeast', 'FontSize', 9, 'Box', 'on');
    set(gca, 'FontSize', 11, 'LineWidth', 1.0, 'Layer', 'top');
end

if save_png
    exportgraphics(gcf, out_png, 'Resolution', 300);
    fprintf('已保存图片：%s\n', out_png);
end

%% ===================== 局部函数 =====================
function [r_km, y_db, z_used] = read_kraken_shdmat_line(filename, z_req, plot_negative_db)
    S = load(filename);

    if ~isfield(S, 'Pos')
        error('%s 中没有 Pos 变量。', filename);
    end
    if ~isfield(S, 'pressure')
        error('%s 中没有 pressure 变量。', filename);
    end

    Pos = S.Pos;
    P = S.pressure;

    r = Pos.r.r(:).';
    z = Pos.r.z(:).';

    if max(r) > 100
        r_km = r / 1000;
    else
        r_km = r;
    end

    if ndims(P) == 4
        p = squeeze(P(1, 1, :, :));       % [depth, range]
    elseif ndims(P) == 3
        p = squeeze(P(1, :, :));
    elseif ismatrix(P)
        p = P;
    else
        error('%s 中 pressure 维度不支持。', filename);
    end

    if size(p, 1) == numel(r) && size(p, 2) == numel(z)
        p = p.';
    end

    if size(p, 1) ~= numel(z) || size(p, 2) ~= numel(r)
        error('%s 中 pressure 尺寸与 r/z 不匹配。p=[%d,%d], z=%d, r=%d', ...
            filename, size(p,1), size(p,2), numel(z), numel(r));
    end

    [~, iz] = min(abs(z - z_req));
    z_used = z(iz);

    if plot_negative_db
        y_db = 20 * log10(abs(p(iz, :)) + eps);   % 截图风格：负 dB
    else
        y_db = -20 * log10(abs(p(iz, :)) + eps);  % 传统正 TL
    end
    y_db = real(double(y_db));
end

function [r_km, y_db, z_used] = read_fdtd_mat_line(filename, z_req, range_to_km, plot_negative_db)
    S = load(filename);

    if ~isfield(S, 'rrec_save')
        error('%s 中没有 rrec_save 变量。', filename);
    end
    if ~isfield(S, 'zrec')
        error('%s 中没有 zrec 变量。', filename);
    end
    if ~isfield(S, 'TL')
        error('%s 中没有 TL 变量。', filename);
    end

    r = S.rrec_save(:).';
    z = S.zrec(:).';
    TL = S.TL;

    r_km = r * range_to_km;
    [~, iz] = min(abs(z - z_req));
    z_used = z(iz);

    if size(TL, 1) == numel(r) && size(TL, 2) == numel(z)
        y_db = TL(:, iz).';
    elseif size(TL, 1) == numel(z) && size(TL, 2) == numel(r)
        y_db = TL(iz, :);
    else
        error('%s 中 TL 尺寸与 rrec_save/zrec 不匹配。TL=[%d,%d], r=%d, z=%d', ...
            filename, size(TL,1), size(TL,2), numel(r), numel(z));
    end

    y_db = real(double(y_db));

    % 统一正负号：截图是负 dB；传统 TL 是正 dB
    valid = isfinite(y_db);
    if any(valid)
        if plot_negative_db && median(y_db(valid)) > 0
            y_db = -y_db;
        elseif ~plot_negative_db && median(y_db(valid)) < 0
            y_db = -y_db;
        end
    end
end
