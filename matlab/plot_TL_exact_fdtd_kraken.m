%% plot_TL_exact_fdtd_kraken.m
% 传播损失折线图：KRAKENC vs FDTD
% 模型条件：5000 m × 1000 m, dx=1 m, 水深500 m, 源深250 m, 测线深度100 m
% 使用方法：
% 1) 先运行 krakenc/field，生成 *.shd.mat，例如：
%    elastic_mud_500mwater_src250_rec100_f30.shd.mat
% 2) 把 FDTD 结果 mat 文件名填到 fdtd_cases 中。
% 3) 运行本脚本。

clear; clc; close all;

%% ===================== 基本参数 =====================
rec_depth_m = 100.0;       % 测线深度 z=100 m
src_depth_m = 250.0;       % 震源深度 z=250 m
water_depth_m = 500.0;     % 水深 500 m
xlim_km = [0 5];
ylim_db = [-30 30];        % 按你给的论文图坐标轴
plot_negative_db = true;   % true: 显示负dB风格；false: 显示正TL
save_png = true;
out_png = 'TL_line_compare_exact_geometry.png';

%% ===================== KRAKENC 结果文件 =====================
% 如果你实际生成的文件名不同，只改这里即可。
kraken_cases = {
    'elastic_mud_500mwater_src250_rec100_f30.shd.mat',   '声波方程', '(a)粘土质';
    'elastic_silty_500mwater_src250_rec100_f30.shd.mat', '声波方程', '(b)粉砂质';
    'elastic_sand_500mwater_src250_rec100_f30.shd.mat',  '声波方程', '(c)砂质'
};

%% ===================== FDTD 结果放这里 =====================
% 你现在上传的示例是 acoustic_2d_xuejie_mud_f20.mat，里面有 r_rec 和 TL。
% 后续三种海底的 FDTD 文件都放到这里，一行对应一个子图。
fdtd_cases = {
    'acoustic_2d_xuejie_mud_f20.mat', '流固耦合方程';
    '',                              '流固耦合方程';
    '',                              '流固耦合方程'
};

%% ===================== 绘图 =====================
figure('Color','w','Position',[100 100 1200 390]);
tiledlayout(1,3,'TileSpacing','compact','Padding','compact');

for icase = 1:3
    nexttile; hold on; box on; grid on;

    % ---------- KRAKENC 曲线 ----------
    kraken_file = kraken_cases{icase,1};
    kraken_label = kraken_cases{icase,2};
    panel_title = kraken_cases{icase,3};

    if isfile(kraken_file)
        [r_km, TLk] = read_kraken_shdmat_line(kraken_file, rec_depth_m, plot_negative_db);
        plot(r_km, TLk, 'b--', 'LineWidth', 1.5, 'DisplayName', kraken_label);
    else
        warning('未找到 KRAKENC 文件：%s', kraken_file);
    end

    % ---------- FDTD 曲线 ----------
    fdtd_file = fdtd_cases{icase,1};
    fdtd_label = fdtd_cases{icase,2};

    if ~isempty(fdtd_file) && isfile(fdtd_file)
        [r_km_f, TLf] = read_fdtd_line(fdtd_file, plot_negative_db);
        plot(r_km_f, TLf, 'r-', 'LineWidth', 1.5, 'DisplayName', fdtd_label);
    elseif ~isempty(fdtd_file)
        warning('未找到 FDTD 文件：%s', fdtd_file);
    end

    title(panel_title, 'FontWeight','bold');
    xlabel('距离/km');
    if icase == 1
        ylabel('传播损失/dB');
    end

    xlim(xlim_km);
    xticks(0:1:5);
    ylim(ylim_db);
    yticks(-20:20:20);
    set(gca, 'YDir', 'reverse');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1.0);
    legend('Location','southeast');
end

if save_png
    exportgraphics(gcf, out_png, 'Resolution', 300);
    fprintf('图片已保存：%s\n', out_png);
end

%% ===================== 局部函数：读取 KRAKENC .shd.mat =====================
function [r_km, TL_line] = read_kraken_shdmat_line(filename, rec_depth_m, plot_negative_db)
    S = load(filename);

    % Acoustics Toolbox 的 shd.mat 通常包含 Pos 和 pressure
    if isfield(S, 'Pos')
        Pos = S.Pos;
    else
        error('%s 中没有 Pos 变量。', filename);
    end

    if isfield(S, 'pressure')
        P = S.pressure;
    else
        error('%s 中没有 pressure 变量。', filename);
    end

    r = Pos.r.r(:);     % 距离，通常单位 m
    z = Pos.r.z(:);     % 接收深度 m
    [~, iz] = min(abs(z - rec_depth_m));

    p = squeeze(P(1,1,iz,:));
    if isempty(p) || numel(p) ~= numel(r)
        p2 = squeeze(P(1,1,:,:));
        if size(p2,1) == numel(z)
            p = squeeze(p2(iz,:)).';
        elseif size(p2,2) == numel(z)
            p = squeeze(p2(:,iz));
        else
            error('%s 中 pressure 维度无法和距离/深度匹配。', filename);
        end
    end

    if max(r) > 100
        r_km = r / 1000;
    else
        r_km = r;
    end

    TL = -20*log10(abs(p) + eps);
    if plot_negative_db
        TL_line = -TL;
    else
        TL_line = TL;
    end
end

%% ===================== 局部函数：读取 FDTD .mat =====================
function [r_km, TL_line] = read_fdtd_line(filename, plot_negative_db)
    S = load(filename);

    % 优先读取已有 TL 和距离变量
    if isfield(S, 'r_rec')
        r = S.r_rec(:);
    elseif isfield(S, 'rrec_save')
        r = S.rrec_save(:);
    elseif isfield(S, 'x_rec')
        r = S.x_rec(:);
    else
        error('%s 中没有 r_rec / rrec_save / x_rec 距离变量。', filename);
    end

    if isfield(S, 'TL')
        TL = S.TL(:);
    elseif isfield(S, 'tl')
        TL = S.tl(:);
    else
        error('%s 中没有 TL 变量。', filename);
    end

    if max(r) > 100
        r_km = r / 1000;
    else
        r_km = r;
    end

    % 自动处理 TL 正负号：论文图是负dB风格
    if plot_negative_db
        if mean(TL, 'omitnan') > 0
            TL_line = -TL;
        else
            TL_line = TL;
        end
    else
        if mean(TL, 'omitnan') < 0
            TL_line = -TL;
        else
            TL_line = TL;
        end
    end
end
