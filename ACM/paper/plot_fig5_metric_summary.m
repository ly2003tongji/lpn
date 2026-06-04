%% plot_fig5_metric_summary.m
%  Grouped bar chart: PCS, GS, Pixel AUROC across baselines
%  Corresponds to Figure "fig:metric-summary" (fig5.png) in the paper.
%  Data source: Table main-results (MVTec AD) + Table contextual-results

clear; close all; clc;

%% ===== Data =====
% Methods (ordered: zero-shot -> matched baselines -> ours)
methods = {'WinCLIP', 'AnomalyCLIP', 'MTL-Naive', 'AnomalyGPT', 'EIAD', 'Ours'};

% PCS values
PCS  = [0.54, 0.59, 0.60, 0.63, 0.68, 0.93];

% GS values
GS   = [0.47, 0.53, 0.62, 0.58, 0.64, 0.78];

% Pixel AUROC (divided by 100 to be on the same [0,1] scale)
PixAUROC = [85.1, 90.7, 95.8, 85.6, 95.4, 97.5] / 100;

data = [PCS; GS; PixAUROC]';   % nMethods x 3

nMethods = numel(methods);
nMetrics = 3;
metricNames = {'PCS', 'GS', 'Pixel AUROC (/100)'};

%% ===== Color palette (ACM-friendly, restrained) =====
% PCS:  teal/blue   GS:  muted green   PixAUROC:  muted gray-blue
colors = [
    0.220, 0.557, 0.675;   % PCS  - teal
    0.467, 0.675, 0.400;   % GS   - green
    0.600, 0.600, 0.680;   % Pixel AUROC - gray-blue
];

%% ===== Figure setup =====
fig = figure('Units','centimeters','Position',[2 2 18 8]);
set(fig, 'Color', 'w');

% Bar positions
barWidth = 0.24;
xBase = 1:nMethods;
offsets = [-barWidth, 0, barWidth];

hold on;

hBars = gobjects(nMetrics,1);
for m = 1:nMetrics
    xPos = xBase + offsets(m);
    hBars(m) = bar(xPos, data(:,m), barWidth, ...
        'FaceColor', colors(m,:), ...
        'EdgeColor', [0.25 0.25 0.25], ...
        'LineWidth', 0.6);

    % Add value labels on top of each bar
    for k = 1:nMethods
        val = data(k,m);
        if m == 3
            % Show Pixel AUROC in original scale
            txt = sprintf('%.1f', val*100);
        else
            txt = sprintf('%.2f', val);
        end
        text(xPos(k), val + 0.018, txt, ...
            'HorizontalAlignment','center', ...
            'VerticalAlignment','bottom', ...
            'FontSize', 6.5, ...
            'FontName', 'Helvetica', ...
            'Color', [0.15 0.15 0.15]);
    end
end

%% ===== Highlight "Ours" group =====
% Draw a subtle background rectangle behind the "Ours" bars
oursIdx = nMethods;
xL = oursIdx + offsets(1) - barWidth/2 - 0.06;
xR = oursIdx + offsets(end) + barWidth/2 + 0.06;
patch([xL xR xR xL], [0 0 1.08 1.08], ...
    [0.93 0.96 1.0], ...       % very light blue background
    'EdgeColor', [0.55 0.70 0.85], ...
    'LineWidth', 0.8, ...
    'LineStyle', '--', ...
    'FaceAlpha', 0.25);
uistack(hBars(1), 'top');  % bring bars to front

%% ===== Dashed separator between zero-shot and matched baselines =====
sepX = 2.5;  % between AnomalyCLIP and MTL-Naive
plot([sepX sepX], [0 1.08], ':', 'Color', [0.55 0.55 0.55], 'LineWidth', 0.8);
text(1.5, 1.04, 'Zero-shot', ...
    'HorizontalAlignment','center', 'FontSize', 7, ...
    'FontName', 'Helvetica', 'Color', [0.4 0.4 0.4], 'FontAngle', 'italic');
text(4.5, 1.04, 'Matched baselines', ...
    'HorizontalAlignment','center', 'FontSize', 7, ...
    'FontName', 'Helvetica', 'Color', [0.4 0.4 0.4], 'FontAngle', 'italic');

%% ===== Axes formatting =====
set(gca, ...
    'XTick', xBase, ...
    'XTickLabel', methods, ...
    'XTickLabelRotation', 0, ...
    'YLim', [0 1.10], ...
    'YTick', 0:0.2:1.0, ...
    'FontSize', 8, ...
    'FontName', 'Helvetica', ...
    'TickDir', 'out', ...
    'Box', 'off', ...
    'LineWidth', 0.6, ...
    'XLim', [0.3 nMethods+0.7]);

ylabel('Score', 'FontSize', 9, 'FontName', 'Helvetica');

% Legend
lgd = legend(hBars, metricNames, ...
    'Location', 'northwest', ...
    'FontSize', 7.5, ...
    'FontName', 'Helvetica', ...
    'Box', 'off', ...
    'NumColumns', 3);
lgd.Position(2) = lgd.Position(2) + 0.02;  % nudge up slightly

hold off;

%% ===== Export =====
% High-resolution PNG for paper
exportgraphics(fig, 'fig5.png', 'Resolution', 600);

% Also export PDF vector version
exportgraphics(fig, 'fig5.pdf', 'ContentType', 'vector');

fprintf('Exported fig5.png (600 dpi) and fig5.pdf (vector).\n');
fprintf('Note: Pixel AUROC displayed as /100 on y-axis; original values shown as bar labels.\n');
