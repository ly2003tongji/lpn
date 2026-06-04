% plot_metric_summary.m
% Generate the metric summary bar chart used as the current Figure 3
% in the paper (saved to fig5.png in the project root).

clear; clc; close all;

methods = {'PatchCore', 'WinCLIP', 'AnomalyGPT', 'EIAD', 'Ours'};
metrics = {'PCS', 'GS', 'Pixel AUROC'};

% Replace these draft values with real experimental results when ready.
data = [
    0.41, 0.38, 0.984;  % PatchCore
    0.54, 0.47, 0.948;  % WinCLIP
    0.63, 0.58, 0.942;  % AnomalyGPT
    0.68, 0.64, 0.954;  % EIAD
    0.81, 0.76, 0.971;  % Ours
];

colors = [
    0.72, 0.72, 0.72;   % gray
    0.63, 0.75, 0.88;   % muted blue
    0.77, 0.82, 0.88;   % blue-gray
    0.58, 0.70, 0.82;   % medium blue
    0.12, 0.38, 0.68;   % emphasized dark blue
];

fig = figure('Color', 'w', 'Position', [100, 100, 980, 420]);
ax = axes(fig);
hold(ax, 'on');
grid(ax, 'on');
ax.GridColor = [0.88 0.88 0.88];
ax.GridAlpha = 1.0;
ax.LineWidth = 1.0;
ax.FontName = 'Helvetica';
ax.FontSize = 11;
ax.Box = 'off';
ax.Layer = 'top';

b = bar(ax, data, 'grouped', 'BarWidth', 0.78);
for i = 1:numel(b)
    b(i).FaceColor = 'flat';
    for j = 1:numel(methods)
        b(i).CData(j, :) = colors(j, :);
    end
    b(i).EdgeColor = 'none';
end

ax.XTick = 1:numel(methods);
ax.XTickLabel = methods;
ax.YLim = [0, 1.05];
ylabel(ax, 'Score', 'FontWeight', 'bold');
title(ax, 'Summary Comparison of Detection Retention and Explanation Grounding', ...
    'FontWeight', 'bold', 'FontSize', 12);
legend(metrics, 'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off');

% Add value labels above bars.
for i = 1:numel(b)
    x = b(i).XEndPoints;
    y = b(i).YEndPoints;
    labels = compose('%.2f', y);
    text(x, y + 0.018, labels, ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 9, ...
        'FontName', 'Helvetica');
end

% Emphasize "Ours" label slightly.
xt = ax.XTickLabel;
xt{end} = '\bfOurs';
ax.XTickLabel = xt;

% Save outputs.
exportgraphics(fig, 'fig5.png', 'Resolution', 300);
exportgraphics(fig, 'fig5.pdf', 'ContentType', 'vector');

