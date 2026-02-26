clc; clear; close all;

pathMatrix = csvread("./data_csv/pathMatrix.csv");
obs1_trace = csvread("./data_csv/obs0_trace.csv");
obs2_trace = csvread("./data_csv/obs1_trace.csv");
obs3_trace = csvread("./data_csv/obs2_trace.csv");
obs4_trace = csvread("./data_csv/obs3_trace.csv");
obs_r_list = csvread("./data_csv/obs_r_list.csv");
start = csvread("./data_csv/start.csv");
goal = csvread("./data_csv/goal.csv");

has_d_list = exist("./data_csv/d_list.csv", "file") == 2;
if has_d_list
    d_list = csvread("./data_csv/d_list.csv");
end

scatter3(start(1), start(2), start(3), 60, "cyan", "filled", "o", "MarkerEdgeColor", "k"); hold on;
scatter3(goal(1), goal(2), goal(3), 60, "magenta", "filled", "o", "MarkerEdgeColor", "k");
text(start(1), start(2), start(3), "  Start");
text(goal(1), goal(2), goal(3), "  Goal");
xlabel("x(km)"); ylabel("y(km)"); zlabel("z(km)");
axis equal;

[n, ~] = size(pathMatrix);
for i = 1:n-1
    obsCenter1 = obs1_trace(i, 1:3);
    obsCenter2 = obs2_trace(i, 1:3);
    obsCenter3 = obs3_trace(i, 1:3);
    obsCenter4 = obs4_trace(i, 1:3);

    try delete(H1); catch; end
    try delete(H2); catch; end
    try delete(H3); catch; end
    try delete(H4); catch; end
    try delete(B2); catch; end

    H1 = drawSphere(obsCenter1, obs_r_list(1));
    H2 = drawSphere(obsCenter2, obs_r_list(2));
    H3 = drawSphere(obsCenter3, obs_r_list(3));
    H4 = drawSphere(obsCenter4, obs_r_list(4));
    B2 = scatter3(pathMatrix(i, 1), pathMatrix(i, 2), pathMatrix(i, 3), 80, "filled", "^", ...
                  "MarkerFaceColor", "g", "MarkerEdgeColor", "k");

    if i > 1
        plot3([obs1_trace(i-1,1), obs1_trace(i,1)], [obs1_trace(i-1,2), obs1_trace(i,2)], [obs1_trace(i-1,3), obs1_trace(i,3)], "LineWidth", 2, "Color", "k");
        plot3([obs2_trace(i-1,1), obs2_trace(i,1)], [obs2_trace(i-1,2), obs2_trace(i,2)], [obs2_trace(i-1,3), obs2_trace(i,3)], "LineWidth", 2, "Color", "k");
        plot3([obs3_trace(i-1,1), obs3_trace(i,1)], [obs3_trace(i-1,2), obs3_trace(i,2)], [obs3_trace(i-1,3), obs3_trace(i,3)], "LineWidth", 2, "Color", "k");
        plot3([obs4_trace(i-1,1), obs4_trace(i,1)], [obs4_trace(i-1,2), obs4_trace(i,2)], [obs4_trace(i-1,3), obs4_trace(i,3)], "LineWidth", 2, "Color", "k");
    end

    drawnow;
    route_plot = plot3([pathMatrix(i,1), pathMatrix(i+1,1)], [pathMatrix(i,2), pathMatrix(i+1,2)], [pathMatrix(i,3), pathMatrix(i+1,3)], "LineWidth", 2, "Color", "r");
    if i == 2
        legend([route_plot, B2], ["UAV Route", "UAV"], "AutoUpdate", "off", "Location", "best");
    end
end

pathLength = 0;
for i = 1:length(pathMatrix(:,1)) - 1
    pathLength = pathLength + distanceCost(pathMatrix(i,1:3), pathMatrix(i+1,1:3));
end

GS = calGs(pathMatrix) / pi * 180;
LS = calLs(pathMatrix) / pi * 180;
fprintf("Path length: %f\nGS: %f deg\nLS: %f deg", pathLength, GS, LS);

if has_d_list
    threat_index = 0;
    for i = 1:length(d_list)
        if d_list(i) <= 0
            threat_index = inf;
            break;
        elseif d_list(i) <= 0.4
            threat_index = threat_index + 1 / d_list(i);
        end
    end
    fprintf("\nThreat index: %f\nMin clearance: %f\n", threat_index, min(d_list));

    figure;
    plot(d_list, "LineWidth", 2);
    grid on;
    xlabel("step");
    ylabel("distance to obstacle surface");
    title("UAV-Obstacle Surface Distance");
end

function bar = drawSphere(pos, r)
[x, y, z] = sphere(60);
bar = surfc(r*x + pos(1), r*y + pos(2), r*z + pos(3));
hold on;
end

function h = distanceCost(a, b)
h = sqrt(sum((a - b).^2, 2));
end
