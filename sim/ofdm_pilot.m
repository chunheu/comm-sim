% sim/ofdm_pilot.m  OFDM 第三步：梳状导频 + LS 信道估计 + MMSE 均衡
clear; clc; close all; rng(1);

%% 参数
N     = 64;              % 子载波数
Ncp   = 16;              % CP 长度
Nsym  = 5000;            % 每信噪比 OFDM 符号数
SNRdB = 0:2:12;          % 每样点信噪比 Es/N0 (dB)
P     = 4;               % 导频间隔：每 4 个子载波放 1 个导频

% 与第二步相同的纯时延信道：信号晚到 10 个样点
h  = [zeros(1,10) 1];
Ht = fft(h, N).';        % 真实频域响应（64x1 列向量，仅作“理想 CSI”基准）

kp = (1:P:N).';          % 导频子载波位置：1,5,9,...,61（共 16 个）
kd = setdiff(1:N, kp).'; % 数据子载波位置（48 个）
Np = numel(kp);          % 导频数

ber_ideal = zeros(size(SNRdB));
ber_lin   = zeros(size(SNRdB));
ber_dft   = zeros(size(SNRdB));

for k = 1:numel(SNRdB)
    N0 = 10^(-SNRdB(k)/10);

    %% 发端：数据放 QPSK，导频子载波放已知符号 +1
    bits_re = randi([0 1], numel(kd), Nsym);
    bits_im = randi([0 1], numel(kd), Nsym);
    X = zeros(N, Nsym);
    X(kp, :) = 1;                                             % 导频（BPSK +1，功率 1）
    X(kd, :) = ((1-2*bits_re) + 1j*(1-2*bits_im)) / sqrt(2);  % 数据（QPSK，功率 1）
    x   = ifft(X, N) * sqrt(N);
    xcp = [x(end-Ncp+1:end, :); x];

    %% 信道 + 噪声
    y  = filter(h, 1, xcp(:));
    yb = reshape(y, N+Ncp, Nsym);
    yb = yb + sqrt(N0/2)*(randn(size(yb)) + 1j*randn(size(yb)));
    Y  = fft(yb(Ncp+1:end, :), N) / sqrt(N);

    %% 接收机 1：理想 CSI（基准，直接用真 Ht）
    Xh = conj(Ht)./(abs(Ht).^2 + N0) .* Y;
    ber_ideal(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    %% 接收机 2：导频 LS 估计 + 频域线性插值
    Hp   = Y(kp, :);                                     % H_ls = Y_p ./ X_p，X_p = 1
    Hlin = interp1(kp, Hp, (1:N).', 'linear', 'extrap'); % 相邻导频间直线连接
    Xh   = conj(Hlin)./(abs(Hlin).^2 + N0) .* Y;
    ber_lin(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    %% 接收机 3：导频 LS 估计 + 变换域（DFT）插值
    g    = ifft(Hp, Np);        % 16 点 IFFT：导频响应 -> 时延域（混叠周期 16 样点）
    Hdft = fft(g, N);           % 时延域补零到 64 点 -> 全 64 个子载波频响
    Xh   = conj(Hdft)./(abs(Hdft).^2 + N0) .* Y;
    ber_dft(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    fprintf('SNR = %2d dB : 理想CSI = %.3e   线性插值 = %.3e   DFT插值 = %.3e\n', ...
            SNRdB(k), ber_ideal(k), ber_lin(k), ber_dft(k));
end

ber_theory = 0.5*erfc(sqrt(10.^(SNRdB/10)/2));

%% 图 1：某符号的信道估计对比（取最后一个 SNR 的结果）
figure;
subplot(2,1,1);
plot(1:N, abs(Hdft(:,1)), 'g-', 'LineWidth', 1.2); hold on;
plot(1:N, abs(Hlin(:,1)), 'r--', 'LineWidth', 1.2);
plot(1:N, abs(Ht), 'k:', 'LineWidth', 1.5);
grid on; xlabel('子载波序号'); ylabel('|H|');
legend('LS + DFT 插值','LS + 线性插值','真实 |H|','Location','best');
title('信道估计结果（一个 OFDM 符号）');
subplot(2,1,2);
plot(1:N, angle(Hdft(:,1)), 'g-', 'LineWidth', 1.2); hold on;
plot(1:N, angle(Hlin(:,1)), 'r--', 'LineWidth', 1.2);
plot(1:N, angle(Ht), 'k:', 'LineWidth', 1.5);
grid on; xlabel('子载波序号'); ylabel('相位 (rad)');

%% 图 2：误码率对比
figure;
semilogy(SNRdB, ber_theory, 'k-',  'LineWidth', 1.2); hold on;
semilogy(SNRdB, ber_ideal, 'bo',   'MarkerSize', 6);
semilogy(SNRdB, ber_dft,   'gd',   'MarkerSize', 6);
semilogy(SNRdB, ber_lin,   'rs',   'MarkerSize', 6);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('BER');
legend('QPSK 理论 (AWGN)','理想 CSI','LS + DFT 插值','LS + 线性插值','Location','southwest');
title('OFDM 导频信道估计：理想 CSI vs 两种插值');

%% 局部函数：QPSK 硬判决并统计误码
function ber = ber_qpsk(Xd, b_re, b_im)
    err = [ (real(Xd(:)) < 0) ~= b_re(:); (imag(Xd(:)) < 0) ~= b_im(:) ];
    ber = mean(err);
end
