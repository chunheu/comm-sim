% sim/ofdm_full.m  OFDM 第四步：频率选择性信道下的完整接收机
% 两径信道 + 梳状导频 + LS/DFT 信道估计 + 抽头截断 + MMSE 均衡
clear; clc; close all; rng(1);

%% 参数
N     = 64;              % 子载波数
Ncp   = 16;              % CP 长度
Nsym  = 5000;            % 每信噪比 OFDM 符号数
SNRdB = 0:2:12;          % 每样点信噪比 Es/N0 (dB)
P     = 4;               % 导频间隔

% 两径信道：主径 + 时延 4 个样点、幅度 0.3 的回波，能量归一化（温和的频率选择性）
h  = [1 0 0 0 0.3];  h = h / norm(h);
L  = numel(h);           % 最大时延抽头位置对应 L=5 个抽头
Ht = fft(h, N).';        % 真实频域响应 64x1

kp = (1:P:N).';          % 导频子载波：1,5,...,61（16 个）
kd = setdiff(1:N, kp).'; % 数据子载波（48 个）
Np = numel(kp);

ber_ideal = zeros(size(SNRdB));
ber_ls    = zeros(size(SNRdB));
ber_trunc = zeros(size(SNRdB));

for k = 1:numel(SNRdB)
    N0 = 10^(-SNRdB(k)/10);

    %% 发端
    bits_re = randi([0 1], numel(kd), Nsym);
    bits_im = randi([0 1], numel(kd), Nsym);
    X = zeros(N, Nsym);
    X(kp, :) = 1;                                             % 导频（已知，+1）
    X(kd, :) = ((1-2*bits_re) + 1j*(1-2*bits_im)) / sqrt(2);  % 数据（QPSK）
    x   = ifft(X, N) * sqrt(N);
    xcp = [x(end-Ncp+1:end, :); x];

    %% 信道 + 噪声
    y  = filter(h, 1, xcp(:));                                % 两径卷积（长度 5 <= Ncp=16）
    yb = reshape(y, N+Ncp, Nsym);
    yb = yb + sqrt(N0/2)*(randn(size(yb)) + 1j*randn(size(yb)));
    Y  = fft(yb(Ncp+1:end, :), N) / sqrt(N);

    %% 接收机 1：理想 CSI + MMSE 均衡
    Xh = conj(Ht)./(abs(Ht).^2 + N0) .* Y;
    ber_ideal(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    %% 接收机 2：导频 LS + DFT 插值 + MMSE 均衡
    Hp   = Y(kp, :);                    % LS: H_ls = Y_p ./ X_p
    g    = ifft(Hp, Np);                % 16 点 IFFT -> 时延域 16 个抽头
    Hdft = fft(g, N);                   % 补零到 64 点 -> 频响
    Xh   = conj(Hdft)./(abs(Hdft).^2 + N0) .* Y;
    ber_ls(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    %% 接收机 3：在接收机 2 基础上，只保留前 L=5 个时延抽头（去噪）
    gtr   = g;  gtr(L+1:end, :) = 0;
    Htr   = fft(gtr, N);
    Xh    = conj(Htr)./(abs(Htr).^2 + N0) .* Y;
    ber_trunc(k) = ber_qpsk(Xh(kd,:), bits_re, bits_im);

    fprintf('SNR = %2d dB : 理想CSI = %.3e   LS+DFT = %.3e   LS+DFT+截断 = %.3e\n', ...
            SNRdB(k), ber_ideal(k), ber_ls(k), ber_trunc(k));
end

ber_theory = 0.5*erfc(sqrt(10.^(SNRdB/10)/2));

%% 图 1：两径信道的频域响应与导频位置
figure;
plot(1:N, abs(Ht), 'k-', 'LineWidth', 1.2); hold on;
plot(kp, abs(Ht(kp)), 'ro', 'MarkerSize', 6);
grid on; xlabel('子载波序号'); ylabel('|H(k)|');
legend('真实信道响应 |H(k)|','导频位置（16 个）','Location','best');
title('两径信道（1 + 0.3 z^{-4}）的频域响应');

%% 图 2：误码率对比
figure;
semilogy(SNRdB, ber_theory, 'k-', 'LineWidth', 1.2); hold on;
semilogy(SNRdB, ber_ideal, 'bo', 'MarkerSize', 6);
semilogy(SNRdB, ber_trunc, 'm^', 'MarkerSize', 6);
semilogy(SNRdB, ber_ls,    'gd', 'MarkerSize', 6);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('BER');
legend('QPSK 理论 (AWGN)','理想 CSI','LS+DFT+抽头截断','LS+DFT','Location','southwest');
title('频率选择性信道下 OFDM 接收机：理想 CSI vs 导频估计');

%% 局部函数
function ber = ber_qpsk(Xd, b_re, b_im)
    err = [ (real(Xd(:)) < 0) ~= b_re(:); (imag(Xd(:)) < 0) ~= b_im(:) ];
    ber = mean(err);
end
