% sim/ofdm_multipath.m  OFDM 第二步：多径信道下 有CP vs 无CP 的误码率对比
clear; clc; close all; rng(1);

%% 参数
N     = 64;          % 子载波数
Ncp   = 16;          % 循环前缀长度（要求 Ncp >= 信道长度-1）
Nsym  = 5000;        % 每信噪比 OFDM 符号数
SNRdB = 0:2:12;      % 每样点信噪比 Es/N0 (dB)

% 5 径信道（多径时延 0~4 个样点），归一化到单位能量
% 纯时延信道：信号晚到 10 个样点（|H[k]| = 1，无频率选择性）
h = [zeros(1, 10) 1];

H = fft(h, N).';     % 频域响应，列向量 64×1（此步假设已知，步骤 3 改为导频估计）


ber_cp   = zeros(size(SNRdB));
ber_nocp = zeros(size(SNRdB));

for k = 1:numel(SNRdB)
    N0 = 10^(-SNRdB(k)/10);                  % 复噪声方差，信号功率归一化为 1

    %% 发端：比特 -> QPSK -> OFDM
    bits = randi([0 1], N*2*Nsym, 1);
    b2   = reshape(bits, 2, []).';
    sym  = (1 - 2*b2(:,1) + 1j*(1 - 2*b2(:,2))) / sqrt(2);
    X    = reshape(sym, N, Nsym);
    x    = ifft(X, N) * sqrt(N);

    %% ===== 有 CP =====
    x_cp = [x(end-Ncp+1:end, :); x];
    y    = filter(h, 1, x_cp(:));            % 过 5 径多径信道
    yblk = reshape(y, N+Ncp, Nsym);
    yblk = yblk + sqrt(N0/2)*(randn(size(yblk)) + 1j*randn(size(yblk)));
    Y    = fft(yblk(Ncp+1:end, :), N) / sqrt(N);   % 去 CP 再 FFT
    Xhat = conj(H)./(abs(H).^2 + N0) .* Y;         % 单抽头 MMSE 均衡
    bits_cp = demod_qpsk(Xhat(:));

    %% ===== 无 CP =====
    y    = filter(h, 1, x(:));
    yblk = reshape(y, N, Nsym);
    yblk = yblk + sqrt(N0/2)*(randn(size(yblk)) + 1j*randn(size(yblk)));
    Y    = fft(yblk, N) / sqrt(N);
    Xhat = conj(H)./(abs(H).^2 + N0) .* Y;
    bits_nocp = demod_qpsk(Xhat(:));

    ber_cp(k)   = mean(bits_cp   ~= bits);
    ber_nocp(k) = mean(bits_nocp ~= bits);
    fprintf('SNR = %2d dB :  with CP = %.3e   no CP = %.3e\n', SNRdB(k), ber_cp(k), ber_nocp(k));
end

% QPSK 在 AWGN 下的理论误码率：Eb/N0 = Es/N0 - 3 dB，BER = Q(sqrt(Es/N0))
ber_theory = 0.5*erfc(sqrt(10.^(SNRdB/10)/2));

figure;
semilogy(SNRdB, ber_theory, 'k-', 'LineWidth', 1.2); hold on;
semilogy(SNRdB, ber_cp,   'bo', 'MarkerSize', 6);
semilogy(SNRdB, ber_nocp, 'rs', 'MarkerSize', 6);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('BER');
legend('QPSK 理论 (AWGN)','有 CP (MMSE 均衡)','无 CP (MMSE 均衡)','Location','southwest');
title('多径信道下 OFDM：有 CP vs 无 CP');

%% 局部函数：QPSK 硬判决解调
function bits = demod_qpsk(Z)
    z = Z(:);
    bits = zeros(2*numel(z), 1);
    bits(1:2:end) = real(z) < 0;
    bits(2:2:end) = imag(z) < 0;
end
