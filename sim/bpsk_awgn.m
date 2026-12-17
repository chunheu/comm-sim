% sim/bpsk_awgn.m  BPSK over AWGN: simulated BER vs theoretical Q(sqrt(2*Eb/N0))
clear; clc; close all;

N       = 1e6;            % 每个 SNR 仿真比特数（统计 1e-4 量级误码需要）
EbN0_dB = 0:1:8;          % Eb/N0 取值 (dB)
ber_sim = zeros(size(EbN0_dB));

for k = 1:numel(EbN0_dB)
    bits  = randi([0 1], N, 1);
    s     = 2*bits - 1;                       % BPSK: 0->-1, 1->+1, 符号能量 Eb = 1
    sigma = sqrt(1/(2*10^(EbN0_dB(k)/10)));   % 实噪声方差 N0/2 = 1/(2*EbN0)
    r     = s + sigma*randn(N,1);             % 过 AWGN 信道
    ber_sim(k) = mean((r > 0) ~= bits);       % 硬判决并统计误码
end

ber_theory = 0.5*erfc(sqrt(10.^(EbN0_dB/10)));   % Q(sqrt(2Eb/N0))

figure;
semilogy(EbN0_dB, ber_sim, 'o', EbN0_dB, ber_theory, '-', 'LineWidth', 1.2);
grid on; xlabel('E_b/N_0 (dB)'); ylabel('BER');
legend('Simulation','Theoretical','Location','southwest');
title('BPSK over AWGN');
