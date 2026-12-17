% sim/ofdm_ideal.m  OFDM 第一步：QPSK + IFFT/CP/FFT，无信道
clear; clc; close all;

%% 参数
N     = 64;         % 子载波数
Ncp   = 16;         % 循环前缀长度
Nsym  = 2000;       % OFDM 符号数
Nbits = N*2*Nsym;   % 总比特数（每个子载波 QPSK 带 2 bit）

%% 发端
bits = randi([0 1], Nbits, 1);
b2   = reshape(bits, 2, []).';                          % 每行 2 bit 一组
sym  = (1 - 2*b2(:,1) + 1j*(1 - 2*b2(:,2))) / sqrt(2);  % QPSK 映射：0->+1, 1->-1
X    = reshape(sym, N, Nsym);                           % 每列一个 OFDM 符号的子载波符号

x    = ifft(X, N) * sqrt(N);                            % IFFT 到时间，乘 sqrt(N) 保功率
x_cp = [x(end-Ncp+1:end, :); x];                        % 加 CP：末尾 Ncp 个样点复制到开头

%% 收端（理想信道）
y       = x_cp(Ncp+1:end, :);                           % 去 CP
Y       = fft(y, N) / sqrt(N);                          % FFT 回频域，抵消 sqrt(N)
sym_hat = reshape(Y, [], 1);

%% 解调：实部、虚部分别过零判决
bits_hat        = zeros(Nbits, 1);
bits_hat(1:2:end) = real(sym_hat) < 0;
bits_hat(2:2:end) = imag(sym_hat) < 0;

ber = mean(bits_hat ~= bits);
fprintf('OFDM 理想信道 BER = %.4e（%d/%d 比特错误）\n', ber, sum(bits_hat~=bits), Nbits);

%% 图 1：一个 OFDM 符号的时域波形（含 CP）
figure;
t = 0:length(x_cp(:,1))-1;
plot(t, real(x_cp(:,1)), 'LineWidth', 1); hold on;
plot(t, imag(x_cp(:,1)), 'LineWidth', 1);
xline(Ncp-0.5, '--k');
xlim([0 N+Ncp]); grid on;
xlabel('样点序号'); ylabel('幅度');
legend('I 路','Q 路','CP 结束位置');
title('一个 OFDM 符号的时域波形');

%% 图 2：接收端 QPSK 星座图
figure;
plot(real(sym_hat), imag(sym_hat), 'o', 'MarkerSize', 3); hold on;
plot([-1 1 1 -1 -1]/sqrt(2), [-1 -1 1 1 -1]/sqrt(2), 'kx', 'MarkerSize', 10, 'LineWidth', 1.5);
axis equal; grid on; xlim([-1.5 1.5]); ylim([-1.5 1.5]);
xlabel('同相分量 I'); ylabel('正交分量 Q');
title('接收端 QPSK 星座图');
legend('接收符号','理想星座点','Location','best');
