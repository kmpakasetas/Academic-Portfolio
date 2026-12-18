clear; clc; close all;

%% Παράμετροι Προσομοίωσης
N = 100;                 
M_max = 50;              
P = 5;                   
sigma_W2_true = 0.5;     
A_true = 1 ./ (2.^((1:P)-1)); % Πλάτη: [1, 0.5, 0.25, 0.125, 0.0625]
n = (0:M_max-1)';
w_scan = linspace(0, pi, 1000);

%% ΕΡΩΤΗΜΑ 8.α:
w_a = [0.2*pi, 0.4*pi, 0.5*pi, 0.75*pi, 0.88*pi];
X_a = zeros(M_max, N);

for j = 1:N
    sig = zeros(M_max, 1);
    for i = 1:P
        phi = -pi + 2*pi*rand();
        sig = sig + A_true(i) * exp(1i * (w_a(i) * n + phi));
    end
    noise = sqrt(sigma_W2_true / 2) * (randn(M_max, 1) + 1i * randn(M_max, 1));
    X_a(:, j) = sig + noise;
end
R_a_total = (X_a * X_a') / N;

% loop για M=10 και M=50 
for M = [10, 50]
    R_M = R_a_total(1:M, 1:M);
    [U, S, ~] = svd(R_M);
    lambdas = diag(S);
    U_N = U(:, P+1:end);
    
    Q_MUSIC = zeros(size(w_scan)); Q_EV = zeros(size(w_scan));
    for k = 1:length(w_scan)
        e = exp(-1i * w_scan(k) * (0:M-1)');
        Q_MUSIC(k) = 1 / (norm(U_N' * e)^2);
        
        proj_EV = sum((abs(U(:, P+1:end)' * e).^2) ./ lambdas(P+1:end));
        Q_EV(k) = 1 / proj_EV;
    end
    
    figure('Name', ['8a - M = ' num2str(M)], 'Color', [1 1 1]);
    subplot(2,1,1); plot(w_scan/pi, 10*log10(Q_MUSIC), 'LineWidth', 1.5, 'Color', [0 0.4 0.7]);
    hold on; for sf = w_a, xline(sf/pi, '--r'); end; grid on;
    title(['MUSIC Spectrum - 8.\alpha (M = ' num2str(M) ')']); ylabel('Magnitude (dB)');
    subplot(2,1,2); plot(w_scan/pi, 10*log10(Q_EV), 'LineWidth', 1.5, 'Color', [0.8 0.2 0.2]);
    hold on; for sf = w_a, xline(sf/pi, '--r'); end; grid on;
    title(['EV Spectrum - 8.\alpha (M = ' num2str(M) ')']); xlabel('Συχνότητα (\times\pi rad/sample)'); ylabel('Magnitude (dB)');
end

%% ΕΡΩΤΗΜΑ 8.β:
% Φέρνουμε τη 2η και 3η συχνότητα σε εξαιρετικά κοντινή απόσταση (0.40π και 0.42π)
w_b = [0.2*pi, 0.4*pi, 0.42*pi, 0.75*pi, 0.88*pi]; 
X_b = zeros(M_max, N);

for j = 1:N
    sig = zeros(M_max, 1);
    for i = 1:P
        phi = -pi + 2*pi*rand();
        sig = sig + A_true(i) * exp(1i * (w_b(i) * n + phi));
    end
    noise = sqrt(sigma_W2_true / 2) * (randn(M_max, 1) + 1i * randn(M_max, 1));
    X_b(:, j) = sig + noise;
end
R_b_total = (X_b * X_b') / N;

M = 50;
R_M_b = R_b_total(1:M, 1:M);
[U, S, ~] = svd(R_M_b); lambdas = diag(S);
U_N_b = U(:, P+1:end);

Q_MUSIC_b = zeros(size(w_scan)); Q_EV_b = zeros(size(w_scan));
for k = 1:length(w_scan)
    e = exp(-1i * w_scan(k) * (0:M-1)');
    Q_MUSIC_b(k) = 1 / (norm(U_N_b' * e)^2);
    
    proj_EV = sum((abs(U(:, P+1:end)' * e).^2) ./ lambdas(P+1:end));
    Q_EV_b(k) = 1 / proj_EV;
end

figure('Name', '8b - Ρωμαλεότητα M = 50', 'Color', [1 1 1]);
subplot(2,1,1); plot(w_scan/pi, 10*log10(Q_MUSIC_b), 'LineWidth', 1.5, 'Color', [0 0.5 0.3]);
hold on; for sf = w_b, xline(sf/pi, '--r'); end; grid on;
title('MUSIC Spectrum - 8.\beta (Κοντινές Συχνότητες, M = 50)'); ylabel('Magnitude (dB)');
subplot(2,1,2); plot(w_scan/pi, 10*log10(Q_EV_b), 'LineWidth', 1.5, 'Color', [0.6 0.2 0.6]);
hold on; for sf = w_b, xline(sf/pi, '--r'); end; grid on;
title('EV Spectrum - 8.\beta (Κοντινές Συχνότητες, M = 50)'); xlabel('Συχνότητα (\times\pi rad/sample)'); ylabel('Magnitude (dB)');