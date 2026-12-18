clear; clc; close all;

N = 100;              % Αριθμός υλοποιήσεων
M_total = 51;         % Μήκος δειγμάτων
w1 = pi/5;            % Συχνότητα
A_abs = 3*sqrt(2);    % Πλάτος
sigma_w2_true = 0.5;   

X_total = zeros(N, M_total); 

% 2. Δημιουργία των 100 υλοποιήσεων 
for i = 1:N
    phi = -pi + (2*pi)*rand(1); 
    n = 0:M_total-1;
    S = A_abs * exp(1j*(w1*n + phi)); 
    W = sqrt(sigma_w2_true/2) * (randn(1, M_total) + 1j*randn(1, M_total)); 
    X_total(i, :) = S + W; 
end

% Εκτίμηση στοχαστικής μέσης τιμής
mean_est = mean(X_total, 1); 

% Εκτίμηση μητρώου αυτοσυσχέτισης Rxx μεγέθους 50x50 
X_subset = X_total(:, 1:50);
R_50 = (X_subset' * X_subset) / N; 


fprintf('--- Αποτελέσματα Ερωτήματος 7 ---\n');

fprintf('\nΕκτίμηση Στοχαστικής Μέσης Τιμής (πρώτα 5 δείγματα):\n');
disp(mean_est(1:5));

fprintf('\nΠάνω αριστερά τμήμα (3x3) του Μητρώου Αυτοσυσχέτισης R_50:\n');
disp(R_50(1:3, 1:3));

figure;
plot(abs(mean_est), 'LineWidth', 1.5);
title('Μέτρο της Εκτιμώμενης Στοχαστικής Μέσης Τιμής');
xlabel('Δείγμα n'); ylabel('|mean(X)|');
grid on;