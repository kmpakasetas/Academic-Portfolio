clear; clc; close all;

fprintf('Φόρτωση δεδομένων U.mat...\n');
data = load('U.mat');


if isfield(data, 'U')
    U = data.U;
else
    
    fields = fieldnames(data);
    U = data.(fields{1});
end


[rows, cols] = size(U);
if rows == 100 && cols == 10000
    U = U';
    [rows, cols] = size(U);
end

M = rows; % 10000
K = cols; % 100
fprintf('Διαστάσεις πίνακα U: %d (Μήκος Σήματος) x %d (Υλοποιήσεις)\n', M, K);


fprintf('Εκτίμηση του μητρώου συνδιασπορών Cuu...\n');

Cuu = (1 / K) * (U * U'); 

fprintf('Το μητρώο Cuu υπολογίστηκε επιτυχώς με διαστάσεις %dx%d.\n', size(Cuu,1), size(Cuu,2));
figure;
imagesc(Cuu);
colorbar;
title('Εκτίμηση Μητρώου Συνδιασπορών C_{uu}');
xlabel('Δείγματα Σήματος');
ylabel('Δείγματα Σήματος');

%% --- ΕΡΩΤΗΜΑ 3 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 3 ---\n');


[Q, L_matrix] = eig(Cuu);

lambdas = diag(L_matrix);

[lambdas, idx] = sort(lambdas, 'descend');
Q = Q(:, idx); 


M = size(Cuu, 1); 
P = 30;           

theor_error = sum(lambdas(P+1:end));

Q_P = Q(:, 1:P);     
C_P = Q_P' * U;      

U_hat = Q_P * C_P;   % Διάσταση: 100 x 100000

E = U - U_hat;

exp_error = mean(sum(E.^2, 1));

fprintf('Για P = %d:\n', P);
fprintf('Θεωρητικό Σφάλμα (Άθροισμα παραλειπόμενων ιδιοτιμών): %f\n', theor_error);
fprintf('Πειραματικό Σφάλμα (Μέση Ενέργεια πραγματικού σφάλματος): %f\n', exp_error);
fprintf('Απόλυτη Διαφορά: %e\n', abs(theor_error - exp_error));

%% --- ΕΡΩΤΗΜΑ 4 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 4 ---\n');

M = size(Cuu, 1); % M = 100
relative_errors = zeros(M, 1);

total_energy = sum(lambdas);

for P = 1:M
    truncation_error = sum(lambdas(P+1:end)); 
    
    relative_errors(P) = truncation_error / total_energy;
end

figure;
plot(1:M, relative_errors, 'b-', 'LineWidth', 2);
grid on;
title('Σχετικό Σφάλμα Μετάδοσης συναρτήσει του P (Αθόρυβο Κανάλι)');
xlabel('Πλήθος Ιδιοδιανυσμάτων (P)');
ylabel('Σχετικό Σφάλμα');
xlim([1, M]);
ylim([0, 1]); 

%% --- ΕΡΩΤΗΜΑ 5 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 5 ---\n');

M = size(Cuu, 1); 

sigma_W2 = 15; 

W = sqrt(sigma_W2) * randn(size(U));

exp_total_errors = zeros(M, 1);
theor_total_errors = zeros(M, 1);

for P = 1:M
    Q_P = Q(:, 1:P);
    
    C = Q_P' * U;
    W_chan = Q_P' * W; 
    C_noisy = C + W_chan;
    
   
    Y_hat = Q_P * C_noisy;
    
    E_noisy = Y_hat - U;
    exp_total_errors(P) = mean(sum(E_noisy.^2, 1));
    
    theor_total_errors(P) = sum(lambdas(P+1:end)) + P * sigma_W2;
end

[min_err, best_P] = min(exp_total_errors);
fprintf('Η διασπορά θορύβου που επιλέχθηκε είναι σ_W^2 = %d\n', sigma_W2);
fprintf('Το βέλτιστο P που ελαχιστοποιεί το συνολικό σφάλμα είναι το P = %d\n', best_P);

figure;
plot(1:M, exp_total_errors, 'r-', 'LineWidth', 2); hold on;
plot([1, M], [M*sigma_W2, M*sigma_W2], 'k--', 'LineWidth', 1.5); 
plot(best_P, min_err, 'go', 'MarkerSize', 10, 'LineWidth', 2);

grid on;
title(['Συνολικό Σφάλμα σε Ενθόρυβο Κανάλι (\sigma_W^2 = ' num2str(sigma_W2) ')']);
xlabel('Πλήθος Ιδιοδιανυσμάτων (P)');
ylabel('Συνολικό Σφάλμα \mathbb{E}\{||E||_2^2\}');
legend('Σφάλμα με Συμπίεση P', 'Σφάλμα Χωρίς Συμπίεση (P=M)', 'Βέλτιστο P', 'Location', 'Best');
xlim([1, M]);

%% --- ΕΡΩΤΗΜΑ 6 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 6 ---\n');

% Καθορισμός του σταθερού P που βρήκαμε (P_opt = 75)
P_fixed = 75; 
Q_P = Q(:, 1:P_fixed);

% Υπολογισμός της συνολικής ισχύος του σήματος (Signal Power)
% Είναι το άθροισμα όλων των ιδιοτιμών του Cuu
signal_power = sum(lambdas);


SNR_dB = [60, 30, 20, 15, 10, 5, 0, -5]; 
num_snr = length(SNR_dB);

rel_errors_snr = zeros(num_snr, 1);

for i = 1:num_snr
    % Μετατροπή του SNR από dB σε φυσική κλίμακα
    snr_linear = 10^(SNR_dB(i) / 10);
    
    % Υπολογισμός της απαιτούμενης διασποράς θορύβου ανά δείγμα:
    % sigma_W^2 = P_signal_mean / SNR
    sigma_W2_current = (signal_power / M) / snr_linear;
    
    % Παραγωγή λευκού Γκαουσιανού θορύβου για αυτή τη διασπορά
    W_current = sqrt(sigma_W2_current) * randn(size(U));
    
    % Μετάδοση μέσω του καναλιού με συμπίεση (Προβολή + Θόρυβος)
    C = Q_P' * U;
    W_chan = Q_P' * W_current;
    C_noisy = C + W_chan;
    
    % Ανακατασκευή του σήματος στην έξοδο
    Y_hat = Q_P * C_noisy;
    
    % Υπολογισμός πραγματικού συνολικού σφάλματος
    E_noisy = Y_hat - U;
    exp_total_err = mean(sum(E_noisy.^2, 1));
    
    % Σχετικό σφάλμα μετάδοσης (διαίρεση με τη συνολική ενέργεια του αρχικού σήματος)
    rel_errors_snr(i) = exp_total_err / signal_power;
end

figure;
plot(SNR_dB, rel_errors_snr, 'r-o', 'LineWidth', 2, 'MarkerFaceColor', 'r');
set(gca, 'XDir', 'reverse'); 
grid on;

title(['Σχετικό Σφάλμα Μετάδοσης συναρτήσει του SNR (για P = ' num2str(P_fixed) ')']);
xlabel('Signal-to-Noise Ratio (SNR) σε dB \rightarrow (Φθίνον SNR)');
ylabel('Σχετικό Σφάλμα Μετάδοσης');

disp('Πίνακας Αποτελεσμάτων SNR vs Σχετικού Σφάλματος:');
for i = 1:num_snr
    if i == 1
        fprintf('SNR: Αθόρυβο (~%d dB) -> Σχετικό Σφάλμα: %f\n', SNR_dB(i), rel_errors_snr(i));
    else
        fprintf('SNR: %d dB -> Σχετικό Σφάλμα: %f\n', SNR_dB(i), rel_errors_snr(i));
    end
end