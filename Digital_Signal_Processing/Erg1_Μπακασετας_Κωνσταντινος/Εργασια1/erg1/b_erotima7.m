clear; clc; close all;

%% Παράμετροι Θεωρητικού Μοντέλου
P = 5; % 5 μιγαδικά εκθετικά
w_true = [0.2*pi, 0.4*pi, 0.5*pi, 0.75*pi, 0.88*pi]; 
A_true = 1 ./ (2.^((1:P)-1)); 
sigma_W2_true = 0.5;

% μια σειρά από τιμές για το N (πλήθος υλοποιήσεων) για τη σύγκλιση
N_values = [10, 50, 100, 500, 1000, 5000];
M_values = [10, 30, 50]; % Διαφορετικά μεγέθη παρατήρησης M

figure('Color', [1 1 1]);

%% Προσομοίωση για διάφορα M και N
for m_idx = 1:length(M_values)
    M = M_values(m_idx);
    
    R_true = zeros(M, M);
    for i = 1:P
        e = exp(-1i * w_true(i) * (0:M-1)');
        R_true = R_true + (A_true(i)^2) * (e * e');
    end
    R_true = R_true + sigma_W2_true * eye(M); % Προσθήκη θεωρητικού θορύβου
    
    error_fro = zeros(size(N_values));
    
    for n_idx = 1:length(N_values)
        N = N_values(n_idx);
        
        % Δημιουργία N υλοποιήσεων μήκους M
        X = zeros(M, N);
        n_axis = (0:M-1)';
        
        for j = 1:N
            signal = zeros(M, 1);
            for i = 1:P
                phi = -pi + 2*pi*rand(); % Τυχαία ανεξάρτητη φάση
                signal = signal + A_true(i) * exp(1i * (w_true(i) * n_axis + phi));
            end
            noise = sqrt(sigma_W2_true / 2) * (randn(M, 1) + 1i * randn(M, 1));
            X(:, j) = signal + noise;
        end
        
        R_est = (X * X') / N;
        
        % Υπολογισμός του σφάλματος προσέγγισης με τη νόρμα Frobenius
        error_fro(n_idx) = norm(R_true - R_est, 'fro') / norm(R_true, 'fro');
    end
    
    plot(N_values, error_fro, '-o', 'LineWidth', 1.8, 'DisplayName', ['M = ' num2str(M)]);
    hold on;
end

grid on; box on;
set(gca, 'XScale', 'log'); % Λογαριθμική κλίμακα στο N για καθαρή οπτικοποίηση της σύγκλισης
xlabel('Αριθμός Υλοποιήσεων (N) - Λογαριθμική Κλίμακα', 'FontWeight', 'bold');
ylabel('Σχετικό Σφάλμα Εκτίμησης Μητρώου (Frobenius Norm)', 'FontWeight', 'bold');
title('Θεμελίωση του Νόμου των Μεγάλων Αριθμών στην Εκτίμηση του R_{XX}', 'FontWeight', 'bold');
legend('Location', 'Best');

fprintf('Το πείραμα ολοκληρώθηκε. Παρατηρήστε πώς το σφάλμα εκτίμησης μειώνεται εκθετικά καθώς το N αυξάνεται.\n');