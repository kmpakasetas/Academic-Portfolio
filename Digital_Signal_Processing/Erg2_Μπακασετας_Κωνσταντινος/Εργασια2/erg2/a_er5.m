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
    U = U'; % Μετατροπή σε 10000x100
    [rows, cols] = size(U);
end

M = rows; % 10000
K = cols; % 100
fprintf('Διαστάσεις πίνακα U: %d (Μήκος Σήματος) x %d (Υλοποιήσεις)\n', M, K);


fprintf('Εκτίμηση του μητρώου συνδιασπορών Cuu...\n');

% Υπολογισμός με βάση τον ορισμό (μηδενική μέση τιμή)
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

U_hat = Q_P * C_P;   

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

M = size(Cuu, 1); % M = 100

% Ορισμός της διασποράς του θορύβου (sigma_W^2)
% Επιλέγουμε μια αισθητή τιμή (π.χ. 15) για να φανεί καθαρά στο γράφημα
sigma_W2 = 15; 

% Δημιουργία του λευκού Γκαουσιανού θορύβου W
% Ο θόρυβος έχει τις ίδιες διαστάσεις με το σήμα U (100 x 100000)
% Πολλαπλασιάζουμε με sqrt(sigma_W2) για να έχει τη σωστή διασπορά
W = sqrt(sigma_W2) * randn(size(U));

% Υπολογισμός του πραγματικού σφάλματος για κάθε P πειραματικά
exp_total_errors = zeros(M, 1);
theor_total_errors = zeros(M, 1);

for P = 1:M
    Q_P = Q(:, 1:P);
    
    % Προβολή στο ενθόρυβο κανάλι 
    % Ο θόρυβος προστίθεται πάνω στα P κανάλια μετάδοσης: C_noisy = C + W_chan
    C = Q_P' * U;
    W_chan = Q_P' * W; 
    C_noisy = C + W_chan;
    
    Y_hat = Q_P * C_noisy;
    
    % Πραγματικό σφάλμα μετάδοσης: E = Y_hat - U
    E_noisy = Y_hat - U;
    exp_total_errors(P) = mean(sum(E_noisy.^2, 1));
    
    % Θεωρητικό συνολικό σφάλμα
    theor_total_errors(P) = sum(lambdas(P+1:end)) + P * sigma_W2;
end

% Εύρεση του βέλτιστου P (εκεί που ελαχιστοποιείται το σφάλμα)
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