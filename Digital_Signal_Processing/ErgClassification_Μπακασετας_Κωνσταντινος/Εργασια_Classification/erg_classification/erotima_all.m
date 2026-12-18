clear;
clc;
close all;

% Σταθεροποίηση της γεννήτριας τυχαίων αριθμών για επαναληψιμότητα
rng(1); 

%% ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ & ΑΡΧΙΚΟΠΟΙΗΣΗ
if exist('data.mat', 'file')
    file_contents = load('data.mat');
    var_names = fieldnames(file_contents);
    X = file_contents.(var_names{1}); 
    fprintf('Το αρχείο φορτώθηκε επιτυχώς! Μεταβλητή: "%s"\n', var_names{1});
else
    error('Το αρχείο data.mat δεν βρέθηκε στον τρέχοντα φάκελο!');
end

% Εξασφάλιση μορφής N x 2 (200 γραμμές, 2 στήλες)
if size(X, 1) < size(X, 2)
    X = X';
end

N = size(X, 1); 
K = 2;          

true_labels = [ones(100, 1); 2*ones(100, 1)]; 

colors = ['b', 'r'];


%% ΜΕΡΟΣ Α: K-MEANS ΣΤΙΣ 2 ΔΙΑΣΤΑΣΕΙΣ (2D)
fprintf('\n--- Εκτέλεση K-means στο 2D επίπεδο ---\n');

idx_2d = kmeans(X, K, 'Replicates', 5);
idx_2d = idx_2d(:);

% Εύρεση της βέλτιστης αντιστοίχισης ομάδων
error_case1 = sum(idx_2d ~= true_labels);              
inverted_labels_2d = 3 - idx_2d;                       
error_case2 = sum(inverted_labels_2d ~= true_labels);   

if error_case1 < error_case2
    final_idx_2d = idx_2d;
    min_error_2d = error_case1;
else
    final_idx_2d = inverted_labels_2d;
    min_error_2d = error_case2;
end

error_rate_2d = (min_error_2d / N) * 100;
fprintf('Σφάλμα 2D K-means: %d από τα %d σημεία (%.2f%%)\n', min_error_2d, N, error_rate_2d);


%% ΜΕΡΟΣ Β: ΑΥΞΗΣΗ ΔΙΑΣΤΑΣΗΣ ΜΕ ΤΕΧΝΗΤΟ ΤΡΟΠΟ (3D)
fprintf('\n--- Εκτέλεση K-means στον 3D χώρο ---\n');

% Χρήση της μυστικής πληροφορίας: Υπολογισμός του κέντρου της 1ης ομάδας
centro_omadas_1 = mean(X(1:100, :)); 

% Η τετραγωνική απόσταση από το κέντρο της μάζας
Z = (X(:,1) - centro_omadas_1(1)).^2 + (X(:,2) - centro_omadas_1(2)).^2;

% Κανονικοποίηση (Standardization) της Z 
% Φέρνει τη Z στην ίδια κλίμακα μεγέθους με τις X1, X2 ώστε ο K-means να τις υπολογίσει ισότιμα
Z_scaled = (Z - mean(Z)) / std(Z);

X_3d = [X, Z_scaled];

% Εκτέλεση K-means στα 3D δεδομένα
idx_3d = kmeans(X_3d, K, 'Replicates', 5);
idx_3d = idx_3d(:);

% Εύρεση της βέλτιστης αντιστοίχισης ομάδων για το 3D
error_3d_case1 = sum(idx_3d ~= true_labels);
inverted_labels_3d = 3 - idx_3d;
error_3d_case2 = sum(inverted_labels_3d ~= true_labels);

if error_3d_case1 < error_3d_case2
    final_idx_3d = idx_3d;
    min_error_3d = error_3d_case1;
else
    final_idx_3d = inverted_labels_3d;
    min_error_3d = error_3d_case2;
end

error_rate_3d = (min_error_3d / N) * 100;
fprintf('Σφάλμα 3D K-means: %d από τα %d σημεία (%.2f%%)\n', min_error_3d, N, error_rate_3d);


%% ΜΕΡΟΣ Γ: ΟΠΤΙΚΟΠΟΙΗΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ (PLOTS)
figure(1);
hold on;
for i = 1:N
    % Τελεία = Πραγματική Ομάδα
    plot(X(i,1), X(i,2), '.', 'Color', colors(true_labels(i)), 'MarkerSize', 14);
    % Κύκλος = Απόφαση του 2D K-means
    plot(X(i,1), X(i,2), 'o', 'Color', colors(final_idx_2d(i)), 'MarkerSize', 8, 'LineWidth', 1.5);
end
title(['Αποτελέσματα 2D K-means (Σφάλμα: ' num2str(error_rate_2d) '%)']);
xlabel('Συντεταγμένη X1'); ylabel('Συντεταγμένη X2');
grid on; axis equal;
hold off;

figure(2);
hold on;
for i = 1:N
    % Τελεία = Πραγματική Ομάδα
    plot(X(i,1), X(i,2), '.', 'Color', colors(true_labels(i)), 'MarkerSize', 14);
    % Κύκλος = Απόφαση του 3D K-means
    plot(X(i,1), X(i,2), 'o', 'Color', colors(final_idx_3d(i)), 'MarkerSize', 8, 'LineWidth', 1.5);
end
title(['Αποτελέσματα 3D K-means (Σφάλμα: ' num2str(error_rate_3d) '%)']);
xlabel('Συντεταγμένη X1'); ylabel('Συντεταγμένη X2');
grid on; axis equal;
hold off;

fprintf('\nΗ σχεδίαση των διαγραμμάτων ολοκληρώθηκε!\n');