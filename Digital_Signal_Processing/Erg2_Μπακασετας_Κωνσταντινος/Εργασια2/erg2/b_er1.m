fprintf('\n--- Εκτέλεση Ερωτήματος 1 ---\n');

K = 1000;             % Αριθμός υλοποιήσεων 
N = 10000;            % Μήκος κάθε υλοποίησης
n = (0:N-1)';         % Διάνυσμα χρονικών δειγμάτων 
sigma_W2 = 0.1;       % Ισχύς/Διασπορά του λευκού θορύβου


X = zeros(N, K);      
U_clean = zeros(N, K); % Πίνακας για το καθαρό σήμα 

% Παραγωγή των Κ υλοποιήσεων με Loop
rng('default'); 
fprintf('Δημιουργία %d υλοποιήσεων στοχαστικής διαδικασίας...\n', K);

for k = 1:K
    % α. Παραγωγή τυχαίας φάσης ομοιόμορφα κατανεμημένης στο [0, 2*pi)
    phi_k = 2 * pi * rand(); 
    
    % β. Υπολογισμός του καθαρού ημιτονικού σήματος για την υλοποίηση k
    U_clean(:, k) = sin((2 * pi / 1000) * n + phi_k);
    
    % γ. Παραγωγή λευκού Γκαουσιανού θορύβου με διασπορά 0.1
    W = sqrt(sigma_W2) * randn(N, 1);
    
    % δ. Σύνθεση της ενθόρυβης στοχαστικής διαδικασίας X(n)
    X(:, k) = U_clean(:, k) + W;
end

fprintf('Η παραγωγή των δεδομένων ολοκληρώθηκε επιτυχώς.\n');

%% --- ΕΜΦΑΝΙΣΗ ΥΛΟΠΟΙΗΣΕΩΝ ---
fprintf('Δημιουργία γραφημάτων για τις υλοποιήσεις...\n');

num_samples_to_plot = 2000;
t_plot = n(1:num_samples_to_plot);

figure;

subplot(2, 1, 1);
plot(t_plot, U_clean(1:num_samples_to_plot, 1), 'LineWidth', 1.5); hold on;
plot(t_plot, U_clean(1:num_samples_to_plot, 2), 'LineWidth', 1.5);
plot(t_plot, U_clean(1:num_samples_to_plot, 3), 'LineWidth', 1.5);
grid on;
title('Καθαρή Διαδικασία U(n) (3 ενδεικτικές υλοποιήσεις με τυχαία φάση)');
xlabel('Χρονικά Δείγματα (n)');
ylabel('Πλάτος');
legend('Υλοποίηση 1', 'Υλοποίηση 2', 'Υλοποίηση 3');

subplot(2, 1, 2);
plot(t_plot, X(1:num_samples_to_plot, 1), 'LineWidth', 1); hold on;
plot(t_plot, X(1:num_samples_to_plot, 2), 'LineWidth', 1);
plot(t_plot, X(1:num_samples_to_plot, 3), 'LineWidth', 1);
grid on;
title('Ενθόρυβη Στοχαστική Διαδικασία X(n) = U(n) + W(n)');
xlabel('Χρονικά Δείγματα (n)');
ylabel('Πλάτος');
legend('Ενθόρυβη 1', 'Ενθόρυβη 2', 'Ενθόρυβη 3');

set(gcf, 'Position', [100, 100, 800, 600]);