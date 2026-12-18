%% --- ΕΡΩΤΗΜΑ 1 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 1 (Μέρος 2) ---\n');

K = 1000;             % Αριθμός υλοποιήσεων (K = 1000)
N = 10000;            % Μήκος κάθε υλοποίησης
n = (0:N-1)';         % Διάνυσμα χρονικών δειγμάτων (στήλη 10000x1)
sigma_W2 = 0.1;       % Ισχύς/Διασπορά του λευκού θορύβου


X = zeros(N, K);      
U_clean = zeros(N, K); 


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

%% --- ΕΜΦΑΝΙΣΗ ΥΛΟΠΟΙΗΣΕΩΝ (ΕΡΩΤΗΜΑ 1) ---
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

%% --- ΕΡΩΤΗΜΑ 2 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 2 (Μέρος 2) ---\n');

M_filter = 100; 

X_sub = X(1:M_filter, :); 

% Υπολογισμός του δειγματικού μητρώου συνδιασπορών
Cxx = (1 / K) * (X_sub * X_sub');
fprintf('Το μητρώο Cxx εκτιμήθηκε επιτυχώς με διαστάσεις %dx%d.\n', size(Cxx,1), size(Cxx,2));

% Υπολογισμός Ιδιοτιμών και Ιδιοδιανυσμάτων του Cxx
[Q_eigen, L_eigen] = eig(Cxx);
lambdas_eigen = diag(L_eigen);

% Εύρεση του βέλτιστου ιδιοφίλτρου h
% Το βέλτιστο φίλτρο (h*) είναι το ιδιοδιάνυσμα που αντιστοιχεί στη μέγιστη ιδιοτιμή
[max_lambda, max_idx] = max(lambdas_eigen);
h_opt = Q_eigen(:, max_idx); 

fprintf('Η μέγιστη ιδιοτιμή είναι λ_max = %f\n', max_lambda);
fprintf('Το βέλτιστο ιδιοφίλτρο h (ιδιοδιάνυσμα q_max) υπολογίστηκε.\n');


Y_filtered = zeros(size(X));

for k = 1:K
    Y_filtered(:, k) = filter(h_opt, 1, X(:, k));
end
fprintf('Το φιλτράρισμα και των %d υλοποιήσεων ολοκληρώθηκε.\n', K);