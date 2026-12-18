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

Cxx = (1 / K) * (X_sub * X_sub');
fprintf('Το μητρώο Cxx εκτιμήθηκε επιτυχώς με διαστάσεις %dx%d.\n', size(Cxx,1), size(Cxx,2));

[Q_eigen, L_eigen] = eig(Cxx);
lambdas_eigen = diag(L_eigen);


[max_lambda, max_idx] = max(lambdas_eigen);
h_opt = Q_eigen(:, max_idx); % Αυτό είναι το βέλτιστο ιδιοφίλτρο μας!

fprintf('Η μέγιστη ιδιοτιμή είναι λ_max = %f\n', max_lambda);
fprintf('Το βέλτιστο ιδιοφίλτρο h (ιδιοδιάνυσμα q_max) υπολογίστηκε.\n');

Y_filtered = zeros(size(X));

for k = 1:K

    Y_filtered(:, k) = filter(h_opt, 1, X(:, k));
end
fprintf('Το φιλτράρισμα και των %d υλοποιήσεων ολοκληρώθηκε.\n', K);

%% --- ΕΡΩΤΗΜΑ 3 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 3 (Μέρος 2) ---\n');

figure('Name', 'Μητρώο Cxx και Ιδιοφίλτρο', 'Position', [100, 100, 1000, 450]);

subplot(1, 2, 1);
imagesc(Cxx);
colorbar;
title('α. Εκτίμηση του Μητρώου Συνδιασπορών C_{xx}');
xlabel('Δείγματα (Lag)'); ylabel('Δείγματα (Lag)');

subplot(1, 2, 2);
stem(0:M_filter-1, h_opt, 'filled', 'LineWidth', 1.5);
grid on;
title('β. Κρουστική Απόκριση Βέλτιστου Ιδιοφίλτρου h(n)');
xlabel('Δείγματα (n)'); ylabel('Πλάτος Συντελεστών');


samples_mesh = 500; 

figure('Name', 'Τρισδιάστατη Απεικόνιση Διαδικασιών', 'Position', [150, 150, 1100, 500]);


subplot(1, 2, 1);
mesh(1:K, 0:samples_mesh-1, X(1:samples_mesh, :));
title('γ. Όλες οι υλοποιήσεις της ενθόρυβης διαδικασίας');
xlabel('Αριθμός Υλοποίησης (k)'); ylabel('Χρονικά Δείγματα (n)'); zlabel('Πλάτος');
view(-37.5, 30); 

subplot(1, 2, 2);
mesh(1:K, 0:samples_mesh-1, Y_filtered(1:samples_mesh, :));
title('δ. Όλες οι υλοποιήσεις της αποθορυβοποιημένης διαδικασίας');
xlabel('Αριθμός Υλοποίησης (k)'); ylabel('Χρονικά Δείγματα (n)'); zlabel('Πλάτος');
view(-37.5, 30);


mean_X = mean(X, 2);
mean_Y = mean(Y_filtered, 2);

figure('Name', 'Μέση Διαδικασία', 'Position', [200, 200, 800, 500]);
plot(n(1:samples_mesh), mean_X(1:samples_mesh), 'r', 'LineWidth', 1); hold on;
plot(n(1:samples_mesh), mean_Y(1:samples_mesh), 'b', 'LineWidth', 2);
grid on;
title('ε. Σύγκριση Μέσης Διαδικασίας (Ensemble Average)');
xlabel('Χρονικά Δείγματα (n)'); ylabel('Πλάτος');
legend('Μέση Ενθόρυβη Διαδικασία', 'Μέση Αποθορυβοποιημένη Διαδικασία');

%% --- ΕΡΩΤΗΜΑ 4 (Μελέτη για K = 10, 50, 100) ---
fprintf('\n--- Εκτέλεση Ερωτήματος 4 (Μέρος 2) ---\n');

K_values = [10, 50, 100];
M_filter = 100;
N_samples = 10000;

figure('Name', 'Σύγκριση Φίλτρων για διάφορα Κ', 'Position', [100, 100, 1200, 400]);

for idx_K = 1:length(K_values)
    K_current = K_values(idx_K);
    
    X_sub_K = X(1:M_filter, 1:K_current);
    
    Cxx_current = (1 / K_current) * (X_sub_K * X_sub_K');
    
    
    [Q_k, L_k] = eig(Cxx_current);
    lambdas_k = diag(L_k);
    [~, max_idx_k] = max(lambdas_k);
    h_k = Q_k(:, max_idx_k); 
    
    subplot(1, 3, idx_K);
    stem(0:M_filter-1, h_k, 'filled');
    grid on;
    title(['Κρουστική Απόκριση για K = ' num2str(K_current)]);
    xlabel('Δείγματα (n)'); ylabel('Πλάτος h(n)');
    ylim([-0.25, 0.25]); % Σταθερό όριο για εύκολη σύγκριση
end

%% --- ΕΡΩΤΗΜΑ 6 ---
fprintf('\n--- Εκτέλεση Ερωτήματος 6 (Μέρος 2) ---\n');

% Παράμετροι Νέας Προσομοίωσης
K_new = 1000;       % 1000 υλοποιήσεις
N_new = 5000;       % Μήκος κάθε υλοποίησης
M_filter_new = 50;  % Τάξη του νέου ιδιοφίλτρου

% Σχεδίαση του LTI Γεννήτορα: Ένα FIR φίλτρο Κινητού Μέσου Όρου (Moving Average)
% Αυτό το σύστημα θα χρωματίσει τον λευκό θόρυβο για να φτιάξει την U(n)
h_generator = [0.2, 0.4, 0.5, 0.4, 0.2]; 

% Παραγωγή των στοχαστικών διαδικασιών U(n) και W(n)
U_new = zeros(N_new, K_new);
X_new = zeros(N_new, K_new);
sigma_W2_new = 0.15; 

rng('shuffle'); 

for k = 1:K_new
   
    input_white = randn(N_new, 1); 
    
    % Παραγωγή της WSS διαδικασίας U(n) μέσω του LTI συστήματος
    U_new(:, k) = filter(h_generator, 1, input_white);
    
    % Παραγωγή του προσθετικού λευκού θορύβου W(n) καναλιού
    W_channel = sqrt(sigma_W2_new) * randn(N_new, 1);
    
    % Συνολική ενθόρυβη διαδικασία X(n)
    X_new(:, k) = U_new(:, k) + W_channel;
end
fprintf('Η παραγωγή των νέων στοχαστικών διαδικασιών ολοκληρώθηκε.\n');

% Εκτίμηση του νέου Μητρώου Συνδιασπορών Cxx
X_sub_new = X_new(1:M_filter_new, :);
Cxx_new = (1 / K_new) * (X_sub_new * X_sub_new');

% Υπολογισμός του Νέου Βέλτιστου Ιδιοφίλτρου
[Q_new, L_new] = eig(Cxx_new);
lambdas_new = diag(L_new);
[~, max_idx_new] = max(lambdas_new);
h_opt_new = Q_new(:, max_idx_new);

% Φιλτράρισμα των νέων υλοποιήσεων
Y_new = zeros(size(X_new));
for k = 1:K_new
    Y_new(:, k) = filter(h_opt_new, 1, X_new(:, k));
end
fprintf('Το νέο ιδιοφίλτρο εφαρμόστηκε με επιτυχία.\n');

samples_to_mesh = 300;
figure('Name', 'Ερώτημα 6: Νέα Διαδικασία', 'Position', [100, 100, 1100, 500]);

subplot(1, 2, 1);
mesh(1:K_new, 0:samples_to_mesh-1, X_new(1:samples_to_mesh, :));
title('α. Νέα Ενθόρυβη Διαδικασία X(n) (Έξοδος LTI + Θόρυβος)');
xlabel('Υλοποίηση (k)'); ylabel('Δείγματα (n)'); zlabel('Πλάτος');
view(-37.5, 30);

subplot(1, 2, 2);
mesh(1:K_new, 0:samples_to_mesh-1, Y_new(1:samples_to_mesh, :)); % <-- ΕΔΩ ΔΙΟΡΘΩΘΗΚΕ ΣΕ samples_to_mesh
title('β. Αποθορυβοποιημένη Διαδικασία με το νέο Ιδιοφίλτρο');
xlabel('Υλοποίηση (k)'); ylabel('Δείγματα (n)'); zlabel('Πλάτος');
view(-37.5, 30);