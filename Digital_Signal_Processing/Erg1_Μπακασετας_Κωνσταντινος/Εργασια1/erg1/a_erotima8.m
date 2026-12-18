% =========================================================================
% Ερώτημα 8: Μελέτη για διαφορετικές τιμές της ισχύος του θορύβου (sigma^2_W)
% =========================================================================
clearvars -except R_50; % Κρατάμε μόνο τα αρχικά δεδομένα αν χρειάζεται
clc;

% Σταθερές παραμέτροι του προβλήματος (από Ερώτημα 7)
N = 100;            % Αριθμός υλοποιήσεων
M_total = 51;       % Μήκος δειγμάτων ανά υλοποίηση
M = 10;             % Μέγεθος υπομητρώου προς εξέταση
w1 = pi/5;          % Πραγματική συχνότητα σήματος
A1 = 3*sqrt(2);     % Πλάτος σήματος
w = linspace(0, pi, 1000); % Άξονας συχνοτήτων για τα ψευδοφάσματα

% Ορίζουμε τις δύο διαφορετικές τιμές θορύβου προς εξέταση
sigma2_values = [0.05, 5.0]; 
labels = {'Υψηλό SNR (\sigma_W^2 = 0.05)', 'Χαμηλό SNR (\sigma_W^2 = 5.0)'};

for i = 1:length(sigma2_values)
    current_sigma2 = sigma2_values(i);
    
    % --- 1. Δημιουργία των Ν υλοποιήσεων του σήματος ---
    X = zeros(M_total, N);
    n_axis = (0:M_total-1)';
    
    for j = 1:N
        phi = -pi + 2*pi*rand(); % Τυχαία φάση ομοιόμορφα κατανεμημένη στο [-pi, pi]
        % Λευκός Γκαουσιανός Θόρυβος με την τρέχουσα διασπορά
        W = sqrt(current_sigma2/2) * (randn(M_total, 1) + j*randn(M_total, 1)); 
        % Σύνθεση στοχαστικής διαδικασίας
        X(:, j) = A1 * exp(1i * (w1 * n_axis + phi)) + W;
    end
    
    % --- 2. Εκτίμηση Μητρώου Αυτοσυσχέτισης μεγέθους M x M ---
    % Υπολογισμός του πλήρους πίνακα R μεγέθους 50x50 από τις υλοποιήσεις
    R_estimated_full = (X(1:50, :) * X(1:50, :)') / N;
    RM = R_estimated_full(1:M, 1:M); % Απομόνωση του υπομητρώου M x M
    
    % --- 3. Ιδιοανάλυση και Ταξινόμηση ---
    [V, D] = eig(RM);
    [d_sorted, idx] = sort(diag(D), 'descend');
    V = V(:, idx);
    
    V_noise = V(:, 2:end);       % Τα M-1 ιδιοδιανύσματα θορύβου
    lambda_noise = d_sorted(2:end); % Οι M-1 ιδιοτιμές θορύβου
    
    % --- 4. Υπολογισμός Ψευδοφασμάτων MUSIC και EV ---
    sum_P_noise = zeros(size(w));
    sum_EV_noise = zeros(size(w));
    
    for m = 1:(M-1)
        [h, ~] = freqz(V_noise(:, m), 1, w);
        sum_P_noise = sum_P_noise + (abs(h).^2);
        sum_EV_noise = sum_EV_noise + (1 / lambda_noise(m)) * (abs(h).^2);
    end
    
    Q_MUSIC = 1 ./ sum_P_noise;
    Q_EV = 1 ./ sum_EV_noise;
    
    % --- 5. Σχεδίαση Αποτελεσμάτων ---
    figure('Name', labels{i}, 'NumberTitle', 'off');
    
    % Σχεδίαση MUSIC
    subplot(2,1,1);
    plot(w, 10*log10(Q_MUSIC), 'LineWidth', 2, 'Color', [0 0.5 0]);
    hold on;
    xline(w1, '--r', 'Πραγματικό \omega_1', 'LineWidth', 1.5, 'LabelVerticalAlignment', 'bottom');
    grid on;
    title(['MUSIC Spectrum - ', labels{i}]);
    xlabel('\omega (rad)'); ylabel('Q_{MUSIC} (dB)');
    
    % Σχεδίαση EV
    subplot(2,1,2);
    plot(w, 10*log10(Q_EV), 'LineWidth', 2, 'Color', [0.85 0.33 0.1]);
    hold on;
    xline(w1, '--r', 'Πραγματικό \omega_1', 'LineWidth', 1.5, 'LabelVerticalAlignment', 'bottom');
    grid on;
    title(['Eigenvector (EV) Spectrum - ', labels{i}]);
    xlabel('\omega (rad)'); ylabel('Q_{EV} (dB)');
end