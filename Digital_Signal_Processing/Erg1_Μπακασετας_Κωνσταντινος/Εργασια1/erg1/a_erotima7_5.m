N = 100;        
M_max = 50;     % Μέγιστη διάσταση
A = 3*sqrt(2);  % Πλάτος
w1 = pi/5;      % Συχνότητα
sigma_w2 = 0.5; % Διασπορά θορύβου

R_50 = zeros(M_max, M_max); 

for i = 1:N
    phi = (2*pi)*rand - pi; 
    n = (0:M_max-1)';
    % Δημιουργία σήματος με θόρυβο
    x = A * exp(1j*(w1*n + phi)) + sqrt(sigma_w2/2)*(randn(M_max,1) + 1j*randn(M_max,1));
    % Συσσώρευση αυτοσυσχέτισης
    R_50 = R_50 + (x * x');
end
R_50 = R_50 / N; % Μέσος όρος

M_vals = [10, 20, 30, 40, 50]; 

fprintf('\n==================================================\n');
fprintf('       ΕΡΩΤΗΜΑ 7.5: ΕΚΤΙΜΗΣΗ ΜΕΣΩ K-MEANS\n');
fprintf('==================================================\n');

for M = M_vals
    RM = R_50(1:M, 1:M);
    [V, D] = eig(RM);
    [~, idx] = sort(diag(D), 'descend');
    V = V(:, idx);
    V_noise = V(:, 2:end); 

 all_roots = [];
    for m = 1:(M-1)
        r = roots(V_noise(:, m));
        % Βρίσκουμε τη ρίζα του πολυωνύμου που είναι η πιο κοντινή στον κύκλο
        [~, best_idx] = min(abs(abs(r) - 1));
        all_roots = [all_roots; r(best_idx)];
    end
    
    % το kmeans έχει μόνο Μ-1 "καλές" ρίζες να διαχειριστεί
    points = [real(all_roots), imag(all_roots)];
    [idx_k, C] = kmeans(points, 1, 'Replicates', 5); 
    
    z_final = C(1,1) + 1j*C(1,2);
    w_est_kmeans = abs(angle(z_final));

    fprintf('Για M = %2d: Εκτιμώμενο w1 (kmeans) = %.4f rad (Πραγματικό: 0.6283)\n', M, w_est_kmeans);
end