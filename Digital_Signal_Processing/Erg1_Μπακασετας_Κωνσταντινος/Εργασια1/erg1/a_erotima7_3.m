M_vals = [2, 10, 20, 30, 40, 50];
sigma_w2_est = m1; 

fprintf('\n==================================================\n');
fprintf('       ΕΡΩΤΗΜΑ 7.3: ΕΚΤΙΜΗΣΗ ΠΛΑΤΟΥΣ ΣΗΜΑΤΟΣ\n');
fprintf('==================================================\n');
fprintf('Πραγματικό Πλάτος |A|: %.4f\n\n', 3*sqrt(2));

for M = M_vals
    % Επιλογή υπο-μητρώου και ιδιοανάλυση
    RM = R_50(1:M, 1:M);
    lambdas = sort(eig(RM), 'descend');
    L_max = lambdas(1);
    
   
    A1_sq_est = (L_max - sigma_w2_est) / M;
    A1_abs_est = sqrt(A1_sq_est);
    
    fprintf('Για M = %2d: Εκτιμώμενο |A1| = %.4f\n', M, A1_abs_est);
end