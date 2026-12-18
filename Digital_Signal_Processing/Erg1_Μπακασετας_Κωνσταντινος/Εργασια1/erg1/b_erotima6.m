clear; clc; close all;

Rxx = [6,                    1.92705 - 4.58522i,  -3.42705 - 3.49541i;
       1.92705 + 4.58522i,   6,                    1.92705 - 4.58522i;
       -3.42705 + 3.49541i,  1.92705 + 4.58522i,   6];

M = 3;

[U, S] = eig(Rxx);
eigenvalues = diag(S);

% Φθίνουσα ταξινόμηση
[eigenvalues, idx] = sort(eigenvalues, 'descend');
U = U(:, idx);

sigma_W2 = eigenvalues(end); 

u3 = U(:, end);
u3_norm = u3 / u3(1);
poly_coeffs = u3_norm.'; 
complex_roots = roots(poly_coeffs);
w_est = sort(angle(complex_roots));

%% Υπολογισμός Πλατών μέσω του Γενικού Γραμμικού Συστήματος
r0 = Rxx(1,1);
r1_complex = Rxx(1,2);

P_signal_total = r0 - sigma_W2; 
b_vector = [P_signal_total; imag(r1_complex)];

M_system = [1, 1;
            -sin(w_est(1)), -sin(w_est(2))];

A_squared = M_system \ b_vector;

A1 = sqrt(A_squared(1));
A2 = sqrt(A_squared(2));

fprintf('--- ΙΔΙΟΤΙΜΕΣ --- \n');
fprintf('λ_1 = %.4f\nλ_2 = %.4f\nλ_3 = %.4f\n---------------- \n\n', eigenvalues(1), eigenvalues(2), eigenvalues(3));
fprintf('Διασπορά Θορύβου (σ_W^2) = %.4f\n\n', sigma_W2);
fprintf('--- ΕΚΤΙΜΗΣΗ ΣΥΧΝΟΤΗΤΩΝ --- \n');
fprintf('ω_1 = %.4f rad/sample (ή π/3)\n', w_est(1));
fprintf('ω_2 = %.4f rad/sample (ή 0.4*π)\n', w_est(2));
fprintf('--------------------------- \n\n');
fprintf('--- ΕΚΤΙΜΗΣΗ ΠΛΑΤΩΝ --- \n');
fprintf('|A_1| = %.4f (Θεωρητικά √2)\n', A1);
fprintf('|A_2| = %.4f (Θεωρητικά √3)\n', A2);
fprintf('----------------------- \n\n');

%% Σχεδίαση Ψευδοφάσματος Pisarenko
w_scan = linspace(0, 2*pi, 2000);
P_inv = zeros(size(w_scan));

for k = 1:length(w_scan)
    z = exp(1i * w_scan(k));
    P_w = polyval(poly_coeffs, z); 
    P_inv(k) = 1 / (abs(P_w)^2); 
end

figure('Color', [1 1 1]);
plot(w_scan/pi, 10*log10(P_inv), 'Color', [0 0.4470 0.7410], 'LineWidth', 2);
hold on;
plot(w_est/pi, interp1(w_scan/pi, 10*log10(P_inv), w_est/pi), 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 8);
grid on; box on; xlim([0 2]);
xlabel('Συχνότητα (\times\pi rad/sample)', 'FontWeight', 'bold');
ylabel('Ισχύς Ψευδοφάσματος P_{inv}(e^{j\omega}) (dB)', 'FontWeight', 'bold');
title('Αντίστροφο Πολυώνυμο μεθόδου Pisarenko P_{inv}(e^{j\omega})', 'FontWeight', 'bold');