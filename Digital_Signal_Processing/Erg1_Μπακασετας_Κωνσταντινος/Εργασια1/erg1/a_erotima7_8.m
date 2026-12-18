d_sorted = diag(D);
d_sorted = d_sorted(idx); 
lambda_noise = d_sorted(2:end); % Οι M-1 ιδιοτιμές του υπόχωρου θορύβου


sum_EV_noise = zeros(size(w));

for m = 1:(M-1)
    % Υπολογισμός του πολυωνύμου P(M, m) για το m-οστό ιδιοδιάνυσμα θορύβου
    [h, ~] = freqz(V_noise(:, m), 1, w);
    
    % Προσθέτουμε στο άθροισμα το |P(e^{jw})|^2 σταθμισμένο (διαιρεμένο) με την αντίστοιχη ιδιοτιμή
    sum_EV_noise = sum_EV_noise + (1 / lambda_noise(m)) * (abs(h).^2);
end

Q_EV = 1 ./ sum_EV_noise;

figure;
plot(w, 10*log10(Q_EV), 'LineWidth', 2, 'Color', [0.85 0.33 0.1], 'DisplayName', 'EV Spectrum');
hold on;

xline(pi/5, '--r', 'Πραγματικό \omega_1', 'LineWidth', 1.5, 'LabelVerticalAlignment', 'bottom');

grid on;
title(sprintf('Ψευδοφάσμα Eigenvector (Q_{EV}) για M = %d', M));
xlabel('\omega (rad)');
ylabel('Q_{EV} (dB)');
legend('Location', 'best');