sum_P_noise = zeros(size(w));

for m = 1:(M-1)
    % Υπολογισμός του πολυωνύμου P(M, m) για το m-οστό ιδιοδιάνυσμα θορύβου
    [h, ~] = freqz(V_noise(:, m), 1, w);
    
    % Προσθέτουμε το μέτρο στο τετράγωνο |P(e^{jw})|^2 στο συνολικό άθροισμα
    sum_P_noise = sum_P_noise + (abs(h).^2);
end

% Υπολογισμός του Q_MUSIC 
Q_MUSIC = 1 ./ sum_P_noise;

figure;
plot(w, 10*log10(Q_MUSIC), 'LineWidth', 2, 'Color', [0 0.5 0], 'DisplayName', 'MUSIC Spectrum');
hold on;

xline(pi/5, '--r', 'Πραγματικό \omega_1', 'LineWidth', 1.5, 'LabelVerticalAlignment', 'bottom');

grid on;
title(sprintf('Ψευδοφάσμα MUSIC (Q_{MUSIC}) για M = %d', M));
xlabel('\omega (rad)');
ylabel('Q_{MUSIC} (dB)');
legend('Location', 'best');