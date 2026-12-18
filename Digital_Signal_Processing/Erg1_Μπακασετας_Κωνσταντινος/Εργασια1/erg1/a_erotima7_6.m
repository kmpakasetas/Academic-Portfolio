M = 10; 
RM = R_50(1:M, 1:M);
[V, D] = eig(RM);
[~, idx] = sort(diag(D), 'descend');
V = V(:, idx);
V_noise = V(:, 2:end); % Τα M-1 ιδιοδιανύσματα θορύβου

w = linspace(0, pi, 1000); % Άξονας συχνοτήτων
figure; hold on;

for m = 1:(M-1)
    % Υπολογισμός του πολυωνύμου P(M, m) πάνω στον κύκλο 
    [h, ~] = freqz(V_noise(:, m), 1, w);
    
    Q = 1 ./ (abs(h).^2);
    
    plot(w, 10*log10(Q), 'DisplayName', sprintf('m = %d', m+1));
end

xline(pi/5, '--r', 'Πραγματικό w1', 'LabelVerticalAlignment', 'bottom');
grid on; title(sprintf('Ψευδοφάσματα Q(M, m) για M = %d', M));
xlabel('\omega (rad)'); ylabel('Q (dB)');
legend('Location', 'northeastoutside');