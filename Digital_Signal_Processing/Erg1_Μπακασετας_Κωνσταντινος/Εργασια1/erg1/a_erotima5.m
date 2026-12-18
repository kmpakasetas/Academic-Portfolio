Rxx = [3, 2*(1-j); 
       2*(1+j), 3];

M = size(Rxx, 1); % Μέγεθος μητρώου (M=2)

% Ιδιοανάλυση του μητρώου 
[V, D] = eig(Rxx); 

% Οι ιδιοτιμές βρίσκονται στη διαγώνιο του D. 
% eig() επιστρέφει τις ιδιοτιμές σε αύξουσα σειρά.
lambda_min = D(1,1); 
lambda_max = D(2,2); 

sigma_w2_est = lambda_min;

A1_squared_est = (1/M) * (lambda_max - lambda_min);
A1_abs_est = sqrt(A1_squared_est);

e_max = V(:, 2); 

% Κανονικοποίηση ώστε το πρώτο στοιχείο να είναι 1 
e_max_norm = e_max / e_max(1);

% Υπολογισμός συχνότητας από το δεύτερο στοιχείο 
w1_est = -imag(log(e_max_norm(2))); 

fprintf('--- Αποτελέσματα Ερωτήματος 5 ---\n');
fprintf('Διασπορά Θορύβου (sigma_w^2): %.4f\n', sigma_w2_est);
fprintf('Πλάτος Σήματος (|A1|): %.4f\n', A1_abs_est);
fprintf('Συχνότητα (w1): %.4f rad (ή %.2f*pi)\n', w1_est, w1_est/pi);