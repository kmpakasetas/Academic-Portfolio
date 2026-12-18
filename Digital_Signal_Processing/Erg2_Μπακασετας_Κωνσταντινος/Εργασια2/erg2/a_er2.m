clear; clc; close all;

fprintf('Φόρτωση δεδομένων U.mat...\n');
data = load('U.mat');

if isfield(data, 'U')
    U = data.U;
else
    fields = fieldnames(data);
    U = data.(fields{1});
end


[rows, cols] = size(U);
if rows == 100 && cols == 10000
    U = U'; % Μετατροπή σε 10000x100
    [rows, cols] = size(U);
end

M = rows; % 10000
K = cols; % 100
fprintf('Διαστάσεις πίνακα U: %d (Μήκος Σήματος) x %d (Υλοποιήσεις)\n', M, K);


fprintf('Εκτίμηση του μητρώου συνδιασπορών Cuu...\n');

% Υπολογισμός με βάση τον ορισμό (μηδενική μέση τιμή)
Cuu = (1 / K) * (U * U'); 



fprintf('Το μητρώο Cuu υπολογίστηκε επιτυχώς με διαστάσεις %dx%d.\n', size(Cuu,1), size(Cuu,2));
figure;
imagesc(Cuu);
colorbar;
title('Εκτίμηση Μητρώου Συνδιασπορών C_{uu}');
xlabel('Δείγματα Σήματος');
ylabel('Δείγματα Σήματος');