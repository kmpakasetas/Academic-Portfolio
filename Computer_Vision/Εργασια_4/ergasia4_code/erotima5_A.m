%% ΑΣΚΗΣΗ: ΘΕΜΑΤΑ ΥΠΟΛΟΓΙΣΤΙΚΗΣ ΟΡΑΣΗΣ ΚΑΙ ΓΡΑΦΙΚΗΣ
% ΜΕΡΟΣ Α - Ερώτημα 5: Ρωμαλεότητα (Scenario 3: Distorted Both)

clear all; close all; clc;

% 1. Φόρτωση Δεδομένων
try
    v = VideoReader('video1_high.avi'); % Φόρτωση ακολουθίας [cite: 10]
    img_orig = double(read(v, 15));     % Το πλαίσιο-στόχος (Image) 
    temp_orig = double(read(v, 1));      % Το πλαίσιο-πρότυπο (Template) [cite: 26]
catch
    error('Το αρχείο video1_high.avi δεν βρέθηκε.');
end

% 2. Παράμετροι Φωτομετρικής Παραμόρφωσης 
alpha = 1.3;  % Contrast (Αντίθεση)
beta = 50;    % Brightness (Φωτεινότητα)
% --- ΣΕΝΑΡΙΟ 1: Παραμόρφωση μόνο στο Template  ---
% template = alpha * temp_orig + beta;
% image = img_orig;
% desc = 'Scenario 1: Distorted Template';

% --- ΣΕΝΑΡΙΟ 2: Παραμόρφωση μόνο στο Image  ---
% template = temp_orig;
% image = alpha * img_orig + beta;
% desc = 'Scenario 2: Distorted Image';
% --- ΣΕΝΑΡΙΟ 3: Παραμόρφωση και στο Template και στο Image  ---
template = alpha * temp_orig + beta;
image = alpha * img_orig + beta;
desc = 'Distorted Both (Template & Image)';

% Clipping τιμών στο εύρος [0, 255] για ρεαλιστικά επίπεδα γκρι
template(template > 255) = 255; template(template < 0) = 0;
image(image > 255) = 255;       image(image < 0) = 0;

% 3. Παράμετροι Αλγορίθμου
noi = 40;               % Αριθμός επαναλήψεων [cite: 10]
levels = 1;             % Ένα επίπεδο ανάλυσης [cite: 10]
transform = 'affine';   % Μετασχηματισμοί συγγένειας [cite: 27]
delta_p_init = [1 0 0; 0 1 0]; % Αρχικοποίηση βάσει εκφώνησης [cite: 28]

% 4. Κλήση της συνάρτησης (ecc_lk_alignment) [cite: 12]
fprintf('Εκτέλεση πειράματος: %s...\n', desc);
[res, res_lk, mse, rho, mselk] = ecc_lk_alignment(image, template, levels, noi, transform, delta_p_init);

% 5. Υπολογισμός PSNR (dB) [cite: 30]
% Ο τύπος είναι PSNR = 10 * log10(N^2 / MSE) [cite: 30]
psnr_ecc = 20 * log10(255 ./ mse);
psnr_lk = 20 * log10(255 ./ mselk);

% 6. Γραφική Παράσταση 
figure('Name', 'Question 5 - Scenario 3');
plot(psnr_ecc, 'k-o', 'LineWidth', 1.5, 'MarkerSize', 4); hold on;
plot(psnr_lk, 'r--s', 'LineWidth', 1.5, 'MarkerSize', 4);
grid on;
title(['Σύγκριση PSNR: ', desc]);
xlabel('Επαναλήψεις (Iterations)');
ylabel('PSNR (dB)');
legend('ECC (Robust)', 'Lucas-Kanade (Sensitive)');

% Εμφάνιση Τελικών Τιμών
fprintf('--- Τελικά Αποτελέσματα ---\n');
fprintf('Τελικό PSNR ECC: %.2f dB\n', psnr_ecc(end));
fprintf('Τελικό PSNR LK: %.2f dB\n', psnr_lk(end));