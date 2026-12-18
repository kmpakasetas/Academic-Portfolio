%% Ερώτημα 3: Σύγκριση ECC και LK σε High και Low Resolution
clc; clear; close all;

% Ορισμός αρχείων και παραμέτρων
videos = {'video1_low.avi', 'video1_high.avi'}; % [cite: 10]
noi = 50; % Αριθμός επαναλήψεων
levels = 1; 
transform = 'affine';
delta_p_init = [1 0 0; 0 1 0]; 

% Πίνακες για αποθήκευση των PSNR (4 περιπτώσεις x 50 iterations)
all_psnr_ecc = zeros(2, noi);
all_psnr_lk = zeros(2, noi);

for k = 1:length(videos)
    % 1. Φόρτωση Video
    v = VideoReader(videos{k});
    
    % 2. Ανάγνωση πλαισίων (Template=1, Image=40 για μεγάλη παραμόρφωση) [cite: 26, 33]
    temp = double(read(v, 1));
    img = double(read(v, 40)); 
    
    % 3. Εκτέλεση Ευθυγράμμισης [cite: 12]
    fprintf('Επεξεργασία %s...\n', videos{k});
    [res, res_lk, mse, rho, mselk] = ecc_lk_alignment(img, temp, levels, noi, transform, delta_p_init);
    
    % 4. Υπολογισμός PSNR ανά επανάληψη [cite: 30]
    % N=255 για τα επίπεδα του γκρι [cite: 31]
    all_psnr_ecc(k, :) = 10 * log10((255^2) ./ mse); 
    all_psnr_lk(k, :) = 10 * log10((255^2) ./ mselk);
end 

%% Τελικό Γράφημα: Σύγκριση όλων των περιπτώσεων
figure('Name', 'Συγκεντρωτική Σύγκριση PSNR');
hold on;

% Σχεδίαση High Resolution (με έντονες γραμμές)
plot(1:noi, all_psnr_ecc(2, :), 'k', 'LineWidth', 2); % ECC High
plot(1:noi, all_psnr_lk(2, :), 'r', 'LineWidth', 2);  % LK High

% Σχεδίαση Low Resolution (με διακεκομμένες γραμμές για διάκριση)
plot(1:noi, all_psnr_ecc(1, :), 'k--', 'LineWidth', 1.5); % ECC Low
plot(1:noi, all_psnr_lk(1, :), 'r--', 'LineWidth', 1.5);  % LK Low

% Ρυθμίσεις γραφήματος
title('Σύγκριση Σύγκλισης PSNR: High vs Low Resolution');
xlabel('Επαναλήψεις (Iterations)');
ylabel('PSNR (dB)');
grid on;
legend('ECC High (256x256)', 'LK High (256x256)', 'ECC Low (64x64)', 'LK Low (64x64)', 'Location', 'best');