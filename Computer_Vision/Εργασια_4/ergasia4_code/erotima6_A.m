%% Ερώτημα 6: Απόδοση υπό την παρουσία Προσθετικού Θορύβου (Στατιστική Μελέτη)
clear all; close all; clc;

% 1. Προετοιμασία Δεδομένων
v = VideoReader('video1_high.avi'); % [cite: 10]
img_orig = double(read(v, 15));     % Πλαίσιο στόχος
temp_orig = double(read(v, 1));      % Πλαίσιο αναφοράς

% 2. Παράμετροι
num_trials = 100; % 100 επαναλήψεις ανά περίπτωση 
noi = 15;         % Επαναλήψεις αλγορίθμου ανά πείραμα
levels = 1;
transform = 'affine';
delta_p_init = [1 0 0; 0 1 0]; % [cite: 28]

% Ορισμός επιπέδων θορύβου από την εκφώνηση
gauss_vars = [4, 8, 12]; % σ^2 για Γκαουσιανό [cite: 43]
unif_params = [6^(1/3), 12^(1/3), 18^(1/3)]; % α για Ομοιόμορφο [cite: 44]

fprintf('--- ΕΝΑΡΞΗ ΠΕΙΡΑΜΑΤΩΝ (100 επαναλήψεις ανά στάθμη) ---\n');

%% ΠΕΙΡΑΜΑΤΑ ΓΚΑΟΥΣΙΑΝΟΥ ΘΟΡΥΒΟΥ
for sigma2 = gauss_vars
    avg_psnr_ecc = 0;
    avg_psnr_lk = 0;
    
    for t = 1:num_trials
        % Προσθήκη N(0, sigma^2) [cite: 42, 43]
        noise_img = sqrt(sigma2) * randn(size(img_orig));
        noise_temp = sqrt(sigma2) * randn(size(temp_orig));
        
        [~, ~, mse, ~, mselk] = ecc_lk_alignment(img_orig + noise_img, temp_orig + noise_temp, levels, noi, transform, delta_p_init);
        
        avg_psnr_ecc = avg_psnr_ecc + 20*log10(255/mse(end));
        avg_psnr_lk = avg_psnr_lk + 20*log10(255/mselk(end));
    end
    fprintf('Gaussian Noise (var=%d): Avg ECC = %.2f dB, Avg LK = %.2f dB\n', sigma2, avg_psnr_ecc/num_trials, avg_psnr_lk/num_trials);
end

%% ΠΕΙΡΑΜΑΤΑ ΟΜΟΙΟΜΟΡΦΟΥ ΘΟΡΥΒΟΥ
for a = unif_params
    avg_psnr_ecc = 0;
    avg_psnr_lk = 0;
    
    for t = 1:num_trials
        % Προσθήκη U[-a, a] [cite: 42, 44]
        noise_img = (2*a * rand(size(img_orig)) - a);
        noise_temp = (2*a * rand(size(temp_orig)) - a);
        
        [~, ~, mse, ~, mselk] = ecc_lk_alignment(img_orig + noise_img, temp_orig + noise_temp, levels, noi, transform, delta_p_init);
        
        avg_psnr_ecc = avg_psnr_ecc + 20*log10(255/mse(end));
        avg_psnr_lk = avg_psnr_lk + 20*log10(255/mselk(end));
    end
    fprintf('Uniform Noise (a=%.2f): Avg ECC = %.2f dB, Avg LK = %.2f dB\n', a, avg_psnr_ecc/num_trials, avg_psnr_lk/num_trials);
end