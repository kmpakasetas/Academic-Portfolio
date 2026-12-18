%% ΑΣΚΗΣΗ 3: Αποθορυβοποίηση εικόνας 
clear; clc; close all;


data = load('tiger.mat');
var_names = fieldnames(data);
img_orig = double(data.(var_names{1}));


if max(img_orig(:)) > 1
    img_orig = img_orig / 255;
end

fprintf('=======================================================\n');
fprintf('        ΑΠΟΤΕΛΕΣΜΑΤΑ ΠΟΣΟΤΙΚΩΝ ΜΕΤΡΙΚΩΝ (PSNR)         \n');
fprintf('=======================================================\n');

%% --- Ερώτημα 1: Προσθήκη Λευκού Gaussian Θορύβου (SNR = 15dB) ---
signal_power = mean(img_orig(:).^2);
target_snr = 15;
variance_gaussian = signal_power / (10^(target_snr/10));
img_noise_A = imnoise(img_orig, 'gaussian', 0, variance_gaussian);


%% --- Ερώτημα 2: Φιλτράρισμα Gaussian Θορύβου & Μεγέθη Kernel ---
fprintf('\n[Ερωτήματα 1 & 2: Μόνο Gaussian Θόρυβος 15dB]\n');
fprintf('PSNR Αρχικής Θορυβώδους Εικόνας: %.2f dB\n', psnr(img_noise_A, img_orig));

kernels = [3, 5];

img_A_filtered_avg3 = imfilter(img_noise_A, fspecial('average', [3 3]), 'replicate');
img_A_filtered_med3 = medfilt2(img_noise_A, [3 3]);

for i = 1:2
    N = kernels(i);
    % Moving Average Φίλτρο
    h_avg = fspecial('average', [N N]);
    filtered_avg = imfilter(img_noise_A, h_avg, 'replicate');
    fprintf('-> Φίλτρο Κινούμενου Μέσου %dx%d: %.2f dB\n', N, N, psnr(filtered_avg, img_orig));
    
    % Median Φίλτρο
    filtered_med = medfilt2(img_noise_A, [N N]);
    fprintf('-> Φίλτρο Διαμέσου %dx%d: %.2f dB\n', N, N, psnr(filtered_med, img_orig));
end


%% --- Ερώτημα 3: Προσθήκη Κρουστικού Θορύβου (Salt & Pepper 20%) & Φιλτράρισμα ---
img_noise_B = imnoise(img_orig, 'salt & pepper', 0.20);

fprintf('\n[Ερώτημα 3: Μόνο Κρουστικός Θόρυβος 20%%]\n');
fprintf('PSNR Αρχικής Θορυβώδους Εικόνας: %.2f dB\n', psnr(img_noise_B, img_orig));


img_B_filtered_avg3 = imfilter(img_noise_B, fspecial('average', [3 3]), 'replicate');
img_B_filtered_med3 = medfilt2(img_noise_B, [3 3]);

for i = 1:2
    N = kernels(i);
    % Moving Average Φίλτρο
    h_avg = fspecial('average', [N N]);
    filtered_avg = imfilter(img_noise_B, h_avg, 'replicate');
    fprintf('-> Φίλτρο Κινούμενου Μέσου %dx%d: %.2f dB\n', N, N, psnr(filtered_avg, img_orig));
    
    % Median Φίλτρο
    filtered_med = medfilt2(img_noise_B, [N N]);
    fprintf('-> Φίλτρο Διαμέσου %dx%d: %.2f dB\n', N, N, psnr(filtered_med, img_orig));
end


%% --- Ερώτημα 4: Προσθήκη Μικτού Θορύβου & Διαδοχική Εφαρμογή Φίλτρων ---
img_noise_C = imnoise(img_noise_A, 'salt & pepper', 0.20);

fprintf('\n[Ερώτημα 4: Μικτός Θόρυβος (Gaussian 15dB + Κρουστικός 20%%)]\n');
fprintf('PSNR Αρχικής Θορυβώδους Εικόνας: %.2f dB\n', psnr(img_noise_C, img_orig));

% Moving Average 3x3 -> Median 3x3
res_avg_med = medfilt2(imfilter(img_noise_C, fspecial('average', [3 3]), 'replicate'), [3 3]);
fprintf('-> Διαδοχική Σειρά 1 (Average 3x3 -> Median 3x3): %.2f dB\n', psnr(res_avg_med, img_orig));

% Median 3x3 -> Moving Average 3x3
res_med_avg = imfilter(medfilt2(img_noise_C, [3 3]), fspecial('average', [3 3]), 'replicate');
fprintf('-> Διαδοχική Σειρά 2 (Median 3x3 -> Average 3x3): %.2f dB\n', psnr(res_med_avg, img_orig));


%% --- Ερωτήματα 5, 6 & 7: Απεικόνιση & Ποιοτική Σύγκριση Αποτελεσμάτων ---

figure('Name', 'Ερωτήματα 5-7: Ποιοτική Σύγκριση Φίλτρων (Kernel 3x3)', 'NumberTitle', 'off');

subplot(2,3,1); imshow(img_noise_A); title('Α: Gaussian Noise');
subplot(2,3,2); imshow(img_A_filtered_avg3); title('Α: Φιλτράρισμα με Average 3x3');
subplot(2,3,3); imshow(img_A_filtered_med3); title('Α: Φιλτράρισμα με Median 3x3');

subplot(2,3,4); imshow(img_noise_B); title('Β: Impulse Noise');
subplot(2,3,5); imshow(img_B_filtered_avg3); title('Β: Φιλτράρισμα με Average 3x3');
subplot(2,3,6); imshow(img_B_filtered_med3); title('Β: Φιλτράρισμα με Median 3x3');


figure('Name', 'Ερώτημα 4 & 7: Διαδοχική Εφαρμογή στον Μικτό Θόρυβο', 'NumberTitle', 'off');

subplot(1,3,1); imshow(img_noise_C); title('Γ: Μικτός Θόρυβος');
subplot(1,3,2); imshow(res_avg_med); title('Σειρά 1: Average -> Median');
subplot(1,3,3); imshow(res_med_avg); title('Σειρά 2: Median -> Average');