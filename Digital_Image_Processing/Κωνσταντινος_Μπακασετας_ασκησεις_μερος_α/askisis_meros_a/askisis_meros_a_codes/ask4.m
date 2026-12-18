%% ΑΣΚΗΣΗ 4: Αποκατάσταση Εικόνας – (Wiener & inverse filtering)
clear; clc; close all;

%% Μέρος Α: Wiener Filtering



img = imread('new_york.png');
if size(img, 3) == 3
    img = rgb2gray(img); 
end
img = double(img) / 255; 


signal_power = mean(img(:).^2);
target_snr = 10;
noise_variance = signal_power / (10^(target_snr/10));

img_noisy = imnoise(img, 'gaussian', 0, noise_variance);


img_wiener_known = wiener2(img_noisy, [5 5], noise_variance);


img_wiener_unknown = wiener2(img_noisy, [5 5]);

% Υπολογισμός PSNR για ποσοτική σύγκριση
psnr_noisy = psnr(img_noisy, img);
psnr_known = psnr(img_wiener_known, img);
psnr_unknown = psnr(img_wiener_unknown, img);


fprintf('--- ΜΕΡΟΣ Α: WIENER FILTERING METRICS ---\n');
fprintf('PSNR Noisy Image: %.2f dB\n', psnr_noisy);
fprintf('PSNR Wiener (Known Noise Variance): %.2f dB\n', psnr_known);
fprintf('PSNR Wiener (Unknown Noise Variance): %.2f dB\n', psnr_unknown);


figure('Name', 'Meros A: Wiener Filtering', 'NumberTitle', 'off');
subplot(2,2,1); imshow(img); title('Αρχική Εικόνα');
subplot(2,2,2); imshow(img_noisy); title('Θορυβώδης (SNR = 10dB)');
subplot(2,2,3); imshow(img_wiener_known); title(['Wiener (Γνωστός Θόρυβος): ', num2str(psnr_known, '%.2f'), ' dB']);
subplot(2,2,4); imshow(img_wiener_unknown); title(['Wiener (Άγνωστος Θόρυβος): ', num2str(psnr_unknown, '%.2f'), ' dB']);


%% Μέρος Β: Αποσυνέλιξη

if exist('psf', 'file') == 6
    img_blurred = psf(img);
else
    error('Το αρχείο psf.p δεν βρέθηκε στον τρέχοντα φάκελο!');
end

[M, N] = size(img);
impulse_img = zeros(M, N);
impulse_img(1, 1) = 1; 
h_psf = psf(impulse_img); 

% Υπολογισμός της απόκρισης συχνότητας (H) μέσω του 2D-FFT
H_freq = fft2(h_psf);

thresholds = [0, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1];
mse_values = zeros(size(thresholds));
Y_freq = fft2(img_blurred); 

saved_images = cell(length(thresholds), 1);

for t = 1:length(thresholds)
    T = thresholds(t);
    H_inv = zeros(M, N);
    
    % Εφαρμογή κατωφλίου στο συχνοτικό πεδίο
    for u = 1:M
        for v = 1:N
            if abs(H_freq(u,v)) > T
                H_inv(u,v) = 1 / H_freq(u,v);
            else
                H_inv(u,v) = 0; 
            end
        end
    end
    
    % Ανάκτηση εικόνας στο πεδίο του χώρου
    X_recon_freq = Y_freq .* H_inv;
    img_recon = real(ifft2(X_recon_freq));
    saved_images{t} = img_recon;
    
    % Υπολογισμός MSE
    mse_values(t) = mean((img(:) - img_recon(:)).^2);
end

fprintf('\n--- ΜΕΡΟΣ Β: INVERSE FILTERING MSE VALUES ---\n');
for t = 1:length(thresholds)
    fprintf('Threshold = %g -> MSE = %.6f\n', thresholds(t), mse_values(t));
end

figure('Name', 'Meros B: Analysis and Metrics', 'NumberTitle', 'off');
subplot(1,2,1); 
imshow(log(1 + abs(fftshift(H_freq))), []); 
title('Απόκριση Συχνότητας |H(u,v)| (Log Scale)');

subplot(1,2,2); 
plot(thresholds, mse_values, 'r-o', 'LineWidth', 2); grid on;
xlabel('Κατώφλι (Threshold)'); ylabel('Mean Squared Error (MSE)');
title('Καμπύλη MSE ως προς το Κατώφλι');

figure('Name', 'Meros B: Deconvolution Results', 'NumberTitle', 'off');
subplot(1,2,1); imshow(img_blurred); title('Θολωμένη Εικόνα (psf)');

% Εμφάνιση του αποτελέσματος για T = 1e-3 (3ο στοιχείο του πίνακα)
subplot(1,2,2); imshow(saved_images{3}, []); title('Αποκατεστημένη (Threshold = 10^{-3})');