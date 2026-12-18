%% ΑΣΚΗΣΗ 5: Συμπίεση Εικόνας με Block-based 2D-DCT
clear; clc; close all;

img = imread('board.png');
if size(img, 3) == 3
    img = rgb2gray(img); 
end
img = double(img) / 255; 

[M, N] = size(img);
M_new = floor(M/32)*32;
N_new = floor(N/32)*32;
img = img(1:M_new, 1:N_new);

r_values = 5:5:50; 
mse_zonal = zeros(size(r_values));
mse_thresh = zeros(size(r_values));

idx_10 = find(r_values == 10);
idx_25 = find(r_values == 25);
idx_50 = find(r_values == 50);

img_zonal_10 = zeros(size(img)); img_zonal_25 = zeros(size(img)); img_zonal_50 = zeros(size(img));
img_thresh_10 = zeros(size(img)); img_thresh_25 = zeros(size(img)); img_thresh_50 = zeros(size(img));

%% --- Κύριος Υπολογισμός για κάθε Ποσοστό r ---
for k = 1:length(r_values)
    r = r_values(k) / 100; 
    
    recon_zonal = zeros(size(img));
    recon_thresh = zeros(size(img));
    
    % Τεμαχισμός και επεξεργασία ανά block 32x32
    for i = 1:32:M_new
        for j = 1:32:N_new
            % Αποκοπή του τρέχοντος block 32x32
            block = img(i:i+31, j:j+31);
            
            % Εφαρμογή 2D-DCT στο block
            block_dct = dct2(block);
            
            %% ΜΕΘΟΔΟΣ 1: Zonal Coding (Ζωνική επιλογή)
            % Κρατάμε τους συντελεστές που βρίσκονται στην πάνω-αριστερή γωνία (χαμηλές συχνότητες)
            % με βάση ένα σταθερό γεωμετρικό σχήμα/ζώνη.
            block_zonal = zeros(32, 32);
            
            diag_limit = round(r * (32 + 32)); 
            for u = 1:32
                for v = 1:32
                    if (u + v) <= diag_limit
                        block_zonal(u,v) = block_dct(u,v);
                    end
                end
            end
            recon_zonal(i:i+31, j:j+31) = idct2(block_zonal);
            
            %% ΜΕΘΟΔΟΣ 2: Threshold Coding (Μέθοδος Κατωφλίου)
            % Κρατάμε το ποσοστό r των συντελεστών με το μεγαλύτερο απόλυτο πλάτος, 
            % ανεξάρτητα από τη θέση τους στο block.
            abs_block = abs(block_dct(:));
            sorted_abs = sort(abs_block, 'descend');
            cutoff_idx = max(1, round(r * length(sorted_abs)));
            T = sorted_abs(cutoff_idx);
            
            block_thresh = block_dct;
            block_thresh(abs(block_thresh) < T) = 0;
            recon_thresh(i:i+31, j:j+31) = idct2(block_thresh);
        end
    end
    
    mse_zonal(k) = mean((img(:) - recon_zonal(:)).^2);
    mse_thresh(k) = mean((img(:) - recon_thresh(:)).^2);
    
    if k == idx_10
        img_zonal_10 = recon_zonal; img_thresh_10 = recon_thresh;
    elseif k == idx_25
        img_zonal_25 = recon_zonal; img_thresh_25 = recon_thresh;
    elseif k == idx_50
        img_zonal_50 = recon_zonal; img_thresh_50 = recon_thresh;
    end
end

%% --- Σχεδίαση Καμπυλών MSE ως προς r ---
figure('Name', 'Ερώτημα 5: Καμπύλες MSE ως προς r', 'NumberTitle', 'off');
plot(r_values, mse_zonal, 'b-s', 'LineWidth', 2); hold on;
plot(r_values, mse_thresh, 'r-o', 'LineWidth', 2); grid on;
xlabel('Ποσοστό Διατήρησης Πληροφορίας r (%)');
ylabel('Mean Squared Error (MSE)');
legend('Zonal Coding (Ζωνική)', 'Threshold Coding (Κατωφλίου)');
title('Σύγκριση Σφάλματος MSE των δύο Μεθόδων Συμπίεσης');

%% --- Οπτική Σύγκριση Ανακατασκευασμένων Εικόνων ---

% Φιγούρα για Zonal Coding
figure('Name', 'Ερώτημα 3: Οπτική Σύγκριση - Zonal Coding', 'NumberTitle', 'off');
subplot(2,2,1); imshow(img); title('Αρχική Εικόνα (board.png)');
subplot(2,2,2); imshow(img_zonal_10); title('Zonal Coding (r = 10%)');
subplot(2,2,3); imshow(img_zonal_25); title('Zonal Coding (r = 25%)');
subplot(2,2,4); imshow(img_zonal_50); title('Zonal Coding (r = 50%)');

% Φιγούρα για Threshold Coding
figure('Name', 'Ερώτημα 3: Οπτική Σύγκριση - Threshold Coding', 'NumberTitle', 'off');
subplot(2,2,1); imshow(img); title('Αρχική Εικόνα (board.png)');
subplot(2,2,2); imshow(img_thresh_10); title('Threshold Coding (r = 10%)');
subplot(2,2,3); imshow(img_thresh_25); title('Threshold Coding (r = 25%)');
subplot(2,2,4); imshow(img_thresh_50); title('Threshold Coding (r = 50%)');