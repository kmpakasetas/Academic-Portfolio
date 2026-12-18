
clear; clc; close all;

%% Φόρτωση εικόνας αναφοράς (I_ref)
I_raw = imread('clock.tiff');

if size(I_raw, 3) == 3
    I_ref = rgb2gray(I_raw);
else
    I_ref = I_raw;
end

% Μετατροπή σε double (τιμές [0, 1]) για ασφαλείς μαθηματικές πράξεις
I_ref = im2double(I_ref);
[rows, cols] = size(I_ref);

%% Καταγραφή Πραγματικών Τιμών (Ground Truth)
gt_tx = 15;        % Μετατόπιση στον άξονα x (pixels)
gt_ty = -10;       % Μετατόπιση στον άξονα y (pixels)
gt_theta = 12;     % Περιστροφή (μοίρες)
gt_scale = 1.2;    % Αλλαγή κλίμακας 
gt_comb_tx = 20;   % Συνδυασμός: Μετατόπιση x
gt_comb_ty = 15;   % Συνδυασμός: Μετατόπιση y
gt_comb_theta = -8; % Συνδυασμός: Περιστροφή

%% Δημιουργία Παραμορφωμένων Εικόνων

% Μόνο Μετατόπιση
I_trans = imtranslate(I_ref, [gt_tx, gt_ty]);

% Μόνο Περιστροφή
% Χρήση 'crop' ώστε η εικόνα εξόδου να έχει το ίδιο μέγεθος με την αρχική
I_rot = imrotate(I_ref, gt_theta, 'bilinear', 'crop');

% Μόνο Αλλαγή Κλίμακας
I_scaled_temp = imresize(I_ref, gt_scale, 'bilinear');
% Επειδή η εικόνα μεγάλωσε, κάνουμε crop στο κέντρο για να κρατήσουμε το ίδιο μέγεθος
[s_rows, s_cols] = size(I_scaled_temp);
r_start = round((s_rows - rows)/2) + 1;
c_start = round((s_cols - cols)/2) + 1;
I_scale = I_scaled_temp(r_start : r_start+rows-1, c_start : c_start+cols-1);

% Συνδυασμός (Μετατόπιση + Περιστροφή)
I_comb_temp = imtranslate(I_ref, [gt_comb_tx, gt_comb_ty]);
I_comb = imrotate(I_comb_temp, gt_comb_theta, 'bilinear', 'crop');

%% Υπολογισμός Εικόνων Διαφοράς (Error Images πριν την ευθυγράμμιση)
err_trans = abs(I_ref - I_trans);
err_rot   = abs(I_ref - I_rot);
err_scale = abs(I_ref - I_scale);
err_comb  = abs(I_ref - I_comb);

figure('Name', 'Μέρος Α: Δημιουργία ελεγχόμενων ζευγών', 'NumberTitle', 'off', 'Position', [100, 100, 900, 800]);

t = tiledlayout(4, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% Μετατόπιση
nexttile; imshow(I_ref); title('Αρχική (I_{ref})');
nexttile; imshow(I_trans); title(sprintf('Μετατόπιση (tx=%d, ty=%d)', gt_tx, gt_ty));
nexttile; imshow(err_trans, []); title('Εικόνα Διαφοράς');

% Περιστροφή
nexttile; imshow(I_ref); title('Αρχική (I_{ref})');
nexttile; imshow(I_rot); title(sprintf('Περιστροφή (\\theta=%.1f^o)', gt_theta));
nexttile; imshow(err_rot, []); title('Εικόνα Διαφοράς');

% Κλίμακα 
nexttile; imshow(I_ref); title('Αρχική (I_{ref})');
nexttile; imshow(I_scale); title(sprintf('Κλίμακα (s=%.2f)', gt_scale));
nexttile; imshow(err_scale, []); title('Εικόνα Διαφοράς');

% Συνδυασμός
nexttile; imshow(I_ref); title('Αρχική (I_{ref})');
nexttile; imshow(I_comb); title(sprintf('Συνδυασμός (tx=%d, ty=%d, \\theta=%.1f^o)', gt_comb_tx, gt_comb_ty, gt_comb_theta));
nexttile; imshow(err_comb, []); title('Εικόνα Διαφοράς');