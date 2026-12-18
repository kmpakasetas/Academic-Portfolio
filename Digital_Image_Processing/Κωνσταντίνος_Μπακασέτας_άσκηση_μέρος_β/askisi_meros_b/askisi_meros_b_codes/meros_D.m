% Δημιουργία της τελικής παραμορφωμένης εικόνας (Ground Truth)
gt_D_tx = 10; 
gt_D_ty = -5; 
gt_D_theta = 4; 
gt_D_scale = 1.1; % (Zoom in κατά 10%)

% Εφαρμογή Κλίμακας (με cropping για ίδιες διαστάσεις)
I_temp_s = imresize(I_ref, gt_D_scale, 'bilinear');
[rs_tmp, cs_tmp] = size(I_temp_s);
r_idx = max(1, round((rs_tmp - rows)/2)) + (1:rows);
c_idx = max(1, round((cs_tmp - cols)/2)) + (1:cols);
I_temp1 = I_temp_s(r_idx, c_idx);

% Εφαρμογή Περιστροφής και Μετατόπισης
I_temp2 = imrotate(I_temp1, gt_D_theta, 'bilinear', 'crop');
I_mov_D = imtranslate(I_temp2, [gt_D_tx, gt_D_ty]);

% Παράμετροι Χώρου Αναζήτησης
scales = [0.8, 0.9, 1.0, 1.1, 1.2];
angles_D = -8:4:8; 
d_max_D = 12; 
x_shifts_D = -d_max_D:d_max_D;
y_shifts_D = -d_max_D:d_max_D;

% Αρχικοποίηση Μεταβλητών και για τις 3 μετρικές
min_SSD_D = inf;  best_tx_SSD_D=0; best_ty_SSD_D=0; best_theta_SSD_D=0; best_scale_SSD_D=1;
min_SAD_D = inf;  best_tx_SAD_D=0; best_ty_SAD_D=0; best_theta_SAD_D=0; best_scale_SAD_D=1;
max_NCC_D = -inf; best_tx_NCC_D=0; best_ty_NCC_D=0; best_theta_NCC_D=0; best_scale_NCC_D=1;

mean_I_ref = mean(I_ref(:));

disp('------------------------------------------------------------');
disp('Ξεκινάει το Μέρος Δ (Εξαντλητική αναζήτηση 4 διαστάσεων).');
disp('------------------------------------------------------------');

% Εξαντλητική Αναζήτηση
for s_test = scales
    fprintf('Δοκιμάζεται η κλίμακα: s = %.1f\n', s_test);
    
    % Αντιστροφή της κλίμακας
    I_s = imresize(I_mov_D, 1/s_test, 'bilinear');
    
    % Προσαρμογή διαστάσεων για να ταιριάζει με την I_ref
    [rs, cs] = size(I_s);
    I_s_fixed = zeros(rows, cols);
    r_min = min(rows, rs); c_min = min(cols, cs);
    r_dst = round((rows - r_min)/2) + 1; c_dst = round((cols - c_min)/2) + 1;
    r_src = round((rs - r_min)/2) + 1; c_src = round((cs - c_min)/2) + 1;
    
    I_s_fixed(r_dst : r_dst + r_min - 1, c_dst : c_dst + c_min - 1) = ...
        I_s(r_src : r_src + r_min - 1, c_src : c_src + c_min - 1);
        
    for k = 1:length(angles_D)
        theta_test = angles_D(k);
        % Αντιστροφή της περιστροφής
        I_rot = imrotate(I_s_fixed, -theta_test, 'bilinear', 'crop');
        
        for i = 1:length(x_shifts_D)
            for j = 1:length(y_shifts_D)
                dx = x_shifts_D(i);
                dy = y_shifts_D(j);
                
                % Αντιστροφή της μετατόπισης
                I_test = imtranslate(I_rot, [-dx, -dy]);
                diff_img_D = I_ref - I_test;
                
                % Υπολογισμός SSD
                current_SSD_D = sum(diff_img_D(:).^2);
                if current_SSD_D < min_SSD_D
                    min_SSD_D = current_SSD_D;
                    best_tx_SSD_D = dx; best_ty_SSD_D = dy; 
                    best_theta_SSD_D = theta_test; best_scale_SSD_D = s_test;
                end
                
                % Υπολογισμός SAD
                current_SAD_D = sum(abs(diff_img_D(:)));
                if current_SAD_D < min_SAD_D
                    min_SAD_D = current_SAD_D;
                    best_tx_SAD_D = dx; best_ty_SAD_D = dy; 
                    best_theta_SAD_D = theta_test; best_scale_SAD_D = s_test;
                end
                
                % Υπολογισμός NCC
                mean_I_test = mean(I_test(:));
                num_D = sum((I_ref(:) - mean_I_ref) .* (I_test(:) - mean_I_test));
                den_D = sqrt(sum((I_ref(:) - mean_I_ref).^2) * sum((I_test(:) - mean_I_test).^2));
                if den_D == 0, current_NCC_D = 0; else, current_NCC_D = num_D / den_D; end
                
                if current_NCC_D > max_NCC_D
                    max_NCC_D = current_NCC_D;
                    best_tx_NCC_D = dx; best_ty_NCC_D = dy; 
                    best_theta_NCC_D = theta_test; best_scale_NCC_D = s_test;
                end
            end
        end
    end
end

disp(' ');
disp('=================================================================');
disp('                  ΠΙΝΑΚΑΣ ΑΠΟΤΕΛΕΣΜΑΤΩΝ (ΜΕΡΟΣ Δ)                ');
disp('=================================================================');
fprintf('Πραγματική μετατόπιση    : tx = %d, ty = %d\n', gt_D_tx, gt_D_ty);
fprintf('Εκτιμώμενη μετατόπιση    : tx = %d, ty = %d (βάσει NCC)\n', best_tx_NCC_D, best_ty_NCC_D);
disp('-----------------------------------------------------------------');
fprintf('Πραγματική γωνία         : %.1f μοίρες\n', gt_D_theta);
fprintf('Εκτιμώμενη γωνία         : %.1f μοίρες (βάσει NCC)\n', best_theta_NCC_D);
disp('-----------------------------------------------------------------');
fprintf('Πραγματική κλίμακα       : %.2f\n', gt_D_scale);
fprintf('Εκτιμώμενη κλίμακα       : %.2f (βάσει NCC)\n', best_scale_NCC_D);
disp('-----------------------------------------------------------------');
fprintf('Τελική τιμή SSD          : %.4f\n', min_SSD_D);
fprintf('Τελική τιμή SAD          : %.4f\n', min_SAD_D);
fprintf('Τελική τιμή NCC          : %.4f\n', max_NCC_D);
disp('=================================================================');

% Αντιστροφή της κλίμακας στην παραμορφωμένη εικόνα
I_aligned_s = imresize(I_mov_D, 1/best_scale_NCC_D, 'bilinear');

% Προσαρμογή διαστάσεων για να μπορούμε να κάνουμε Overlay
[rs, cs] = size(I_aligned_s);
I_s_fixed = zeros(rows, cols);
r_min = min(rows, rs); c_min = min(cols, cs);
r_dst = round((rows - r_min)/2) + 1; c_dst = round((cols - c_min)/2) + 1;
r_src = round((rs - r_min)/2) + 1; c_src = round((cs - c_min)/2) + 1;
I_s_fixed(r_dst : r_dst + r_min - 1, c_dst : c_dst + c_min - 1) = ...
    I_aligned_s(r_src : r_src + r_min - 1, c_src : c_src + c_min - 1);

% Αντιστροφή της Περιστροφής
I_aligned_rot = imrotate(I_s_fixed, -best_theta_NCC_D, 'bilinear', 'crop');

% Αντιστροφή της Μετατόπισης
I_aligned_final = imtranslate(I_aligned_rot, [-best_tx_NCC_D, -best_ty_NCC_D]);

figure('Name', 'Μέρος Δ: Οπτικοποίηση Αποτελέσματος', 'NumberTitle', 'off', 'Position', [300, 250, 800, 400]);

subplot(1,2,1); 
imshowpair(I_ref, I_mov_D, 'falsecolor'); 
title('Overlay ΠΡΙΝ την Ευθυγράμμιση (Μέρος Δ)');

subplot(1,2,2); 
imshowpair(I_ref, I_aligned_final, 'falsecolor'); 
title('Overlay ΜΕΤΑ την Ευθυγράμμιση (NCC)');