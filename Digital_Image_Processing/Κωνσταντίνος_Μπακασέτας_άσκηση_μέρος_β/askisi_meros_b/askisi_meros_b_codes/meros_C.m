% Ορισμός χώρου αναζήτησης για Γωνία και Μετατόπιση
theta_step = 2; % Βήμα αναζήτησης 2 μοίρες
angles = -15:theta_step:15;
d_max_C = 25; 
x_shifts_C = -d_max_C:d_max_C;
y_shifts_C = -d_max_C:d_max_C;

% Αρχικοποίηση μεταβλητών για την αποθήκευση της βέλτιστης 3άδας (theta, tx, ty)
min_SSD_C = inf;  best_tx_SSD_C = 0; best_ty_SSD_C = 0; best_theta_SSD = 0;
min_SAD_C = inf;  best_tx_SAD_C = 0; best_ty_SAD_C = 0; best_theta_SAD = 0;
max_NCC_C = -inf; best_tx_NCC_C = 0; best_ty_NCC_C = 0; best_theta_NCC = 0;

mean_I_ref = mean(I_ref(:));

disp('------------------------------------------------------------------');
disp('Ξεκινάει το Μέρος Γ (Περιστροφή & Μετατόπιση).');
disp('------------------------------------------------------------------');

% Εξαντλητική αναζήτηση
for k = 1:length(angles)
    theta_test = angles(k);
    
    fprintf('Ελέγχεται η γωνία: %d μοίρες...\n', theta_test);
    
    % Περιστρέφουμε την I_comb πίσω για να την ευθυγραμμίσουμε
    I_rot_test = imrotate(I_comb, -theta_test, 'bilinear', 'crop');
    
    for i = 1:length(x_shifts_C)
        for j = 1:length(y_shifts_C)
            dx = x_shifts_C(i);
            dy = y_shifts_C(j);
            
            % Μετατόπιση της ήδη περιστραμμένης εικόνας
            I_test_final = imtranslate(I_rot_test, [-dx, -dy]);
            
            % Υπολογισμός μετρικών
            diff_img_C = I_ref - I_test_final;
            
            % SSD
            current_SSD_C = sum(diff_img_C(:).^2);
            if current_SSD_C < min_SSD_C
                min_SSD_C = current_SSD_C;
                best_tx_SSD_C = dx; best_ty_SSD_C = dy; best_theta_SSD = theta_test;
            end
            
            % SAD
            current_SAD_C = sum(abs(diff_img_C(:)));
            if current_SAD_C < min_SAD_C
                min_SAD_C = current_SAD_C;
                best_tx_SAD_C = dx; best_ty_SAD_C = dy; best_theta_SAD = theta_test;
            end
            
            % NCC
            mean_I_test_final = mean(I_test_final(:));
            num_C = sum((I_ref(:) - mean_I_ref) .* (I_test_final(:) - mean_I_test_final));
            den_C = sqrt(sum((I_ref(:) - mean_I_ref).^2) * sum((I_test_final(:) - mean_I_test_final).^2));
            current_NCC_C = num_C / den_C;
            
            if current_NCC_C > max_NCC_C
                max_NCC_C = current_NCC_C;
                best_tx_NCC_C = dx; best_ty_NCC_C = dy; best_theta_NCC = theta_test;
            end
        end
    end
end

disp('------------------------------------------------------------------');
disp('          Πίνακας Τιμών Βέλτιστων Παραμέτρων (Μέρος Γ)            ');
disp('------------------------------------------------------------------');
fprintf('Ground Truth : tx = %d, ty = %d, theta = %.1f\n', gt_comb_tx, gt_comb_ty, gt_comb_theta);
fprintf('Βάσει SSD    : tx = %d, ty = %d, theta = %.1f  |  Σκορ SSD = %.2f\n', best_tx_SSD_C, best_ty_SSD_C, best_theta_SSD, min_SSD_C);
fprintf('Βάσει SAD    : tx = %d, ty = %d, theta = %.1f  |  Σκορ SAD = %.2f\n', best_tx_SAD_C, best_ty_SAD_C, best_theta_SAD, min_SAD_C);
fprintf('Βάσει NCC    : tx = %d, ty = %d, theta = %.1f  |  Σκορ NCC = %.4f\n', best_tx_NCC_C, best_ty_NCC_C, best_theta_NCC, max_NCC_C);
disp('------------------------------------------------------------------');

% Ευθυγράμμιση με την καλύτερη εκτίμηση (Χρησιμοποιούμε τις τιμές του NCC)
I_aligned_C_rot = imrotate(I_comb, -best_theta_NCC, 'bilinear', 'crop');
I_aligned_C = imtranslate(I_aligned_C_rot, [-best_tx_NCC_C, -best_ty_NCC_C]);

% Υπολογισμός νέου Error Image
error_after_C = abs(I_ref - I_aligned_C);

figure('Name', 'Μέρος Γ: Ευθυγράμμιση (Μετατόπιση + Περιστροφή)', 'NumberTitle', 'off', 'Position', [200, 200, 1000, 700]);
subplot(2,2,1); 
imshow(err_comb, []); 
title('Error Image ΠΡΙΝ (Συνδυασμός)');

subplot(2,2,2); 
imshow(error_after_C, []); 
title('Error Image ΜΕΤΑ την Ευθυγράμμιση');

subplot(2,2,3); 
imshowpair(I_ref, I_comb, 'falsecolor'); 
title('Overlay ΠΡΙΝ την Ευθυγράμμιση');

subplot(2,2,4); 
imshowpair(I_ref, I_aligned_C, 'falsecolor'); 
title(sprintf('Overlay ΜΕΤΑ (tx=%d, ty=%d, th=%.1f^o)', best_tx_NCC_C, best_ty_NCC_C, best_theta_NCC));