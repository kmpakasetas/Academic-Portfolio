% Ορισμός παραθύρου αναζήτησης 
d_max = 25; 
x_shifts = -d_max:d_max;
y_shifts = -d_max:d_max;

% Αρχικοποίηση μεταβλητών για την αποθήκευση των βέλτιστων τιμών
min_SSD = inf;  best_tx_SSD = 0; best_ty_SSD = 0;
min_SAD = inf;  best_tx_SAD = 0; best_ty_SAD = 0;
max_NCC = -inf; best_tx_NCC = 0; best_ty_NCC = 0;

% Μέση τιμή της I_ref για το NCC
mean_I_ref = mean(I_ref(:));

disp('Εκτέλεση εξαντλητικής αναζήτησης για Μέρος Β. Παρακαλώ περιμένετε...');

% Εξαντλητική αναζήτηση
for i = 1:length(x_shifts)
    for j = 1:length(y_shifts)
        dx = x_shifts(i);
        dy = y_shifts(j);
        
        % Μετατόπιση της I_trans για δοκιμή
        % Μετατοπίζουμε πίσω (-dx, -dy) για να ταιριάξει με την I_ref
        I_test = imtranslate(I_trans, [-dx, -dy]);
        
        % Υπολογισμός SSD
        diff_img = I_ref - I_test;
        current_SSD = sum(diff_img(:).^2);
        if current_SSD < min_SSD
            min_SSD = current_SSD;
            best_tx_SSD = dx; best_ty_SSD = dy;
        end
        
        % Υπολογισμός SAD
        current_SAD = sum(abs(diff_img(:)));
        if current_SAD < min_SAD
            min_SAD = current_SAD;
            best_tx_SAD = dx; best_ty_SAD = dy;
        end
        
        % Υπολογισμός NCC
        mean_I_test = mean(I_test(:));
        num = sum((I_ref(:) - mean_I_ref) .* (I_test(:) - mean_I_test));
        den = sqrt(sum((I_ref(:) - mean_I_ref).^2) * sum((I_test(:) - mean_I_test).^2));
        current_NCC = num / den;
        
        if current_NCC > max_NCC
            max_NCC = current_NCC;
            best_tx_NCC = dx; best_ty_NCC = dy;
        end
    end
end

disp('------------------------------------------------------------------');
disp('          Πίνακας Τιμών Βέλτιστων Μετατοπίσεων (Μέρος Β)          ');
disp('------------------------------------------------------------------');
fprintf('Ground Truth : tx = %d, ty = %d\n', gt_tx, gt_ty);
fprintf('Βάσει SSD    : tx = %d, ty = %d  |  Τελικό Σκορ SSD = %.2f\n', best_tx_SSD, best_ty_SSD, min_SSD);
fprintf('Βάσει SAD    : tx = %d, ty = %d  |  Τελικό Σκορ SAD = %.2f\n', best_tx_SAD, best_ty_SAD, min_SAD);
fprintf('Βάσει NCC    : tx = %d, ty = %d  |  Τελικό Σκορ NCC = %.4f\n', best_tx_NCC, best_ty_NCC, max_NCC);
disp('------------------------------------------------------------------');

% Ευθυγράμμιση με την καλύτερη εκτίμηση (χρησιμοποιούμε τα αποτελέσματα του SSD/NCC)
I_aligned_B = imtranslate(I_trans, [-best_tx_SSD, -best_ty_SSD]);

% Υπολογισμός νέου Error Image
error_after_B = abs(I_ref - I_aligned_B);

figure('Name', 'Μέρος Β: Αποτελέσματα Ευθυγράμμισης', 'NumberTitle', 'off', 'Position', [150, 150, 1000, 700]);
subplot(2,2,1); 
imshow(err_trans, []); 
title('Error Image ΠΡΙΝ την Ευθυγράμμιση');

subplot(2,2,2); 
imshow(error_after_B, []); 
title('Error Image ΜΕΤΑ την Ευθυγράμμιση');

subplot(2,2,3); 
imshowpair(I_ref, I_trans, 'falsecolor'); 
title('Overlay ΠΡΙΝ (Ροζ/Πράσινο δείχνει διαφορά)');

subplot(2,2,4); 
imshowpair(I_ref, I_aligned_B, 'falsecolor'); 
title(sprintf('Overlay ΜΕΤΑ (tx=%d, ty=%d)', best_tx_SSD, best_ty_SSD));