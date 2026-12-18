% Ορισμός Σύνθετης Γεωμετρικής Παραμόρφωσης (Ground Truth)
gt_tx_E = 12; 
gt_ty_E = -8; 
gt_theta_E = 4; 

% Δημιουργία της βασικής παραμορφωμένης εικόνας (Περιστροφή + Μετατόπιση)
I_rot_base = imrotate(I_ref, gt_theta_E, 'bilinear', 'crop');
I_base = imtranslate(I_rot_base, [gt_tx_E, gt_ty_E]);

mean_I_ref = mean(I_ref(:));

disp('------------------------------------------------------------');
disp('Ξεκινάει το Μέρος Ε (Σύνθετη Παραμόρφωση: Μετατόπιση + Περιστροφή).');
disp('Υπολογισμός SSD, SAD, NCC για 4 περιπτώσεις υποβάθμισης');
disp('------------------------------------------------------------');

% ΔΗΜΙΟΥΡΓΙΑ ΥΠΟΒΑΘΜΙΣΜΕΝΩΝ ΕΙΚΟΝΩΝ
I_deg{1} = imnoise(I_base, 'gaussian', 0, 0.01);         % 1. Gaussian
I_deg{2} = imnoise(I_base, 'salt & pepper', 0.05);       % 2. Salt & Pepper
I_deg{3} = I_base + 0.3; I_deg{3}(I_deg{3} > 1) = 1;     % 3. Φωτεινότητα
I_deg{4} = imadjust(I_base, [0.2 0.8], [0 1]);           % 4. Αντίθεση

% ΕΦΑΡΜΟΓΗ ΠΡΟΕΠΕΞΕΡΓΑΣΙΑΣ
I_pre{1} = imgaussfilt(I_deg{1}, 1);                     % 1. Gaussian filter
I_pre{2} = medfilt2(I_deg{2}, [3 3]);                    % 2. Median filter
I_pre{3} = (I_deg{3} - min(I_deg{3}(:))) / (max(I_deg{3}(:)) - min(I_deg{3}(:))); % 3. Normalization
I_pre{4} = histeq(I_deg{4});                             % 4. Histogram Equalization

I_ref_histeq = histeq(I_ref); % Ισοστάθμιση της I_ref για την περίπτωση της αντίθεσης

case_names = {'Gaussian Θόρυβος', 'Salt & Pepper Θόρυβος', 'Αλλαγή Φωτεινότητας', 'Αλλαγή Αντίθεσης'};
preproc_names = {'Gaussian Filter', 'Median Filter', 'Normalization', 'Histogram Equalization'};

% Παράμετροι 3D αναζήτησης (Μετατόπιση + Περιστροφή)
angles_E = -4:4:4; % Χώρος αναζήτησης γωνίας για ταχύτητα
d_max_E = 15; 
x_shifts_E = -d_max_E:d_max_E;
y_shifts_E = -d_max_E:d_max_E;

disp('=================================================================');
fprintf('Ground Truth: tx = %d, ty = %d, theta = %.1f μοίρες\n', gt_tx_E, gt_ty_E, gt_theta_E);
disp('=================================================================');

% ΚΥΡΙΟΣ ΒΡΟΧΟΣ ΑΝΑΖΗΤΗΣΗΣ (3 ΔΙΑΣΤΑΣΕΩΝ)
for c = 1:4
    if c == 4, I_ref_curr = I_ref_histeq; else, I_ref_curr = I_ref; end
    mean_ref_curr = mean(I_ref_curr(:));
    
    % Αρχικοποίηση για ΧΩΡΙΣ Προεπεξεργασία
    min_SSD_deg=inf; best_tx_SSD_deg=0; best_ty_SSD_deg=0; best_th_SSD_deg=0;
    min_SAD_deg=inf; best_tx_SAD_deg=0; best_ty_SAD_deg=0; best_th_SAD_deg=0;
    max_NCC_deg=-inf; best_tx_NCC_deg=0; best_ty_NCC_deg=0; best_th_NCC_deg=0;
    
    % Αρχικοποίηση για ΜΕ Προεπεξεργασία
    min_SSD_pre=inf; best_tx_SSD_pre=0; best_ty_SSD_pre=0; best_th_SSD_pre=0;
    min_SAD_pre=inf; best_tx_SAD_pre=0; best_ty_SAD_pre=0; best_th_SAD_pre=0;
    max_NCC_pre=-inf; best_tx_NCC_pre=0; best_ty_NCC_pre=0; best_th_NCC_pre=0;
    
    % 3D Εξαντλητική Αναζήτηση
    for th = angles_E
        % Αντιστροφή περιστροφής για τις δοκιμαστικές εικόνες
        I_rot_test_deg = imrotate(I_deg{c}, -th, 'bilinear', 'crop');
        I_rot_test_pre = imrotate(I_pre{c}, -th, 'bilinear', 'crop');
        
        for i = 1:length(x_shifts_E)
            for j = 1:length(y_shifts_E)
                dx = x_shifts_E(i); dy = y_shifts_E(j);
                
                % Υπολογισμοί ΧΩΡΙΣ Προεπεξεργασία
                I_test_deg = imtranslate(I_rot_test_deg, [-dx, -dy]);
                diff_deg = I_ref - I_test_deg;
                
                c_SSD_deg = sum(diff_deg(:).^2);
                if c_SSD_deg < min_SSD_deg, min_SSD_deg=c_SSD_deg; best_tx_SSD_deg=dx; best_ty_SSD_deg=dy; best_th_SSD_deg=th; end
                
                c_SAD_deg = sum(abs(diff_deg(:)));
                if c_SAD_deg < min_SAD_deg, min_SAD_deg=c_SAD_deg; best_tx_SAD_deg=dx; best_ty_SAD_deg=dy; best_th_SAD_deg=th; end
                
                mean_deg = mean(I_test_deg(:));
                num_deg = sum((I_ref(:) - mean_I_ref) .* (I_test_deg(:) - mean_deg));
                den_deg = sqrt(sum((I_ref(:) - mean_I_ref).^2) * sum((I_test_deg(:) - mean_deg).^2));
                if den_deg~=0 && (num_deg/den_deg)>max_NCC_deg, max_NCC_deg=num_deg/den_deg; best_tx_NCC_deg=dx; best_ty_NCC_deg=dy; best_th_NCC_deg=th; end
                
                % Υπολογισμοί ΜΕ Προεπεξεργασία 
                I_test_pre = imtranslate(I_rot_test_pre, [-dx, -dy]);
                diff_pre = I_ref_curr - I_test_pre;
                
                c_SSD_pre = sum(diff_pre(:).^2);
                if c_SSD_pre < min_SSD_pre, min_SSD_pre=c_SSD_pre; best_tx_SSD_pre=dx; best_ty_SSD_pre=dy; best_th_SSD_pre=th; end
                
                c_SAD_pre = sum(abs(diff_pre(:)));
                if c_SAD_pre < min_SAD_pre, min_SAD_pre=c_SAD_pre; best_tx_SAD_pre=dx; best_ty_SAD_pre=dy; best_th_SAD_pre=th; end
                
                mean_pre = mean(I_test_pre(:));
                num_pre = sum((I_ref_curr(:) - mean_ref_curr) .* (I_test_pre(:) - mean_pre));
                den_pre = sqrt(sum((I_ref_curr(:) - mean_ref_curr).^2) * sum((I_test_pre(:) - mean_pre).^2));
                if den_pre~=0 && (num_pre/den_pre)>max_NCC_pre, max_NCC_pre=num_pre/den_pre; best_tx_NCC_pre=dx; best_ty_NCC_pre=dy; best_th_NCC_pre=th; end
            end
        end
    end
    
    fprintf('\nΠΕΡΙΠΤΩΣΗ %d: %s\n', c, case_names{c});
    disp('  >> ΧΩΡΙΣ Προεπεξεργασία:');
    fprintf('     SSD = %10.2f (tx=%3d, ty=%3d, th=%2d°)\n', min_SSD_deg, best_tx_SSD_deg, best_ty_SSD_deg, best_th_SSD_deg);
    fprintf('     SAD = %10.2f (tx=%3d, ty=%3d, th=%2d°)\n', min_SAD_deg, best_tx_SAD_deg, best_ty_SAD_deg, best_th_SAD_deg);
    fprintf('     NCC = %10.4f (tx=%3d, ty=%3d, th=%2d°)\n', max_NCC_deg, best_tx_NCC_deg, best_ty_NCC_deg, best_th_NCC_deg);
    
    disp(['  >> ΜΕ Προεπεξεργασία (' preproc_names{c} '):']);
    fprintf('     SSD = %10.2f (tx=%3d, ty=%3d, th=%2d°)\n', min_SSD_pre, best_tx_SSD_pre, best_ty_SSD_pre, best_th_SSD_pre);
    fprintf('     SAD = %10.2f (tx=%3d, ty=%3d, th=%2d°)\n', min_SAD_pre, best_tx_SAD_pre, best_ty_SAD_pre, best_th_SAD_pre);
    fprintf('     NCC = %10.4f (tx=%3d, ty=%3d, th=%2d°)\n', max_NCC_pre, best_tx_NCC_pre, best_ty_NCC_pre, best_th_NCC_pre);
    disp('-----------------------------------------------------------------');
    
    I_aligned_rot_deg = imrotate(I_deg{c}, -best_th_NCC_deg, 'bilinear', 'crop');
    I_aligned_deg = imtranslate(I_aligned_rot_deg, [-best_tx_NCC_deg, -best_ty_NCC_deg]);
    
    I_aligned_rot_pre = imrotate(I_pre{c}, -best_th_NCC_pre, 'bilinear', 'crop');
    I_aligned_pre = imtranslate(I_aligned_rot_pre, [-best_tx_NCC_pre, -best_ty_NCC_pre]);
    
    fig_title = sprintf('Μέρος Ε: Σύνθετη Παραμόρφωση - %s', case_names{c});
    figure('Name', fig_title, 'NumberTitle', 'off', 'Position', [50+(c*20), 50+(c*20), 1000, 600]);
    
    subplot(2,3,1); imshow(I_deg{c}, []); title(sprintf('Χωρίς Προεπεξεργασία\n(%s)', case_names{c}));
    subplot(2,3,2); imshowpair(I_ref, I_deg{c}, 'falsecolor'); title('Overlay ΠΡΙΝ');
    subplot(2,3,3); imshowpair(I_ref, I_aligned_deg, 'falsecolor'); title(sprintf('Overlay ΜΕΤΑ\n(tx=%d, ty=%d, th=%d°)', best_tx_NCC_deg, best_ty_NCC_deg, best_th_NCC_deg));
    
    subplot(2,3,4); imshow(I_pre{c}, []); title(sprintf('Με Προεπεξεργασία\n(%s)', preproc_names{c}));
    subplot(2,3,5); imshowpair(I_ref_curr, I_pre{c}, 'falsecolor'); title('Overlay ΠΡΙΝ');
    subplot(2,3,6); imshowpair(I_ref_curr, I_aligned_pre, 'falsecolor'); title(sprintf('Overlay ΜΕΤΑ\n(tx=%d, ty=%d, th=%d°)', best_tx_NCC_pre, best_ty_NCC_pre, best_th_NCC_pre));
end