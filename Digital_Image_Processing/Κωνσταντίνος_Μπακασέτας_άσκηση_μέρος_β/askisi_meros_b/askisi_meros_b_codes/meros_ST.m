disp('------------------------------------------------------------');
disp('ΜΕΡΟΣ ΣΤ: Ευθυγράμμιση Πραγματικών Εικόνων');
disp('------------------------------------------------------------');

image_pairs = {
    'left01.jpg', 'right01.jpg';  % Ζεύγος 1
    'graf1.png', 'graf3.png'   % Ζεύγος 2
};

% Παράμετροι 3D αναζήτησης 
angles_ST = -4:2:4;   % Έλεγχος περιστροφής: -4 έως 4 μοίρες
d_max_ST = 20;        % Μέγιστη μετατόπιση: 20 pixel
x_shifts = -d_max_ST:d_max_ST;
y_shifts = -d_max_ST:d_max_ST;

for p = 1:size(image_pairs, 1)
    fprintf('\n>>> Επεξεργασία Ζεύγους %d: [%s] και [%s]\n', p, image_pairs{p,1}, image_pairs{p,2});
    
    try
        I_ref_raw = imread(image_pairs{p,1});
        I_mov_raw = imread(image_pairs{p,2});
    catch
        fprintf('ΠΡΟΕΙΔΟΠΟΙΗΣΗ: Δεν βρέθηκαν οι εικόνες του Ζεύγους %d. Προχωράμε στο επόμενο...\n', p);
        continue;
    end
    
    if size(I_ref_raw, 3) == 3, I_ref_gray = rgb2gray(I_ref_raw); else, I_ref_gray = I_ref_raw; end
    if size(I_mov_raw, 3) == 3, I_mov_gray = rgb2gray(I_mov_raw); else, I_mov_gray = I_mov_raw; end
    
    target_size = [300, 300]; 
    I_ref = imresize(im2double(I_ref_gray), target_size);
    I_mov = imresize(im2double(I_mov_gray), target_size);
    
    % Ισοστάθμιση Ιστογράμματος 
    I_ref = histeq(I_ref);
    I_mov = histeq(I_mov);
    mean_ref = mean(I_ref(:));
    
    % --- ΕΞΑΝΤΛΗΤΙΚΗ ΑΝΑΖΗΤΗΣΗ ΜΕ NCC ---
    max_NCC = -inf; best_tx = 0; best_ty = 0; best_th = 0;
    
    for th = angles_ST
        I_rot = imrotate(I_mov, -th, 'bilinear', 'crop');
        for i = 1:length(x_shifts)
            for j = 1:length(y_shifts)
                dx = x_shifts(i); dy = y_shifts(j);
                
                I_test = imtranslate(I_rot, [-dx, -dy]);
                mean_test = mean(I_test(:));
                
                num = sum((I_ref(:) - mean_ref) .* (I_test(:) - mean_test));
                den = sqrt(sum((I_ref(:) - mean_ref).^2) * sum((I_test(:) - mean_test).^2));
                
                if den ~= 0 && (num/den) > max_NCC
                    max_NCC = num/den; best_tx = dx; best_ty = dy; best_th = th;
                end
            end
        end
    end
    
    disp('  [Εκτιμώμενες Παράμετροι Μετασχηματισμού]');
    fprintf('    tx = %d pixel\n', best_tx);
    fprintf('    ty = %d pixel\n', best_ty);
    fprintf('    theta = %d μοίρες\n', best_th);
    fprintf('    Τελικό σκορ NCC = %.4f\n', max_NCC);
    
    I_aligned_rot = imrotate(I_mov, -best_th, 'bilinear', 'crop');
    I_aligned = imtranslate(I_aligned_rot, [-best_tx, -best_ty]);
    
    % Υπολογισμός Error Images (Απόλυτη διαφορά)
    Error_Before = abs(I_ref - I_mov);
    Error_After = abs(I_ref - I_aligned);
    
    fig_title = sprintf('Ζεύγος %d: %s & %s', p, image_pairs{p,1}, image_pairs{p,2});
    figure('Name', fig_title, 'NumberTitle', 'off', 'Position', [100, 100, 1200, 700]);
    
    % Αρχική κατάσταση
    subplot(2,3,1); imshow(I_ref); title('1. Εικόνα Αναφοράς');
    subplot(2,3,2); imshow(I_mov); title('2. Εικόνα προς Ευθυγράμμιση');
    subplot(2,3,3); imshowpair(I_ref, I_mov, 'falsecolor'); title('3. Overlay ΠΡΙΝ');
    
    % Αποτελέσματα
    subplot(2,3,4); imshow(Error_Before, []); title('5. Error Image ΠΡΙΝ'); colormap(gca, 'hot'); colorbar;
    subplot(2,3,5); imshow(Error_After, []); title('6. Error Image ΜΕΤΑ'); colormap(gca, 'hot'); colorbar;
    subplot(2,3,6); imshowpair(I_ref, I_aligned, 'falsecolor'); title(sprintf('4. Overlay ΜΕΤΑ\n(tx=%d, ty=%d, th=%d°)', best_tx, best_ty, best_th));
end

