% Φόρτωση Λεξικού
D_matlab = new_D;           % Αντιστοίχιση του λεξικού σου (64 x 256)
target_size = [256, 256];   % Διάσταση των εικόνων δοκιμής
patch_size = 8;             % Μέγεθος block (8x8)

T0 = 4;                     % Σπαρσιτότητα (Κόβει τον θόρυβο στις χαμηλές συχνότητες)
err = 1e-3;                 % Ανοχή σφάλματος
SNR_target = 20;            % Το ζητούμενο επίπεδο θορύβου

% Ανίχνευση των testing εικόνων απευθείας από τον φάκελο dataset\test
test_dir = fullfile('.', 'dataset', 'test');
if ~exist(test_dir, 'dir')
    error('Σφάλμα: Ο φάκελος %s δεν βρέθηκε.', test_dir);
end

img_extensions = {'*.jpg', '*.png', '*.jpeg'};
test_files_struct = [];
for ext = img_extensions
    test_files_struct = [test_files_struct; dir(fullfile(test_dir, ext{1}))];
end

if isempty(test_files_struct)
    error('Σφάλμα: Δεν βρέθηκαν εικόνες μέσα στον φάκελο dataset\\test.');
end

num_test_images = min(4, length(test_files_struct));

% Κεντρικός Βρόχος (Loop) για ΚΑΘΕ Testing Εικόνα
for img_idx = 1:num_test_images
    
    clean_file_name = test_files_struct(img_idx).name;
    full_path = fullfile(test_dir, clean_file_name);
    
    fprintf('Αποθορυβοποίηση εικόνας %d/%d: %s...\n', img_idx, num_test_images, clean_file_name);
    
    % Ανάγνωση και προετοιμασία της καθαρής εικόνας
    img_raw = imread(full_path);
    if size(img_raw, 3) == 3
        img_raw = rgb2gray(img_raw); 
    end
    img_pure = im2double(imresize(img_raw, target_size)); 
    
    % Δημιουργία Ενθόρυβης Έκδοσης (Προσθήκη Gaussian θορύβου για SNR = 20dB)
    signal_power = mean(img_pure(:).^2);
    noise_power = signal_power / (10^(SNR_target/10));
    
    rng(42); % Σταθεροποίηση θορύβου για δίκαιη σύγκριση
    noise = sqrt(noise_power) * randn(size(img_pure));
    img_noisy = img_pure + noise;
    
    % Shift-Invariant Averaging (Sliding Window Denoising)
    img_accum = zeros(target_size);
    weight_accum = zeros(target_size);
    
    % Μετατοπίσεις ανά 2 pixels για ταχύτητα και εξάλειψη block-artifacts
    for shift_x = 0:2:6
        for shift_y = 0:2:6
            
            % Κυκλική μετατόπιση της ενθόρυβης εικόνας
            shifted_noisy = circshift(img_noisy, [shift_y, shift_x]);
            
            % Μετατροπή σε distinct blocks 8x8
            Y_noisy_blocks = im2col(shifted_noisy, [patch_size patch_size], 'distinct');
            
            % Κλήση της συνάρτησης DenoiseInpaint (Εκτελεί OMP με T0 = 4)
            Y_recon_blocks = DenoiseInpaint(D_matlab, Y_noisy_blocks, T0, err);
            
            if size(Y_recon_blocks, 2) < size(Y_noisy_blocks, 2)
                padded = zeros(size(Y_noisy_blocks));
                padded(:, 1:size(Y_recon_blocks, 2)) = Y_recon_blocks;
                Y_recon_blocks = padded;
            end
            
            % Ανασύνθεση της μετατοπισμένης εικόνας
            recon_shifted = col2im(Y_recon_blocks, [patch_size patch_size], target_size, 'distinct');
            
            % Επαναφορά της μετατόπισης στην αρχική θέση και συσσώρευση
            img_accum = img_accum + circshift(recon_shifted, [-shift_y, -shift_x]);
            weight_accum = weight_accum + 1;
        end
    end
    
    % Υπολογισμός τελικού μέσου όρου (Sliding Window reconstruction)
    img_denoised = img_accum ./ weight_accum;
    
    % Φίλτρο clipping για περιορισμό των τιμών στο έγκυρο grayscale διάστημα [0, 1]
    img_denoised(img_denoised < 0) = 0;
    img_denoised(img_denoised > 1) = 1;
    
    figure('Name', sprintf('Ερώτημα 2: Testing Εικόνα %d (%s)', img_idx, clean_file_name), ...
           'Position', [100 + (img_idx*30), 100 + (img_idx*30), 950, 400]);
    
    sgtitle(sprintf('Αποκατάσταση Εικόνας %d: %s (Sliding Window | SNR = %ddB, T0 = %d)', ...
            img_idx, clean_file_name, SNR_target, T0), 'FontSize', 11, 'FontWeight', 'bold', 'Interpreter', 'none');
    
    subplot(1, 3, 1);
    imshow(img_pure, []);
    title('Αρχική Καθαρή Εικόνα', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Καθαρό Σήμα');
    
    subplot(1, 3, 2);
    imshow(img_noisy, []);
    title('Ενθόρυβη Έκδοση', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Προσθήκη Gaussian Θορύβου');
    
    subplot(1, 3, 3);
    imshow(img_denoised, []);
    title('Τελική Αποθορυβοποιημένη', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Φιλτράρισμα με Λεξικό');
    
    % Αυτόματη κατανομή χώρου για αποφυγή επικάλυψης τίτλων
    set(gcf, 'Units', 'Normalized', 'OuterPosition', [0, 0.04, 1, 0.96]);
end

fprintf('Η αποθορυβοποίηση ολοκληρώθηκε επιτυχώς για όλες τις εικόνες δοκιμής με Sliding Window!\n');