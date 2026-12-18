% Αρχικοποίηση & Φόρτωση Λεξικού
D_matlab = new_D;           % Αντιστοίχιση του λεξικού σου (64 x 256)
target_size = [256, 256];   % Σταθερή διάσταση για δίκαιη σύγκριση
patch_size = 8;             
T0 = 4;                     % Σπαρσιτότητα από την εκφώνηση
err = 1e-3;                 
SNR_vector = [0, 20, 50, 100]; 

% Ανίχνευση testing εικόνων
test_dir = fullfile('.', 'dataset', 'test');
if ~exist(test_dir, 'dir'), error('Σφάλμα: Ο φάκελος %s δεν βρέθηκε.', test_dir); end

img_extensions = {'*.jpg', '*.png', '*.jpeg'};
test_files_struct = [];
for ext = img_extensions
    test_files_struct = [test_files_struct; dir(fullfile(test_dir, ext{1}))];
end
if isempty(test_files_struct), error('Δεν βρέθηκαν εικόνες δοκιμής.'); end

num_test_images = min(4, length(test_files_struct));

all_mse_results = zeros(num_test_images, length(SNR_vector));
image_names = cell(1, num_test_images);

% Υπολογισμός Σφάλματος ανά Εικόνα και ανά SNR
for img_idx = 1:num_test_images
    clean_file_name = test_files_struct(img_idx).name;
    image_names{img_idx} = clean_file_name;
    full_path = fullfile(test_dir, clean_file_name);
    
    % Ανάγνωση καθαρής εικόνας
    img_raw = imread(full_path);
    if size(img_raw, 3) == 3, img_raw = rgb2gray(img_raw); end
    img_pure = im2double(imresize(img_raw, target_size));
    
    % Blocks της καθαρής εικόνας
    Y_clean_blocks = im2col(img_pure, [patch_size patch_size], 'distinct');
    signal_power = mean(img_pure(:).^2);
    
    for s = 1:length(SNR_vector)
        SNR_target = SNR_vector(s);
        
        % Προσθήκη θορύβου βάσει κανονικής κατανομής 
        noise_power = signal_power / (10^(SNR_target/10));
        noise = sqrt(noise_power) * randn(size(img_pure));
        img_noisy = img_pure + noise;
        
        % Κατάτμηση ενθόρυβης εικόνας
        Y_noisy_blocks = im2col(img_noisy, [patch_size patch_size], 'distinct');
        
        % Αποθορυβοποίηση
        Y_recon_blocks = DenoiseInpaint(D_matlab, Y_noisy_blocks, T0, err);
        
        % Φιλτράρισμα blocks περιεχομένου (Real MSE)
        norms_test = sqrt(sum(Y_noisy_blocks.^2, 1));
        valid_indices = find(norms_test > 0.1);
        
        % Υπολογισμός σφάλματος
        diff = Y_clean_blocks(:, valid_indices) - Y_recon_blocks(:, valid_indices);
        all_mse_results(img_idx, s) = sum(diff(:).^2) / numel(Y_clean_blocks(:, valid_indices));
    end
end

fprintf('\n===================================================================\n');
fprintf('  ONOMA ΕΙΚΟΝΑΣ     |  SNR 0dB   |  SNR 20dB  |  SNR 50dB  |  SNR 100dB \n');
fprintf('===================================================================\n');
for img_idx = 1:num_test_images
    fprintf('%-19s | %.6f | %.6f | %.6f | %.6f\n', ...
        image_names{img_idx}, ...
        all_mse_results(img_idx, 1), all_mse_results(img_idx, 2), ...
        all_mse_results(img_idx, 3), all_mse_results(img_idx, 4));
end
fprintf('===================================================================\n');

figure('Name', 'Καμπύλες Σφάλματος MSE vs SNR για όλες τις Εικόνες', 'Color', [1 1 1]);
colors = {'-or', '-ob', '-og', '-om'}; 

for img_idx = 1:num_test_images
    semilogy(SNR_vector, all_mse_results(img_idx, :), colors{img_idx}, 'LineWidth', 2, 'MarkerSize', 6);
    hold on;
end

grid on; xticks(SNR_vector);
title('Μεταβολή του Real MSE σε Συνάρτηση με το SNR (Denoising)', 'FontWeight', 'bold');
xlabel('Λόγος Σήματος προς Θόρυβο - SNR (dB)');
ylabel('Μέσο Τετραγωνικό Σφάλμα - Real MSE (Log Scale)');
legend(image_names(1:num_test_images), 'Location', 'Best', 'Interpreter', 'none');