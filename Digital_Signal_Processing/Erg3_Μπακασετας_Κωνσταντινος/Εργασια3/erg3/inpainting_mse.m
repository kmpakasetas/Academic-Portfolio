D_matlab = new_D;           % Αντιστοίχιση του λεξικού σου (64 x 256)
target_size = [256, 256];   % Σταθερή διάσταση εικόνων
patch_size = 8;             
T0 = 12;                    % Σπαρσιτότητα για Inpainting (Εκφώνηση)
err = 1e-3;                 
SNR_vector = [0, 20, 50, 100]; % Ζητούμενα επίπεδα SNR
missing_ratio = 0.40;       % 40% τυχαία διαγραφή pixels

% Ανίχνευση όλων των testing εικόνων
test_dir = fullfile('.', 'dataset', 'test');
if ~exist(test_dir, 'dir'), error('Σφάλμα: Ο φάκελος %s δεν βρέθηκε.', test_dir); end

img_extensions = {'*.jpg', '*.png', '*.jpeg'};
test_files_struct = [];
for ext = img_extensions
    test_files_struct = [test_files_struct; dir(fullfile(test_dir, ext{1}))];
end
if isempty(test_files_struct), error('Δεν βρέθηκαν εικόνες δοκιμής.'); end

num_test_images = min(4, length(test_files_struct));


all_inpaint_mse = zeros(num_test_images, length(SNR_vector));
image_names = cell(1, num_test_images);

fprintf('Έναρξη Πειράματος Inpainting MSE (Ερώτημα 5) για %d εικόνες...\n', num_test_images);

for img_idx = 1:num_test_images
    clean_file_name = test_files_struct(img_idx).name;
    image_names{img_idx} = clean_file_name;
    full_path = fullfile(test_dir, clean_file_name);
    
    % Ανάγνωση και προετοιμασία καθαρής εικόνας
    img_raw = imread(full_path);
    if size(img_raw, 3) == 3, img_raw = rgb2gray(img_raw); end
    img_pure = im2double(imresize(img_raw, target_size));
    
    % Δημιουργία σταθερής μάσκας καταστροχής (40%) για αυτή την εικόνα
    rng(42); 
    mask = rand(target_size) > missing_ratio;
    signal_power = mean(img_pure(:).^2);
    
    % Βρόχος για κάθε επίπεδο SNR
    for s = 1:length(SNR_vector)
        SNR_target = SNR_vector(s);
        
        % Προσθήκη θορύβου Gauss (αν το SNR < 100)
        if SNR_target < 100
            noise_power = signal_power / (10^(SNR_target/10));
            noise = sqrt(noise_power) * randn(size(img_pure));
            img_noisy = img_pure + noise;
        else
            img_noisy = img_pure; % Στα 100dB δεν βάζουμε θόρυβο
        end
        
        % Εφαρμογή της μάσκας απώλειας (Inpainting + Noise)
        img_corrupted = img_noisy .* mask;
        
        % Ανακατασκευή με Sliding Window (Shift-Invariant Averaging)
        img_accum = zeros(target_size);
        weight_accum = zeros(target_size);
        
        for shift_x = 0:2:6
            for shift_y = 0:2:6
                % Κυκλική μετατόπιση
                shifted_img = circshift(img_corrupted, [shift_y, shift_x]);
                
                % Μετατροπή σε blocks 8x8 (Ταχύτατη Vectorized υλοποίηση)
                Y_blocks = im2col(shifted_img, [patch_size patch_size], 'distinct');
                
                % Κλήση της διορθωμένης, έξυπνης DenoiseInpaint
                Y_recon = DenoiseInpaint(D_matlab, Y_blocks, T0, err);
                
                if size(Y_recon, 2) < size(Y_blocks, 2)
                    padded = zeros(size(Y_blocks));
                    padded(:, 1:size(Y_recon, 2)) = Y_recon;
                    Y_recon = padded;
                end
                
                % Ανασύνθεση και επαναφορά μετατόπισης
                recon_shifted_img = col2im(Y_recon, [patch_size patch_size], target_size, 'distinct');
                img_accum = img_accum + circshift(recon_shifted_img, [-shift_y, -shift_x]);
                weight_accum = weight_accum + 1;
            end
        end
        
        % Τελικός μέσος όρος sliding window
        img_final = img_accum ./ weight_accum;
        img_final(img_final < 0) = 0; img_final(img_final > 1) = 1; % Clipping
        
        % Υπολογισμός MSE ως προς την αρχική καθαρή εικόνα
        all_inpaint_mse(img_idx, s) = mean((img_pure(:) - img_final(:)).^2);
    end
    fprintf('Ολοκληρώθηκε η εικόνα: %s\n', clean_file_name);
end

fprintf('\n===================================================================\n');
fprintf('  ONOMA ΕΙΚΟΝΑΣ     |  SNR 0dB   |  SNR 20dB  |  SNR 50dB  |  SNR 100dB \n');
fprintf('===================================================================\n');
for img_idx = 1:num_test_images
    fprintf('%-19s | %.6f | %.6f | %.6f | %.6f\n', ...
        image_names{img_idx}, ...
        all_inpaint_mse(img_idx, 1), all_inpaint_mse(img_idx, 2), ...
        all_inpaint_mse(img_idx, 3), all_inpaint_mse(img_idx, 4));
end
fprintf('===================================================================\n');

figure('Name', 'Καμπύλες Σφάλματος Inpainting MSE vs SNR', 'Color', [1 1 1]);
colors = {'-or', '-ob', '-og', '-om'}; 

for img_idx = 1:num_test_images
    semilogy(SNR_vector, all_inpaint_mse(img_idx, :), colors{img_idx}, 'LineWidth', 2, 'MarkerSize', 6);
    hold on;
end

grid on; xticks(SNR_vector);
title('Μεταβολή του Inpainting MSE σε Συνάρτηση με το SNR (Sliding Window)', 'FontWeight', 'bold');
xlabel('Λόγος Σήματος προς Θόρυβο - SNR (dB)');
ylabel('Μέσο Τετραγωνικό Σφάλμα - MSE (Log Scale)');
legend(image_names(1:num_test_images), 'Location', 'Best', 'Interpreter', 'none');