clearvars -except new_D; % Κρατάμε μόνο το εκπαιδευμένο λεξικό στη μνήμη
clc;

patch_size = 8;
T0 = 4;
err = 1e-3;

test_files = { ...
    './dataset/test/cat_known.jpg', ... 
    './dataset/test/cat_unknown.jpg',  ... 
    './dataset/test/field.jpg'   ... 
    './dataset/test/myimage.jpg'   ... 
};

labels = { ...
    'Εικόνα Εκπαίδευσης (Known Training Image)', ...
    'Νέα Εικόνα Δοκιμής - Ίδιας Κλάσης (Same Class Test)', ...
    'Νέα Εικόνα Δοκιμής - Διαφορετικής Κλάσης (Different Class Test)' ...
    'Νέα Εικόνα Δοκιμής - Διαφορετικής Κλάσης (Different Class Test)' ...
};

% Πίνακας για την αποθήκευση των MSE
all_mse = zeros(1, length(test_files));

for f = 1:length(test_files)
    current_file = test_files{f};
    
    if ~exist(current_file, 'file')
        continue;
    end
    
    img = im2double(rgb2gray(imread(current_file)));
    [H, W] = size(img);
    
    blocks_per_image = (H/patch_size) * (W/patch_size);
    Y_test = zeros(patch_size^2, blocks_per_image);
    
    patch_cnt = 1;
    for patch_row = 1:patch_size:H
        for patch_column = 1:patch_size:W
            block = img(patch_row:patch_row+patch_size-1, patch_column:patch_column+patch_size-1);
            Y_test(:, patch_cnt) = block(:);
            patch_cnt = patch_cnt + 1;
        end
    end
    
    % Υπολογισμός των norms των blocks ΠΡΙΝ την κανονικοποίηση
    norms_test = sqrt(sum(Y_test.^2, 1));
    
    % Κρατάμε τους δείκτες των blocks που ΔΕΝ είναι μαύρο φόντο
    % Αν το norm ενός block είναι > 0.1, τότε περιέχει πραγματική πληροφορία
    valid_block_indices = find(norms_test > 0.1);
    
    % Κανονικοποίηση 
    norms_test_safe = norms_test;
    norms_test_safe(norms_test_safe == 0) = 1;
    Y_test_norm = Y_test ./ norms_test_safe;
    
    % Αραιή Κωδικοποίηση με GenOMP
    X_test = zeros(size(new_D, 2), blocks_per_image);
    parfor i = 1:blocks_per_image
        X_test(:, i) = GenOMP(new_D, Y_test_norm(:, i), T0, err);
    end
    
    % Ανακατασκευή των blocks: Y* = D * X
    Y_recon_norm = new_D * X_test;
    Y_recon = Y_recon_norm .* norms_test_safe; 
    
    % Υπολογισμός MSE με νόρμα Frobenius ΜΟΝΟ στα blocks που δεν είναι μαύρο φόντο
    Y_valid_original = Y_test(:, valid_block_indices);
    Y_valid_recon = Y_recon(:, valid_block_indices);

    all_mse(f) = norm(Y_valid_original - Y_valid_recon, 'fro')^2 / (length(valid_block_indices) * patch_size^2);
    
    % Ανασύνθεση της εικόνας για οπτικοποίηση
    img_recon = zeros(H, W);
    patch_cnt = 1;
    for patch_row = 1:patch_size:H
        for patch_column = 1:patch_size:W
            img_recon(patch_row:patch_row+patch_size-1, patch_column:patch_column+patch_size-1) = ...
                reshape(Y_recon(:, patch_cnt), [patch_size, patch_size]);
            patch_cnt = patch_cnt + 1;
        end
    end
    
    figure('Name', labels{f}, 'Color', [1 1 1]);
    subplot(1,2,1); imshow(img); title('Original Image');
    subplot(1,2,2); imshow(img_recon); title(sprintf('Reconstructed (Real MSE: %.5f)', all_mse(f)));
end

disp('---------------------------------------------------------');
disp('ΣΥΓΚΡΙΤΙΚΟΣ ΠΙΝΑΚΑΣ ΠΡΑΓΜΑΤΙΚΩΝ ΣΦΑΛΜΑΤΩΝ (MSE)');
disp('---------------------------------------------------------');
for f = 1:length(test_files)
    if all_mse(f) > 0
        fprintf('%-45s | Real MSE: %.5f\n', labels{f}, all_mse(f));
    end
end
disp('---------------------------------------------------------');