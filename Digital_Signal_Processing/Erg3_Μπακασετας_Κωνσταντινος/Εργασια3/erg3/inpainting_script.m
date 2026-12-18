
% Έλεγχος και ανάκτηση του λεξικού από το Workspace
if exist('new_D', 'var')
    D_matlab = new_D; 
    fprintf('=== Το λεξικό new_D εντοπίστηκε και φορτώθηκε επιτυχώς ===\n');
else
    error('Σφάλμα: Η μεταβλητή new_D δεν βρέθηκε στο Workspace.');
end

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

% Βασικές Παραμέτροι Αλγορίθμου
target_size = [256, 256];       
missing_ratio = 0.40;           % 40% απώλεια δεδομένων (Εκφώνηση)
T0 = 12;                        % Σπαρσιτότητα κατάλληλη για Inpainting
err = 1e-3;                     
patch_size = 8;

% Κεντρικός Βρόχος (Loop) για κάθε Testing Εικόνα
for img_idx = 1:num_test_images
    
    clean_file_name = test_files_struct(img_idx).name;
    full_path = fullfile(test_dir, clean_file_name);
    
    fprintf('Ενδοσυμπλήρωση εικόνας %d/%d: %s...\n', img_idx, num_test_images, clean_file_name);
    
    % Ανάγνωση και προετοιμασία εικόνας
    img_raw = imread(full_path);
    if size(img_raw, 3) == 3
        img_raw = rgb2gray(img_raw); 
    end
    img_pure = im2double(imresize(img_raw, target_size)); 
    
    % Δημιουργία Μάσκας Απώλειας Δεδομένων (Ομοιόμορφη χωρική κατανομή)
    rng(42); % Σταθεροποίηση γεννήτριας για ομοιόμορφη σύγκριση
    mask = rand(size(img_pure)) > missing_ratio; 
    img_corrupted = img_pure .* mask; 
    
    % Shift-Invariant Averaging (Βελτιστοποιημένο sliding window)
    img_accum = zeros(target_size);
    weight_accum = zeros(target_size);
    
    % Μετατοπίσεις ανά 2 pixels για ταχύτητα και εξάλειψη block-artifacts
    for shift_x = 0:2:6
        for shift_y = 0:2:6
            
            % Κυκλική μετατόπιση της κατεστραμμένης εικόνας
            shifted_img = circshift(img_corrupted, [shift_y, shift_x]);
            
            % Μετατροπή σε distinct blocks 8x8
            Y_blocks = im2col(shifted_img, [patch_size patch_size], 'distinct');
            
            % Κλήση της συνάρτησης DenoiseInpaint
            Y_recon = DenoiseInpaint(D_matlab, Y_blocks, T0, err);
            
            if size(Y_recon, 2) < size(Y_blocks, 2)
                padded = zeros(size(Y_blocks));
                padded(:, 1:size(Y_recon, 2)) = Y_recon;
                Y_recon = padded;
            end
            
            % Ανασύνθεση της μετατοπισμένης εικόνας
            recon_shifted_img = col2im(Y_recon, [patch_size patch_size], target_size, 'distinct');
            
            % Επαναφορά της μετατόπισης στην αρχική θέση
            recon_original_pos = circshift(recon_shifted_img, [-shift_y, -shift_x]);
            
            % Συσσώρευση αποτελεσμάτων και βαρών
            img_accum = img_accum + recon_original_pos;
            weight_accum = weight_accum + 1;
        end
    end
    
    % Υπολογισμός τελικού μέσου όρου (Sliding Window reconstruction)
    img_recovered = img_accum ./ weight_accum;
    
    % Φίλτρο clipping για περιορισμό των τιμών στο έγκυρο grayscale διάστημα [0, 1]
    img_recovered(img_recovered < 0) = 0;
    img_recovered(img_recovered > 1) = 1;
    

    figure('Name', sprintf('Ερώτημα 4: Testing Εικόνα %d (%s)', img_idx, clean_file_name), 'Position', [100, 100, 1000, 420]);
    
    sgtitle(sprintf('Μορφολογική Ανάκτηση Εικόνας %d: %s (Λεξικό: new_D | Λειτουργία: Sliding Window)', ...
            img_idx, clean_file_name), 'FontSize', 11, 'FontWeight', 'bold', 'Interpreter', 'none');
    
    subplot(1, 3, 1);
    imshow(img_pure, []);
    title('Αρχική Καθαρή Εικόνα', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Πλήρες Αρχικό Σήμα');
    
    subplot(1, 3, 2);
    imshow(img_corrupted, []);
    title('Εικόνα με Εκλείπουσα Πληροφορία', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Ομοιόμορφη Τυχαία Διαγραφή (40%)');
    
    subplot(1, 3, 3);
    imshow(img_recovered, []);
    title('Τελική Ανακτημένη Έκδοση', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Ενδοσυμπλήρωση μέσω Λεξικού');
    
    % Αυτόματη κατανομή χώρου για αποφυγή επικάλυψης τίτλων
    set(gcf, 'Units', 'Normalized', 'OuterPosition', [0, 0.04, 1, 0.96]);
end

fprintf('=== Η διαδικασία ενδοσυμπλήρωσης ολοκληρώθηκε επιτυχώς για όλες τις εικόνες ===\n');