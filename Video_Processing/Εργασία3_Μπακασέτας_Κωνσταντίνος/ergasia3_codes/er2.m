clc; clear; close all;

datasetPath = 'dhp_marcel'; 
categories = {'StopGraspOk', 'No', 'Rotate', 'Clic'};

train_data_full = {}; train_labels = [];
test_data_full = {};  test_labels = [];

% ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ
fprintf('Έναρξη εξαγωγής τροχιών για DTW...\n');
for c = 1:length(categories)
    category_path = fullfile(datasetPath, categories{c});
    all_dirs = dir(category_path);
    dir_flags = [all_dirs.isdir] & strncmp({all_dirs.name}, 'Seq', 3);
    seq_folders = all_dirs(dir_flags);
    [~, idx] = sort({seq_folders.name});
    seq_folders = seq_folders(idx);
    
    for s = 1:length(seq_folders)
        seq_full_path = fullfile(category_path, seq_folders(s).name);
        traj = extract_trajectory(seq_full_path);
        
        if s <= 10
            train_data_full{end+1} = traj; 
            train_labels(end+1) = c; 
        else
            test_data_full{end+1} = traj; 
            test_labels(end+1) = c; 
        end
    end
end
fprintf('Η εξαγωγή ολοκληρώθηκε!\n');

num_test = length(test_data_full);
num_train = length(train_data_full);
k_values = [1, 3, 5]; % Οι τιμές του k που ζητάει η άσκηση

% ΣΕΝΑΡΙΟ (α): ΜΟΝΟ ΘΕΣΗ (i, j)
fprintf('\n=== ΕΚΤΕΛΕΣΗ ΣΕΝΑΡΙΟΥ (α): ΜΟΝΟ ΘΕΣΗ (i,j) ===\n');
for k = k_values
    y_pred = zeros(num_test, 1);
    for t = 1:num_test
        distances = zeros(num_train, 1);
        for tr = 1:num_train
            % Κρατάμε μόνο τις 2 πρώτες στήλες [i, j]
            traj_test_a = test_data_full{t}(:, 1:2);
            traj_train_a = train_data_full{tr}(:, 1:2);
            
            distances(tr) = dtw(traj_test_a', traj_train_a');
        end
        [~, sorted_idx] = sort(distances);
        y_pred(t) = mode(train_labels(sorted_idx(1:k)));
    end
    
    accuracy = sum(y_pred == test_labels') / num_test;
    fprintf('k = %d | Ακρίβεια: %.2f%%\n', k, accuracy * 100);
    
    figure;
    confusionchart(categorical(test_labels', 1:4, categories), categorical(y_pred, 1:4, categories), ...
        'Title', sprintf('DTW (α) Μόνο Θέση (k = %d)', k));
end

% ΣΕΝΑΡΙΟ (β): ΘΕΣΗ (i, j) ΚΑΙ ΣΧΗΜΑ (w, h)
fprintf('\n=== ΕΚΤΕΛΕΣΗ ΣΕΝΑΡΙΟΥ (β): ΘΕΣΗ ΚΑΙ ΣΧΗΜΑ (i,j,w,h) ===\n');
for k = k_values
    y_pred = zeros(num_test, 1);
    for t = 1:num_test
        distances = zeros(num_train, 1);
        for tr = 1:num_train
            % Κρατάμε και τις 4 στήλες [i, j, w, h]
            traj_test_b = test_data_full{t};
            traj_train_b = train_data_full{tr};
            
            distances(tr) = dtw(traj_test_b', traj_train_b');
        end
        [~, sorted_idx] = sort(distances);
        y_pred(t) = mode(train_labels(sorted_idx(1:k)));
    end
    
    accuracy = sum(y_pred == test_labels') / num_test;
    fprintf('k = %d | Ακρίβεια: %.2f%%\n', k, accuracy * 100);
    
    figure;
    confusionchart(categorical(test_labels', 1:4, categories), categorical(y_pred, 1:4, categories), ...
        'Title', sprintf('DTW (β) Θέση & Σχήμα (k = %d)', k));
end