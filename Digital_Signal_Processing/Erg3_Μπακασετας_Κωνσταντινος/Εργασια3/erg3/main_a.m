clear; close all; clc;


train_set = dir('./dataset/train/*.jpg');
if isempty(train_set)
    error('Δεν βρέθηκαν εικόνες .jpg στον φάκελο ./train/. Βεβαιώσου ότι ο φάκελος υπάρχει.');
end


path = fullfile(train_set(1).folder, train_set(1).name);
im = im2double(rgb2gray(imread(path)));
[H, W] = size(im);

patch_size = 8; 
blocks_per_image = (H/patch_size) * (W/patch_size);
num_col_Y = blocks_per_image * length(train_set);
Y = zeros(patch_size^2, num_col_Y);

global_patch_cnt = 1;
for i = 1:length(train_set)
    path = fullfile(train_set(i).folder, train_set(i).name);
    im = im2double(rgb2gray(imread(path)));
    
    for patch_row = 1:patch_size:H
        for patch_column = 1:patch_size:W
            block = im(patch_row:patch_row+patch_size-1, patch_column:patch_column+patch_size-1);
            Y(:, global_patch_cnt) = block(:); 
            global_patch_cnt = global_patch_cnt + 1; 
        end
    end
end

% Υπόδειξη 3: Κανονικοποίηση του Y ώστε κάθε στήλη να έχει μέτρο 1 
norms_Y = sqrt(sum(Y.^2, 1));
norms_Y(norms_Y == 0) = 1;
Y = Y ./ norms_Y;

num_total_patches = size(Y, 2);
num_desired_patches = min(10000, num_total_patches); % 10.000 blocks
rand_indices = randperm(num_total_patches, num_desired_patches);
Y = Y(:, rand_indices);

% ΑΡΧΙΚΟΠΟΙΗΣΗ ΠΑΡΑΜΕΤΡΩΝ ΚΑΙ ΜΗΤΡΩΩΝ 
numAtoms = 256;  % Πλήθος ατόμων (K > 64) 
T0 = 4;          % Σπαρσιτότητα 
err = 1e-3;      % Κατώφλι σφάλματος
numEpochs = 15;  % Αριθμός εποχών εκπαίδευσης

% Αρχικοποίηση X και D 
X = zeros(numAtoms, size(Y,2));
D = randn(size(Y,1), numAtoms);
D = D ./ sqrt(sum(D.^2, 1)); % Κανονικοποίηση D 

clear functions;

% ΕΚΤΕΛΕΣΗ ΕΚΠΑΙΔΕΥΣΗΣ 
[MSE, new_D, X] = DictionaryLearning(D, Y, err, T0, numEpochs, X);

figure('Color', [1 1 1]);
semilogy(1:numEpochs, MSE, '-or', 'LineWidth', 2, 'MarkerFaceColor', 'r', 'MarkerSize', 6);
ylabel('log{10} (|Y-DX|_F^2)', 'Interpreter', 'latex', 'FontSize', 14);
xlabel('Epoch', 'Interpreter', 'latex', 'FontSize', 14);
title('Σύγκλιση Μέσου Τετραγωνικού Σφάλματος ανά Εποχή', 'FontSize', 12);
grid on;


numAtoms = 256;
patch_size = 8;

% Δημιουργία ενός τυχαίου λεξικού 
D_initial = randn(patch_size^2, numAtoms); 
D_initial = D_initial ./ sqrt(sum(D_initial.^2, 1)); 

% Μετατροπή των αρχικών τυχαίων ατόμων σε κελιά για τη montage
atoms_init = cell(1, numAtoms);
for i = 1:numAtoms
    atom_img = reshape(D_initial(:,i), [patch_size, patch_size]);
    % Κανονικοποίηση στο [0,1] για σωστή grayscale εμφάνιση
    atoms_init{i} = (atom_img - min(atom_img(:))) / (max(atom_img(:)) - min(atom_img(:)) + 1e-5);
end

figure;
montage(atoms_init, 'Size', [16, 16]);
title('Αρχική Μορφή Λεξικού (Τυχαία Αρχικοποίηση - Gaussian Noise)');
atoms = cell(1, numAtoms);
for i = 1:numAtoms
    atom_img = reshape(new_D(:,i), [patch_size, patch_size]);
    % Κανονικοποίηση στο [0,1] για τη montage
    atoms{i} = (atom_img - min(atom_img(:))) / (max(atom_img(:)) - min(atom_img(:)) + 1e-5);
end
figure;
montage(atoms, 'Size', [16, 16]);
title('Οπτικοποιημένη Μορφή των Ατόμων του Λεξικού (Montage)');