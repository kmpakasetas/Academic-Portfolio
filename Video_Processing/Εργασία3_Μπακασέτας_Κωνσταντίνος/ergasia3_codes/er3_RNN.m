clc; clear; close all;
rng(12);

datasetPath = 'dhp_marcel'; 
categories = {'StopGraspOk', 'No', 'Rotate', 'Clic'};

X_train = {}; y_train = [];
X_test = {};  y_test = [];

fprintf('Έναρξη εξαγωγής τροχιών για το RNN...\n');

for c = 1:length(categories)
    category_path = fullfile(datasetPath, categories{c});
    
    all_dirs = dir(category_path);
    dir_flags = [all_dirs.isdir] & strncmp({all_dirs.name}, 'Seq', 3);
    seq_folders = all_dirs(dir_flags);
    
    [~, idx] = sort({seq_folders.name});
    seq_folders = seq_folders(idx);
    
    for s = 1:length(seq_folders)
        seq_full_path = fullfile(category_path, seq_folders(s).name);
        
        % Χρήση του διανύσματος περιγραφής [i, j, w, h] από το Ερώτημα 2
        traj = extract_trajectory(seq_full_path);
        
        % Η MATLAB για RNN δίκτυα απαιτεί μορφή: [Features x TimeSteps]
        traj_rnn = traj';
        
        % Διαχωρισμός: Πρώτα 10 δείγματα για Train, τα υπόλοιπα για Test
        if s <= 10
            X_train{end+1, 1} = traj_rnn;
            y_train = [y_train; c];
        else
            X_test{end+1, 1} = traj_rnn;
            y_test = [y_test; c];
        end
    end
end

% Μετατρέπουμε τα labels σε categorical χρησιμοποιώντας ρητά τις 4 κατηγορίες
y_train_cat = categorical(y_train, 1:4, categories);
y_test_cat  = categorical(y_test, 1:4, categories);

% ΑΡΧΙΤΕΚΤΟΝΙΚΗ ΔΙΚΤΥΟΥ RNN (Με Softmax & Μικρά Βάρη)
numFeatures = 4;     % [i, j, width, height]
numHiddenUnits = 32; % Μικρό μέγεθος κρυφών μονάδων
numClasses = 4;

% Χρησιμοποιούμε vector-based layers
layers = [ ...
    sequenceInputLayer(numFeatures)
    lstmLayer(numHiddenUnits, 'OutputMode', 'last')
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer];

% Επιλογές Εκπαίδευσης (Ρυθμισμένο για 750 Iterations)
options = trainingOptions('adam', ...
    'MaxEpochs', 150, ...          % 150 Εποχές x 10 iterations ανά εποχή = 750 Iterations συνολικά
    'MiniBatchSize', 4, ...        % 4 βίντεο ανά batch
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.01, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

fprintf('Έναρξη εκπαίδευσης του RNN δικτύου...\n');
% Εκπαιδεύουμε με το y_train_cat
net = trainNetwork(X_train, y_train_cat, layers, options);

% Πρόβλεψη των κλάσεων στα δεδομένα ελέγχου
y_pred_cat = classify(net, X_test);

% Υπολογισμός και εμφάνιση της πραγματικής ακρίβειας
accuracy = sum(y_pred_cat == y_test_cat) / length(y_test_cat);

fprintf('\n--- Αποτελέσματα RNN ---\n');
fprintf('Συνολική Ακρίβεια RNN: %.2f%%\n', accuracy * 100);

% Εμφάνιση του Confusion Matrix
figure;
confusionchart(y_test_cat, y_pred_cat, ...
    'Title', 'RNN (LSTM) Confusion Matrix');