clc; clear; close all;
rng(12);

datasetPath = 'dhp_marcel'; 
categories = {'StopGraspOk', 'No', 'Rotate', 'Clic'};

fprintf('Φόρτωση του MobileNet-v2...\n');
try
    netCNN = mobilenetv2();
    featureLayer = 'global_average_pooling2d_1'; % Το layer που βγάζει 1280 features ανά frame
    numFeatures = 1280;
catch
    error('Σφάλμα: Δεν είναι εγκατεστημένο το MobileNet-v2. Γράψτε mobilenetv2 στο Command Window για να το κατεβάσετε δωρεάν.');
end

X_train = {}; y_train = [];
X_test = {};  y_test = [];

fprintf('Έναρξη εξαγωγής χαρακτηριστικών μέσω CNN για το RNN...\n');

for c = 1:length(categories)
    category_path = fullfile(datasetPath, categories{c});
    
    all_dirs = dir(category_path);
    dir_flags = [all_dirs.isdir] & strncmp({all_dirs.name}, 'Seq', 3);
    seq_folders = all_dirs(dir_flags);
    
    [~, idx] = sort({seq_folders.name});
    seq_folders = seq_folders(idx);
    
    num_seqs = length(seq_folders);
    fprintf('Επεξεργασία κατηγορίας "%s" μέσω MobileNet-v2...\n', categories{c});
    
    for s = 1:num_seqs
        seq_full_path = fullfile(category_path, seq_folders(s).name);
        
        % Διαβάζουμε όλα τα αρχεία στον φάκελο 
        all_files = dir(seq_full_path);
        image_files = all_files(~[all_files.isdir]); 
        
        numFrames = length(image_files);
        
        if numFrames == 0
            continue;
        end
        
        % ΒΕΛΤΙΩΣΗ ΓΙΑ ΤΑΧΥΤΗΤΑ: Κρατάμε κάθε 3ο frame (Downsampling)
        frameStride = 3; 
        selected_indices = 1:frameStride:numFrames;
        numValidFrames = length(selected_indices);
        
        % Πίνακας για τα CNN features [numFeatures x numValidFrames]
        current_video_features = zeros(numFeatures, numValidFrames);
        
        counter = 1;
        for f = selected_indices
            img_path = fullfile(seq_full_path, image_files(f).name);
            img = imread(img_path);
            
            % Μετατροπή σε uint8 αν διαβαστεί σε άλλη μορφή (π.χ. double)
            if ~isa(img, 'uint8')
                img = im2uint8(img);
            end
            
            % Μετατροπή σε RGB αν είναι grayscale
            if size(img, 3) == 1
                img = cat(3, img, img, img);
            end
            
            % Κρατάμε μόνο τα 3 βασικά κανάλια (RGB)
            img = img(:, :, 1:3);
            
            % Resize στις διαστάσεις του MobileNet-v2 (224x224)
            img_resized = imresize(img, [224, 224]);
            
            % Εξαγωγή χαρακτηριστικών από το CNN
            feat = activations(netCNN, img_resized, featureLayer, 'OutputAs', 'rows');
            current_video_features(:, counter) = feat'; 
            counter = counter + 1;
        end
        
        % Κανονικοποίηση (Z-score ανά βίντεο)
        current_video_features = (current_video_features - mean(current_video_features, 2)) ./ (std(current_video_features, 0, 2) + 1e-5);
        
        % Διαχωρισμός: 10 πρώτα για Train, τα υπόλοιπα για Test 
        if s <= 10
            X_train{end+1, 1} = current_video_features; 
            y_train = [y_train; c]; 
        else
            X_test{end+1, 1} = current_video_features; 
            y_test = [y_test; c]; 
        end
    end
end

% Έλεγχος ασφαλείας
if isempty(X_train)
    error('Σφάλμα: Δεν βρέθηκαν δεδομένα. Ελέγξτε αν οι φάκελοι Seq περιέχουν όντως εικόνες.');
end

% Μετατροπή labels σε categorical
y_train_cat = categorical(y_train, 1:4, categories);
y_test_cat  = categorical(y_test, 1:4, categories);

% ΑΡΧΙΤΕΚΤΟΝΙΚΗ ΔΙΚΤΥΟΥ RNN (BiLSTM) ΜΕ DROPOUT & ΜΙΚΡΑ ΒΑΡΗ
numHiddenUnits = 16;   % Πολύ μικρό μέγεθος κρυφών μονάδων 
numClasses = 4;

layers = [ ...
    sequenceInputLayer(numFeatures)
    bilstmLayer(numHiddenUnits, 'OutputMode', 'last') 
    dropoutLayer(0.5)                              
    fullyConnectedLayer(numClasses)
    softmaxLayer                                   % Softmax στην έξοδο 
    classificationLayer];

% Επιλογές Εκπαίδευσης (Με αυξημένο L2 Regularization)
options = trainingOptions('adam', ...
    'MaxEpochs', 150, ...             
    'MiniBatchSize', 8, ...           
    'GradientThreshold', 1, ...       
    'InitialLearnRate', 0.001, ...     
    'L2Regularization', 0.1, ...                   % Ισχυρό Weight Decay 
    'LearnRateSchedule', 'piecewise', ... 
    'LearnRateDropPeriod', 40, ...
    'LearnRateDropFactor', 0.5, ...
    'Plots', 'training-progress', ... 
    'Verbose', false);

fprintf('\nΈναρξη εκπαίδευσης του υβριδικού CNN-RNN δικτύου...\n');
net = trainNetwork(X_train, y_train_cat, layers, options); 

% Πρόβλεψη και Ακρίβεια στα δεδομένα ελέγχου
y_pred_cat = classify(net, X_test);
accuracy = sum(y_pred_cat == y_test_cat) / length(y_test_cat);

fprintf('\n--- Αποτελέσματα CNN-RNN ---\n');
fprintf('Συνολική Ακρίβεια CNN-RNN: %.2f%%\n', accuracy * 100);

% Εμφάνιση του Confusion Matrix 
figure;
confusionchart(y_test_cat, y_pred_cat, 'Title', 'MobileNet-LSTM Confusion Matrix');