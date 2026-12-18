clc; clear; close all;


datasetPath = 'dhp_marcel'; 
categories = {'StopGraspOk', 'No', 'Rotate', 'Clic'};

X_train = []; y_train = [];
X_test = [];  y_test = [];


fprintf('Έναρξη εξαγωγής MEI από τις ακολουθίες εικόνων...\n');

for c = 1:length(categories)
    category_path = fullfile(datasetPath, categories{c});
    
    % Βρίσκουμε όλους τους υποφακέλους μέσα στην κατηγορία
    all_dirs = dir(category_path);
    
    % Κρατάμε μόνο όσους είναι όντως φάκελοι και το όνομά τους ξεκινάει από "Seq"
    dir_flags = [all_dirs.isdir] & strncmp({all_dirs.name}, 'Seq', 3);
    seq_folders = all_dirs(dir_flags);
    
    % Ταξινόμηση των φακέλων Seq 
    [~, idx] = sort({seq_folders.name});
    seq_folders = seq_folders(idx);
    
    num_seqs = length(seq_folders);
    fprintf('Επεξεργασία κατηγορίας "%s" (%d ακολουθίες κίνησης)...\n', categories{c}, num_seqs);
    
    for s = 1:num_seqs
        seq_full_path = fullfile(category_path, seq_folders(s).name);
        
        % Εξαγωγή της MEI περνώντας το μονοπάτι του φακέλου SeqX
        mei_img = extract_mei(seq_full_path, 25);
        
        if ~isempty(mei_img)
            % Flatten της εικόνας σε διάνυσμα
            mei_features = mei_img(:)'; 
            
            % Διαχωρισμός: Πρώτες 10 ακολουθίες για Train, οι υπόλοιπες για Test
            if s <= 10
                X_train = [X_train; double(mei_features)];
                y_train = [y_train; c];
            else
                X_test = [X_test; double(mei_features)];
                y_test = [y_test; c];
            end
        end
    end
end
fprintf('\nΗ εξαγωγή των χαρακτηριστικών ολοκληρώθηκε επιτυχώς!\n');

% ΤΑΞΙΝΟΜΗΣΗ ME k-NN & ΠΙΝΑΚΕΣ ΣΥΓΧΥΣΗΣ
k_values = [1, 3, 5]; 

for k = k_values
    fprintf('\n--- Αποτελέσματα για k = %d ---\n', k);
    
    % Εκπαίδευση k-NN
    knn_model = fitcknn(X_train, y_train, 'NumNeighbors', k, 'Distance', 'euclidean');
    
    % Πρόβλεψη
    y_pred = predict(knn_model, X_test);
    
    % Υπολογισμός Ακρίβειας
    accuracy = sum(y_pred == y_test) / length(y_test);
    fprintf('Συνολική Ακρίβεια: %.2f%%\n', accuracy * 100);
    
    % Μετατροπή σε categorical για να μπουν αυτόματα οι σωστές ετικέτες στο γράφημα
    y_test_categorical = categorical(y_test, 1:4, categories);
    y_pred_categorical = categorical(y_pred, 1:4, categories);
    
    % Εμφάνιση Confusion Matrix
    figure;
    confusionchart(y_test_categorical, y_pred_categorical, ...
        'Title', sprintf('Confusion Matrix για k = %d', k));
end