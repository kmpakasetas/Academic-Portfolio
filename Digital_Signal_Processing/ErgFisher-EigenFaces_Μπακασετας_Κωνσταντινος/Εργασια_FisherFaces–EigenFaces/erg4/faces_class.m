clc; clear; close all;

%% ΑΥΤΟΜΑΤΗ ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ 
fprintf('--- 1. Αυτόματη Ανάγνωση Αρχείων .pgm από Υποφακέλους ---\n');

% Ορισμός Datastores για τις 4 κατηγορίες (Σαρώνει αυτόματα όλους τους υποφακέλους sX)
imds_hg  = imageDatastore('faces_dataset/hair/glasses', 'IncludeSubfolders', true, 'FileExtensions', '.pgm');
imds_hng = imageDatastore('faces_dataset/hair/no_glasses', 'IncludeSubfolders', true, 'FileExtensions', '.pgm');
imds_nhg = imageDatastore('faces_dataset/no_hair/glasses', 'IncludeSubfolders', true, 'FileExtensions', '.pgm');
imds_nhng= imageDatastore('faces_dataset/no_hair/no_glasses', 'IncludeSubfolders', true, 'FileExtensions', '.pgm');

% Μετατροπή των εικόνων pgm σε διανύσματα-στήλες (Flattening)
X_hg  = loadAndFlatten(imds_hg);
X_hng = loadAndFlatten(imds_hng);
X_nhg = loadAndFlatten(imds_nhg);
X_nhng= loadAndFlatten(imds_nhng);

% --- ΠΕΙΡΑΜΑ Α: ΜΑΛΛΙΑ (Κλάση 1) vs ΧΩΡΙΣ ΜΑΛΛΙΑ (Κλάση 0) ---
X_hair_all = [X_hg, X_hng];     
X_nohair_all = [X_nhg, X_nhng]; 
[X_train_A, X_test_A, y_train_A, y_test_A] = splitTrainTest(X_hair_all, X_nohair_all, 0.8);

% --- ΠΕΙΡΑΜΑ Β: ΓΥΑΛΙΑ (Κλάση 1) vs ΧΩΡΙΣ ΓΥΑΛΙΑ (Κλάση 0) ---
X_glasses_all = [X_hg, X_nhg];     
X_noglasses_all = [X_hng, X_nhng]; 
[X_train_B, X_test_B, y_train_B, y_test_B] = splitTrainTest(X_glasses_all, X_noglasses_all, 0.8);

fprintf('Δεδομένα Μαλλιών -> Train: %d, Test: %d\n', size(X_train_A, 2), size(X_test_A, 2));
fprintf('Δεδομένα Γυαλιών -> Train: %d, Test: %d\n\n', size(X_train_B, 2), size(X_test_B, 2));

%% ΕΚΤΕΛΕΣΗ ΠΕΙΡΑΜΑΤΟΣ Α: ΜΑΛΛΙΑ vs ΧΩΡΙΣ ΜΑΛΛΙΑ
fprintf('==================================================\n');
fprintf('   ΕΚΤΕΛΕΣΗ ΠΕΙΡΑΜΑΤΟΣ Α: ΜΑΛΛΙΑ vs ΧΩΡΙΣ ΜΑΛΛΙΑ   \n');
fprintf('==================================================\n');

% --- Fisher LDA ---
[w_A, mu1_A, mu0_A] = train_LDA(X_train_A, y_train_A);
y_pred_lda_A = test_LDA(X_test_A, w_A, mu1_A, mu0_A);
evaluatePerformance(y_test_A, y_pred_lda_A, 'Fisher LDA (Μαλλιά)');

% --- K-Means (L2 Norm - Mean) ---
[c1_L2_A, c0_L2_A] = run_KMeans_L2(X_train_A, y_train_A);
y_pred_kmL2_A = test_KMeans_L2(X_test_A, c1_L2_A, c0_L2_A);
evaluatePerformance(y_test_A, y_pred_kmL2_A, 'K-Means L2 (Μαλλιά)');

% --- K-Means (L1 Norm - Median) ---
[c1_L1_A, c0_L1_A] = run_KMeans_L1(X_train_A, y_train_A);
y_pred_kmL1_A = test_KMeans_L1(X_test_A, c1_L1_A, c0_L1_A);
evaluatePerformance(y_test_A, y_pred_kmL1_A, 'K-Means L1 (Μαλλιά)');

plot_LDA_Projections(X_test_A, w_A, y_test_A, 'Μαλλιά');
plot_KMeans_Clusters(X_train_A, y_train_A, c1_L2_A, c0_L2_A, c1_L1_A, c0_L1_A, 'Μαλλιά');


%% ΕΚΤΕΛΕΣΗ ΠΕΙΡΑΜΑΤΟΣ Β: ΓΥΑΛΙΑ vs ΧΩΡΙΣ ΓΥΑΛΙΑ
fprintf('\n==================================================\n');
fprintf('   ΕΚΤΕΛΕΣΗ ΠΕΙΡΑΜΑΤΟΣ Β: ΓΥΑΛΙΑ vs ΧΩΡΙΣ ΓΥΑΛΙΑ   \n');
fprintf('==================================================\n');

% --- Fisher LDA ---
[w_B, mu1_B, mu0_B] = train_LDA(X_train_B, y_train_B);
y_pred_lda_B = test_LDA(X_test_B, w_B, mu1_B, mu0_B);
evaluatePerformance(y_test_B, y_pred_lda_B, 'Fisher LDA (Γυαλιά)');

% --- K-Means (L2 Norm - Mean) ---
[c1_L2_B, c0_L2_B] = run_KMeans_L2(X_train_B, y_train_B);
y_pred_kmL2_B = test_KMeans_L2(X_test_B, c1_L2_B, c0_L2_B);
evaluatePerformance(y_test_B, y_pred_kmL2_B, 'K-Means L2 (Γυαλιά)');

% --- K-Means (L1 Norm - Median) ---
[c1_L1_B, c0_L1_B] = run_KMeans_L1(X_train_B, y_train_B);
y_pred_kmL1_B = test_KMeans_L1(X_test_B, c1_L1_B, c0_L1_B);
evaluatePerformance(y_test_B, y_pred_kmL1_B, 'K-Means L1 (Γυαλιά)');

plot_LDA_Projections(X_test_B, w_B, y_test_B, 'Γυαλιά');
plot_KMeans_Clusters(X_train_B, y_train_B, c1_L2_B, c0_L2_B, c1_L1_B, c0_L1_B, 'Γυαλιά');


%% 4. ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ (FUNCTIONS)

% Συνάρτηση Flattening Εικόνων
function X = loadAndFlatten(imds)
    X = [];
    while hasdata(imds)
        img = read(imds);
        X = [X, double(img(:))]; 
    end
end

% Συνάρτηση Διαχωρισμού Train/Test
function [X_train, X_test, y_train, y_test] = splitTrainTest(X_class1, X_class0, trainRatio)
    n1 = size(X_class1, 2);
    idx1 = randperm(n1);
    numTrain1 = round(trainRatio * n1);
    X_train1 = X_class1(:, idx1(1:numTrain1));
    X_test1 = X_class1(:, idx1(numTrain1+1:end));
    
    n0 = size(X_class0, 2);
    idx0 = randperm(n0);
    numTrain0 = round(trainRatio * n0);
    X_train0 = X_class0(:, idx0(1:numTrain0));
    X_test0 = X_class0(:, idx0(numTrain0+1:end));
    
    X_train = [X_train1, X_train0];
    X_test = [X_test1, X_test0];
    y_train = [ones(1, numTrain1), zeros(1, numTrain0)];
    y_test = [ones(1, n1 - numTrain1), zeros(1, n0 - numTrain0)];
end

% Fisher LDA: Εκπαίδευση
function [w_star, mu1, mu0] = train_LDA(X_train, y_train)
    X1 = X_train(:, y_train == 1);
    X0 = X_train(:, y_train == 0);
    mu1 = mean(X1, 2);
    mu0 = mean(X0, 2);
    
    % Regularization για αποφυγή ιδιομορφίας (Singularity)
    S1 = cov(X1') + eye(size(X_train, 1)) * 1e-4; 
    S0 = cov(X0') + eye(size(X_train, 1)) * 1e-4; 
    S_intra = S1 + S0; 
    
    w_star = S_intra \ (mu1 - mu0); 
end

% Fisher LDA: Έλεγχος
function y_pred = test_LDA(X_test, w, mu1, mu0)
    proj_X = w' * X_test;
    proj_mu1 = w' * mu1; 
    proj_mu0 = w' * mu0;
    dist1 = abs(proj_X - proj_mu1);
    dist0 = abs(proj_X - proj_mu0);
    y_pred = dist1 < dist0; 
end

% K-Means L2 (Mean): Εκπαίδευση
function [c1, c0] = run_KMeans_L2(X_train, y_train)
    c1 = mean(X_train(:, y_train == 1), 2); 
    c0 = mean(X_train(:, y_train == 0), 2);
    max_iter = 20; epsilon = 1e-4;
    for iter = 1:max_iter
        old_c1 = c1; old_c0 = c0;
        d1 = sum((X_train - c1).^2, 1); 
        d0 = sum((X_train - c0).^2, 1); 
        labels = d1 < d0;
        if any(labels == 1), c1 = mean(X_train(:, labels == 1), 2); end 
        if any(labels == 0), c0 = mean(X_train(:, labels == 0), 2); end 
        if (sum((c1 - old_c1).^2) + sum((c0 - old_c0).^2)) < epsilon 
            break;
        end
    end
end

% K-Means L2: Έλεγχος
function y_pred = test_KMeans_L2(X_test, c1, c0)
    d1 = sum((X_test - c1).^2, 1);
    d0 = sum((X_test - c0).^2, 1);
    y_pred = d1 < d0;
end

% K-Means L1 (Median): Εκπαίδευση
function [c1, c0] = run_KMeans_L1(X_train, y_train)
    c1 = median(X_train(:, y_train == 1), 2); 
    c0 = median(X_train(:, y_train == 0), 2); 
    max_iter = 20; epsilon = 1e-4;
    for iter = 1:max_iter
        old_c1 = c1; old_c0 = c0;
        d1 = sum(abs(X_train - c1), 1); 
        d0 = sum(abs(X_train - c0), 1); 
        labels = d1 < d0;
        if any(labels == 1), c1 = median(X_train(:, labels == 1), 2); end 
        if any(labels == 0), c0 = median(X_train(:, labels == 0), 2); end 
        if (sum((c1 - old_c1).^2) + sum((c0 - old_c0).^2)) < epsilon
            break;
        end
    end
end

% K-Means L1: Έλεγχος
function y_pred = test_KMeans_L1(X_test, c1, c0)
    d1 = sum(abs(X_test - c1), 1);
    d0 = sum(abs(X_test - c0), 1); 
    y_pred = d1 < d0;
end

% Υπολογισμός Μητρώου Σύγχυσης και Μετρικών Απόδοσης
function evaluatePerformance(y_true, y_pred, titleStr)
    TP = sum(y_true == 1 & y_pred == 1); 
    FN = sum(y_true == 1 & y_pred == 0); 
    FP = sum(y_true == 0 & y_pred == 1); 
    TN = sum(y_true == 0 & y_pred == 0); 
    
    fprintf('=== %s ===\n', titleStr);
    fprintf('Confusion Matrix:\n'); 
    fprintf('\t\tPredicted 1\tPredicted 0\n');
    fprintf('Actual 1:\t   %d\t\t   %d\n', TP, FN);
    fprintf('Actual 0:\t   %d\t\t   %d\n', FP, TN);
    
    Accuracy  = (TP + TN) / (TP + TN + FP + FN);
    Precision = TP / (TP + FP + eps);
    Recall    = TP / (TP + FN + eps); 
    Specificity = TN / (TN + FP + eps);
    F1_score  = 2 * (Precision * Recall) / (Precision + Recall + eps); 
    
    fprintf('Accuracy:    %.2f%%\n', Accuracy * 100);
    fprintf('Precision:   %.2f%%\n', Precision * 100);
    fprintf('Recall:      %.2f%%\n', Recall * 100);
    fprintf('Specificity: %.2f%%\n', Specificity * 100);
    fprintf('F1-Score:    %.2f%%\n', F1_score * 100);
    fprintf('--------------------------------------------------\n');
end

% Οπτικοποίηση Ιστογράμματος Προβολών Fisher LDA
function plot_LDA_Projections(X_test, w, y_test, titleStr)
    proj_X = w' * X_test; 
    figure('Name', ['LDA Projections - ' titleStr]);
    hold on;
    histogram(proj_X(y_test == 1), 'FaceColor', 'g', 'FaceAlpha', 0.5, 'DisplayName', 'Κλάση 1');
    histogram(proj_X(y_test == 0), 'FaceColor', 'r', 'FaceAlpha', 0.5, 'DisplayName', 'Κλάση 0');
    title(['Προβολή Test Δειγμάτων στον άξονα Fisher - ' titleStr]);
    xlabel('Τιμή Προβολής (w^t * X)'); ylabel('Συχνότητα');
    legend('show'); grid on; hold off;
end

function plot_KMeans_Clusters(X_train, y_train, c1_L2, c0_L2, c1_L1, c0_L1, titleStr)
    % Χρήση SVD για μείωση διαστάσεων στα 2 επικρατέστερα χαρακτηριστικά προβολής
    [U, ~, ~] = svd(X_train - mean(X_train, 2), 'econ');
    P = U(:, 1:2); 
    
    X_proj = P' * X_train;
    c1_L2_p = P' * c1_L2; c0_L2_p = P' * c0_L2;
    c1_L1_p = P' * c1_L1; c0_L1_p = P' * c0_L1;
    
    figure('Name', ['K-Means Space - ' titleStr]);
    hold on;
    
    scatter(X_proj(1, y_train==1), X_proj(2, y_train==1), 20, 'g', 'filled', 'MarkerFaceAlpha', 0.3, 'DisplayName', 'Δείγματα Κλάσης 1');
    scatter(X_proj(1, y_train==0), X_proj(2, y_train==0), 20, 'r', 'filled', 'MarkerFaceAlpha', 0.3, 'DisplayName', 'Δείγματα Κλάσης 0');
    
    % Σχεδίαση Κέντρων L2 (Mean)
    plot(c1_L2_p(1), c1_L2_p(2), 'ko', 'MarkerSize', 11, 'MarkerFaceColor', 'g', 'LineWidth', 2, 'DisplayName', 'Κέντρο C1 (L2-Mean)');
    plot(c0_L2_p(1), c0_L2_p(2), 'ko', 'MarkerSize', 11, 'MarkerFaceColor', 'r', 'LineWidth', 2, 'DisplayName', 'Κέντρο C0 (L2-Mean)');
    
    % Σχεδίαση Κέντρων L1 (Median)
    plot(c1_L1_p(1), c1_L1_p(2), 'kd', 'MarkerSize', 11, 'MarkerFaceColor', 'cyan', 'LineWidth', 2, 'DisplayName', 'Κέντρο C1 (L1-Median)');
    plot(c0_L1_p(1), c0_L1_p(2), 'kd', 'MarkerSize', 11, 'MarkerFaceColor', 'magenta', 'LineWidth', 2, 'DisplayName', 'Κέντρο C0 (L1-Median)');
    
    title(['Χώρος Χαρακτηριστικών και Κέντρα K-Means - ' titleStr]);
    xlabel('Συνιστώσα Προβολής 1'); ylabel('Συνιστώσα Προβολής 2');
    legend('show', 'Location', 'best'); grid on; hold off;
end