function [MSE, D, X] = DictionaryLearning(D, Y, err, T0, numEpochs, X)
    % 6 ορίσματα εισόδου για απόλυτη συμβατότητα με τη main.m
    
    MSE = zeros(1, numEpochs);
    N = size(Y, 2);

    for epoch = 1:numEpochs
        disp(['epoch ', num2str(epoch)])
        
        % Βήμα 1: Αραιή Κωδικοποίηση (Sparse Coding)
        parfor i = 1:N
            X(:, i) = GenOMP(D, Y(:, i), T0, err);
        end
        
        % Βήμα 2: Ανανέωση Λεξικού (Dictionary Update)
        [D, X] = KSVD(D, X, Y);  
        
        % Υπολογισμός Μέσου Τετραγωνικού Σφάλματος Frobenius ανά block
        MSE(epoch) = norm(Y - D*X, 'fro')^2 / N;
        disp(['Mean MSE: ', num2str(MSE(epoch))])
    end
end