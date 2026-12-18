function [D, X] = KSVD(D, X, Y)
    K = size(D, 2);
    
    for k = 1:K
        % 1. Εύρεση των δεικτών όπου το k-οστό άτομο χρησιμοποιείται 
        ind = find(X(k, :) ~= 0);
        if isempty(ind)
            continue;
        end
        
        % 2. Υπολογισμός σφάλματος χωρίς το k-οστό άτομο (Σχέση 6) [cite: 70, 78]
        X_temp = X;
        X_temp(k, :) = 0;
        E = Y - D * X_temp;
        
        % 3. Απομόνωση στηλών σφάλματος 
        E_reduced = E(:, ind);
        
        % 4. Ανάλυση SVD για προσέγγιση τάξης 1 (Σελίδα 6 εκφώνησης) [cite: 75, 77, 78]
        [U, S_mat, V] = svd(E_reduced, 'econ');
        
        % 5. Ανανέωση του ατόμου και των συντελεστών 
        D(:, k) = U(:, 1);
        X(k, ind) = S_mat(1,1) * V(:, 1)';
    end
end