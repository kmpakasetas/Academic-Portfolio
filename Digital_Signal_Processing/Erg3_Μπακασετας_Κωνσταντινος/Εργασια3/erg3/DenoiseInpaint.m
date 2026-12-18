function Y_recon = DenoiseInpaint(D, Y_corrupted, T0, epsilon)
    % D: Το εκπαιδευμένο λεξικό (64 x 256)
    % Y_corrupted: Τα blocks της κατεστραμμένης εικόνας (64 x #blocks)
    % T0: Μέγιστος αριθμός ατόμων
    % epsilon: Κατώφλι σφάλματος
    
    [n, num_blocks] = size(Y_corrupted);
    K = size(D, 2);
    Y_recon = zeros(n, num_blocks);
    
    % Χρήση parfor για μέγιστη ταχύτητα
    parfor i = 1:num_blocks
        y = Y_corrupted(:, i);
        
        % Έλεγχος αν το block περιέχει ελλείπουσα πληροφορία (Inpainting)
        missing_pixels = (y == 0);
        
        if any(missing_pixels) && sum(~missing_pixels) > 0
            % --- ΥΛΟΠΟΙΗΣΗ MASKED OMP ΓΙΑ INPAINTING ---
            valid_idx = ~missing_pixels; 
            y_valid = y(valid_idx);      
            D_valid = D(valid_idx, :);   
            
            % Κανονικοποίηση των στηλών του μειωμένου λεξικού
            norms_D = sqrt(sum(D_valid.^2, 1));
            norms_D(norms_D == 0) = 1;
            D_valid_norm = D_valid ./ norms_D;
            
            x_sparse = zeros(K, 1);
            r = y_valid;
            S = [];
            x_S = []; % 🛠️ ΔΙΟΡΘΩΣΗ: Αρχικοποίηση της x_S για να μην χτυπάει το parfor warning
            
            % OMP loop στα έγκυρα pixels μόνο
            while (norm(r, 2) > epsilon) && (length(S) < T0)
                [~, k_star] = max(abs(D_valid_norm' * r));
                if ~any(S == k_star)
                    S = [S, k_star];
                else
                    break;
                end
                
                % Επίλυση ελαχίστων τετραγώνων πάνω στα διαθέσιμα pixels
                D_S = D_valid_norm(:, S);
                x_S = D_S \ y_valid;
                r = y_valid - D_S * x_S;
            end
            
            if ~isempty(S) && ~isempty(x_S)
                x_sparse(S) = x_S;
            end
            
            % ΑΝΑΚΑΤΑΣΚΕΥΗ με το πλήρες λεξικό D
            Y_recon(:, i) = D * (x_sparse ./ norms_D');
            
        else
            % --- ΚΛΑΣΙΚΟ OMP ΓΙΑ DENOISING ---
            norm_y = norm(y, 2);
            if norm_y < 1e-4
                Y_recon(:, i) = y;
                continue;
            end
            y_norm = y / norm_y;
            
            x_sparse = zeros(K, 1);
            r = y_norm;
            S = [];
            x_S_denoise = []; % 🛠️ ΔΙΟΡΘΩΣΗ: Αρχικοποίηση ξεχωριστής μεταβλητής για το Denoising
            
            while (norm(r, 2) > epsilon) && (length(S) < T0)
                [~, k_star] = max(abs(D' * r));
                if ~any(S == k_star)
                    S = [S, k_star];
                else
                    break;
                end
                D_S = D(:, S);
                x_S_denoise = D_S \ y_norm;
                r = y_norm - D_S * x_S_denoise;
            end
            
            if ~isempty(S) && ~isempty(x_S_denoise)
                x_sparse(S) = x_S_denoise;
            end
            Y_recon(:, i) = (D * x_sparse) * norm_y;
        end
    end
end