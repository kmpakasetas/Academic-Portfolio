% Ερώτημα 4: Προσαρμοσμένος κώδικας για ένα βίντεο
v = VideoReader('video2_low.avi');

% Παράμετροι
noi = 20;               
levels = 1;             
transform = 'affine';     
delta_p_init = [1 0 0; 0 1 0]; % Η αρχικοποίηση που επέλεξες
max_pairs = 15;         

% ΑΛΛΑΓΗ: Προετοιμασία πινάκων για την αποθήκευση των PSNR
psnr_seq_ecc = zeros(1, max_pairs); 
psnr_seq_lk = zeros(1, max_pairs);  

fprintf('Έναρξη επεξεργασίας για το video1_low με Custom Init...\n');

for k = 1:max_pairs
    % Ανάγνωση διαδοχικών πλαισίων
    img_temp = double(read(v, k));   
    img_curr = double(read(v, k+1)); 
    
    try
        % Εκτέλεση αλγορίθμων
        [res, res_lk, mse, rho, mselk] = ecc_lk_alignment(img_curr, img_temp, levels, noi, transform, delta_p_init);
        
        % Αποθήκευση των τελικών τιμών PSNR από την τελευταία επανάληψη
        % Χρησιμοποιούμε mse(end) και mselk(end)
        psnr_seq_ecc(k) = 10 * log10((255^2) / mse(end));
        psnr_seq_lk(k) = 10 * log10((255^2) / mselk(end));
        
        fprintf('Ζεύγος %d: ECC = %.2f dB, LK = %.2f dB\n', k, psnr_seq_ecc(k), psnr_seq_lk(k));
    catch
        psnr_seq_ecc(k) = NaN;
        psnr_seq_lk(k) = NaN;
        fprintf('Αποτυχία στο ζεύγος %d\n', k);
    end
end

% Σχεδίαση Τελικού Διαγράμματος
figure;
plot(psnr_seq_ecc, 'k-o', 'LineWidth', 2, 'MarkerFaceColor', 'k'); hold on;
plot(psnr_seq_lk, 'r--s', 'LineWidth', 2);
grid on;
title('PSNR ανά Ζεύγος Πλαισίων (Custom Initialization)');
xlabel('Αριθμός Ζεύγους (Frame Pair)');
ylabel('Final PSNR (dB)');
legend('ECC', 'Lucas-Kanade');