%% ΑΣΚΗΣΗ 1: Φιλτράρισμα στο πεδίο συχνοτήτων

%% --- Βήμα 1: Προεπεξεργασία & Κεντράρισμα ---


img = imread('moon.jpg');

% Έλεγχος αν η εικόνα είναι έγχρωμη (RGB) και μετατροπή σε ασπρόμαυρη (Grayscale)
if size(img, 3) == 3
    img = rgb2gray(img);
end


img = double(img);

% ΓΡΑΜΜΙΚΟΣ ΜΕΤΑΣΧΗΜΑΤΙΣΜΟΣ (Contrast Stretching) στο [0, 255]
f_min = min(img(:)); % Ελάχιστη τιμή φωτεινότητας αρχικής εικόνας
f_max = max(img(:)); % Μέγιστη τιμή φωτεινότητας αρχικής εικόνας

img_scaled = ((img - f_min) / (f_max - f_min)) * 255;

% ΚΕΝΤΡΑΡΙΣΜΑ ΣΥΧΝΟΤΗΤΩΝ (Μετατόπιση του (0,0) στο κέντρο)
[M, N] = size(img_scaled); % Διαστάσεις εικόνας (M γραμμές, N στήλες)


[X, Y] = meshgrid(1:N, 1:M);


img_centered = img_scaled .* ((-1).^(X + Y));


figure('Name', 'Βήμα 1: Προεπεξεργασία');
subplot(1, 2, 1);
imshow(uint8(img)); 
title('Αρχική Εικόνα (moon.jpg)');

subplot(1, 2, 2);
imshow(uint8(img_scaled)); 
title('Μετά τον Γραμμικό Μετασχηματισμό');


%% --- Βήμα 2: Υλοποίηση 2D-DFT (Μέθοδος Γραμμών - Στηλών) ---

% Αρχικοποίηση κενού πίνακα ίδιου μεγέθους για την αποθήκευση του 2D-DFT
F = zeros(M, N);

% Εφαρμογή 1D-DFT σε κάθε ΓΡΑΜΜΗ της κεντραρισμένης εικόνας
for i = 1:M
    F(i, :) = fft(img_centered(i, :));
end

% Εφαρμογή 1D-DFT σε κάθε ΣΤΗΛΗ του πίνακα F (πάνω στο αποτέλεσμα της Φάσης 1)
for j = 1:N
    F(:, j) = fft(F(:, j));
end

%% --- Βήμα 3: Απεικόνιση Πλάτους (Linear και Log Scale) ---

% Υπολογισμός του πλάτους του μιγαδικού μετασχηματισμού Fourier
magnitude = abs(F);


magnitude_log = log(1 + magnitude);


figure('Name', 'Βήμα 3: Φάσμα Συχνοτήτων (2D-DFT)');
subplot(1, 2, 1);
imshow(magnitude, []); 
title('Γραμμική Κλίμακα (Linear Scale)');

subplot(1, 2, 2);
imshow(magnitude_log, []); 
title('Λογαριθμική Κλίμακα (Log Scale)');

%% --- Βήμα 4: Φιλτράρισμα με Κατωπερατό Φίλτρο ---


D0 = 30; 


u0 = floor(M/2) + 1;
v0 = floor(N/2) + 1;

% Δημιουργία της μάσκας του φίλτρου H(u,v) 
H = zeros(M, N);

% Υπολογισμός της απόστασης κάθε συχνότητας από το κέντρο
for u = 1:M
    for v = 1:N
        
        D = sqrt((u - u0)^2 + (v - v0)^2);
        
        
        if D <= D0
            H(u,v) = 1;
        end
    end
end


G = F .* H;


figure('Name', 'Βήμα 4: Μάσκα Κατωπερατού Φίλτρου');
imshow(H, []);
title(['Ιδανικό Κατωπερατό Φίλτρο (D0 = ' , num2str(D0), ')']);

%% --- Βήμα 5: Αντίστροφος Μετασχηματισμός (2D-IDFT) ---


g_spatial_centered = zeros(M, N);

% 1D-IDFT σε κάθε ΣΤΗΛΗ του φιλτραρισμένου πίνακα G
for j = 1:N
    g_spatial_centered(:, j) = ifft(G(:, j));
end

% 1D-IDFT σε κάθε ΓΡΑΜΜΗ του αποτελέσματος 
for i = 1:M
    g_spatial_centered(i, :) = ifft(g_spatial_centered(i, :));
end


%% --- Βήμα 6: Επαναφορά (Αντίστροφο Κεντράρισμα) ---

%
% Κρατάμε μόνο το πραγματικό μέρος (real) για να σβήσουμε απειροελάχιστα σφάλματα στρογγυλοποίησης μιγαδικών
g_final = real(g_spatial_centered) .* ((-1).^(X + Y));


%% --- Εμφάνιση Figure 4: Τελική Σύγκριση Αποτελεσμάτων ---
figure('Name', 'Βήματα 5 & 6: Τελικό Αποτέλεσμα Φιλτραρίσματος');
subplot(1, 2, 1);
imshow(uint8(img_scaled)); 
title('Αρχική Εικόνα (Scaled)');

subplot(1, 2, 2);
imshow(g_final, []); 
title(['Φιλτραρισμένη Εικόνα (Lowpass, D0 = ', num2str(D0), ')']);