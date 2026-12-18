
close all; clc; clear;

% Ορισμός μεγέθους για τον SIFT (μην το αλλάξεις αυτό)
sift_size = [256, 256]; 

img_file1 = 'erotima6_myphoto1.jpg'; 
img_file2 = 'erotima6_myphoto2.jpg';

%% --- Επεξεργασία Εικόνας 1 ---
fprintf('Επεξεργασία Εικόνας 1...\n');
img_orig1 = imread(img_file1); % Κρατάμε την αυθεντική HD εικόνα
% Φτιάχνουμε αντίγραφο για τον SIFT
img_raw = imresize(img_orig1, sift_size); 

% Υπολογισμός αναλογίας (Scaling Factor) για να διορθώσουμε τα σημεία μετά
scale1_y = size(img_orig1, 1) / sift_size(1);
scale1_x = size(img_orig1, 2) / sift_size(2);

if size(img_raw, 3) == 3
    img = rgb2gray(img_raw);
else
    img = img_raw;
end
img = double(img) / 255;

% Κλήση SIFT (τρέχει στη μικρή εικόνα)
SIFT_feature; 

des1 = descriptor;
loc1 = locs; % Συντεταγμένες στη μικρή κλίμακα

%% --- Επεξεργασία Εικόνας 2 ---
fprintf('Επεξεργασία Εικόνας 2...\n');
img_orig2 = imread(img_file2); % Κρατάμε την αυθεντική HD εικόνα
img_raw = imresize(img_orig2, sift_size);

% Υπολογισμός αναλογίας για τη 2η εικόνα
scale2_y = size(img_orig2, 1) / sift_size(1);
scale2_x = size(img_orig2, 2) / sift_size(2);

if size(img_raw, 3) == 3
    img = rgb2gray(img_raw);
else
    img = img_raw;
end
img = double(img) / 255;

% Κλήση SIFT
SIFT_feature;

des2 = descriptor;
loc2 = locs;

%% --- Αλγόριθμος Αντιστοίχισης (Lowe's Ratio Test) ---
fprintf('Υπολογισμός αντιστοιχιών...\n');
distRatio = 0.8; 
matched_points = [];

if size(des2, 1) < 2
    warning('Η Εικόνα 2 έχει λιγότερα από 2 σημεία!');
    return;
end

for i = 1:size(des1, 1)
    vec = des1(i, :);
    diffs = des2 - repmat(vec, size(des2, 1), 1);
    dists = sqrt(sum(diffs.^2, 2));
    [sorted_dists, idx] = sort(dists, 'ascend');
    
    if sorted_dists(1) / sorted_dists(2) < distRatio
        idx2 = idx(1);
        
        % ΕΔΩ Η ΑΛΛΑΓΗ: Πολλαπλασιάζουμε με τα scales για να πάμε στην HD εικόνα
        % locs είναι [x, y] (ή [col, row])
        pt1 = [loc1(i, 1) * scale1_x, loc1(i, 2) * scale1_y];
        pt2 = [loc2(idx2, 1) * scale2_x, loc2(idx2, 2) * scale2_y];
        
        matched_points = [matched_points; pt1, pt2];
    end
end

%% --- Εμφάνιση Αποτελεσμάτων (Υψηλή Ανάλυση) ---
figure('Name', 'Final Matching High Quality');

if isempty(matched_points)
    disp('Δεν βρέθηκαν κοινά σημεία.');
    imshow([img_orig1, img_orig2], []); 
else
    fprintf('Βρέθηκαν %d ταιριάσματα (Tentative).\n', size(matched_points, 1));
    
    % Προετοιμασία εμφάνισης (αν έχουν διαφορετικό ύψος οι HD εικόνες)
    rows1 = size(img_orig1, 1);
    rows2 = size(img_orig2, 1);
    
    if rows1 > rows2
        img_orig2 = padarray(img_orig2, [rows1-rows2, 0], 0, 'post');
    elseif rows2 > rows1
        img_orig1 = padarray(img_orig1, [rows2-rows1, 0], 0, 'post');
    end
    
    combined_img = [img_orig1, img_orig2]; % Ένωση των HD εικόνων
    imshow(combined_img, []);
    hold on;
    
    shift_x = size(img_orig1, 2); % Η μετατόπιση βάσει της HD εικόνας
    
    for k = 1:size(matched_points, 1)
        x1 = matched_points(k, 1);
        y1 = matched_points(k, 2);
        x2 = matched_points(k, 3) + shift_x; 
        y2 = matched_points(k, 4);
        
        plot([x1, x2], [y1, y2], 'g-', 'LineWidth', 1);s
        plot(x1, y1, 'r+', 'MarkerSize', 5);
        plot(x2, y2, 'b+', 'MarkerSize', 5);
    end
    title('Question 6: High Resolution Tentative Matches');
    hold off;
end