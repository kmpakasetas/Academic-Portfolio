close all; clear; clc;


vidObj = VideoReader('video2.mp4'); 
numFrames = vidObj.NumFrames;


window = 7;           % Παράθυρο για Lucas-Kanade και Corners
thresCorner = 0.05;    % Κατώφλι για ανίχνευση γωνιών
thresOF = 0.001;      % Κατώφλι για οπτική ροή
STEP_DENSE = 5;      % Βήμα για την αναπαράσταση της πυκνής ροής

% Προετοιμασία παραθύρου εμφάνισης
figure('Name', 'Ερώτημα 3: Σύγκριση Αραιής vs Πυκνής Οπτικής Ροής', 'Position', [50, 50, 1400, 600]);

for i = 1:numFrames-1
    % Ανάγνωση frames
    frame1 = read(vidObj, i);
    frame2 = read(vidObj, i+1);
    
    % Προεπεξεργασία (Resize στο 50% και μετατροπή σε Gray/Double)
    im1 = im2double(rgb2gray(imresize(frame1, 0.5)));
    im2 = im2double(rgb2gray(imresize(frame2, 0.5)));

    % --- ΥΠΟΛΟΓΙΣΜΟΙ ---
    
    %  Υπολογισμός Πυκνής Ροής 
    [u, v] = calculate_of(im1, im2, window, thresOF);
    
    %  Ανίχνευση Γωνιών 
    [rows, cols] = cornerDetection(im1, window, thresCorner);

    %  Εύρεση Αραιής Ροής
    % Παίρνουμε τις τιμές u, v ΜΟΝΟ από τις θέσεις των γωνιών
    r_idx = round(rows); 
    c_idx = round(cols);
    u_sparse = zeros(size(r_idx));
    v_sparse = zeros(size(r_idx));
    
    for k = 1:length(r_idx)
        % Εξαγωγή της ταχύτητας από το συγκεκριμένο pixel της γωνίας
        u_sparse(k) = u(r_idx(k), c_idx(k));
        v_sparse(k) = v(r_idx(k), c_idx(k));
    end

    % --- ΑΠΕΙΚΟΝΙΣΗ (Σύγκριση) ---
    
    % ΑΡΙΣΤΕΡΑ: Αραιή Οπτική Ροή (Sparse Flow)
    subplot(1, 2, 1);
    imshow(im1); hold on;
    % Σχεδίαση των γωνιών (σταυροί)
    plot(cols, rows, 'r+', 'MarkerSize', 3); 
    % Σχεδίαση των πράσινων βελών ΜΟΝΟ στις γωνίες
    quiver(cols, rows, u_sparse, v_sparse, 2, 'Color', 'g', 'LineWidth', 1.2);
    title(['Sparse Flow (Corners: ', num2str(length(rows)), ')']);
    hold off;

    %  Πυκνή Οπτική Ροή (Dense Flow - Έτοιμη αναπαράσταση)
    subplot(1, 2, 2);
    imshow(im1); hold on;
    % Δημιουργία πλέγματος (grid) για την έτοιμη συνάρτηση quiver
    [m, n] = size(u);
    [X, Y] = meshgrid(1:n, 1:m);
    % Σχεδίαση κόκκινων βελών σε όλη την εικόνα με βήμα STEP_DENSE
    quiver(X(1:STEP_DENSE:end, 1:STEP_DENSE:end), Y(1:STEP_DENSE:end, 1:STEP_DENSE:end), ...
           u(1:STEP_DENSE:end, 1:STEP_DENSE:end), v(1:STEP_DENSE:end, 1:STEP_DENSE:end), ...
           2, 'Color', 'r');
    title('Dense Optical Flow (Reference Grid)');
    hold off;

    drawnow;
end