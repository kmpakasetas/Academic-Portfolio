video_filename = 'sevenup.m4v'; 
video = VideoReader(video_filename);
frame = readFrame(video);

W = 55;
H = 100; 

figure('Name', 'Αρχικοποίηση Kalman'); imshow(frame); title('ΚΛΙΚ στο ΚΕΝΤΡΟ του 7Up');
[x_init, y_init] = ginput(1); close;
if isempty(x_init) || isnan(x_init), x_init = 265; y_init = 145; end

% ΑΡΧΙΚΟΠΟΙΗΣΗ ΠΙΝΑΚΩΝ KALMAN 
dt = 1; % Χρονικό βήμα (1 frame)

% Διάνυσμα Κατάστασης X = [x, y, v_x, v_y]'
X = [x_init; y_init; 0; 0]; 

% Πίνακας Μετάβασης Α (Κίνηση με Σταθερή Ταχύτητα)
A = [1 0 dt 0; 
     0 1 0  dt; 
     0 0 1  0; 
     0 0 0  1];

% Πίνακας Παρατήρησης H_mat (ΑΛΛΑΓΗ ΟΝΟΜΑΤΟΣ ΕΔΩ ΓΙΑ ΝΑ ΜΗΝ ΧΤΥΠΑΕΙ ΜΕ ΤΟ H)
H_mat = [1 0 0 0; 
         0 1 0 0];

% Πίνακες Θορύβου (Tuning)
Q = eye(4) * 5;     % Process Noise (Αβεβαιότητα στην κίνηση του χεριού)
R = eye(2) * 10;    % Measurement Noise (Αβεβαιότητα στις ακμές)
P = eye(4) * 100;   % Αρχική αβεβαιότητα (Covariance)

fig = figure('Name', 'Kalman Filter Tracking');
out_video = VideoWriter('result_kalman_seven_up.avi');
open(out_video);

while hasFrame(video)
    frame = readFrame(video);
    if size(frame, 3) == 3, gray_frame = rgb2gray(frame); else, gray_frame = frame; end
    
   
    %  ΠΡΟΒΛΕΨΗ (PREDICTION)
  
    X_pred = A * X;
    P_pred = A * P * A' + Q;
    
    
    %  ΕΞΑΓΩΓΗ ΜΕΤΡΗΣΗΣ Z (Measurement)
   
    window_size = 100;
    c_min = max(1, round(X_pred(1) - window_size/2));
    c_max = min(size(gray_frame, 2), round(X_pred(1) + window_size/2));
    r_min = max(1, round(X_pred(2) - window_size/2));
    r_max = min(size(gray_frame, 1), round(X_pred(2) + window_size/2));
    
    window = gray_frame(r_min:r_max, c_min:c_max);
    edges = edge(window, 'canny');
    dist_map = bwdist(edges);
    
    best_d = inf;
    Z = [X_pred(1); X_pred(2)]; % Προεπιλογή: εμπιστεύεται την πρόβλεψη
    
    for dx = -15:3:15
        test_x = round(X_pred(1) + dx) - c_min + 1;
        test_y = round(y_init) - r_min + 1; 
        
        left_x = round(test_x - W/2);
        right_x = round(test_x + W/2);
        y_samples = round(test_y + H/4 : 5 : test_y + H/2); 
        
        valid = y_samples > 0 & y_samples <= size(dist_map,1) & ...
                left_x > 0 & left_x <= size(dist_map,2) & ...
                right_x > 0 & right_x <= size(dist_map,2);
        y_samples = y_samples(valid);
        
        if ~isempty(y_samples)
            idx_l = sub2ind(size(dist_map), y_samples, repmat(left_x, size(y_samples)));
            idx_r = sub2ind(size(dist_map), y_samples, repmat(right_x, size(y_samples)));
            d = mean([dist_map(idx_l), dist_map(idx_r)]);
            
            if d < best_d
                best_d = d;
                Z = [test_x + c_min - 1; test_y + r_min - 1];
            end
        end
    end
    
    
    %  ΕΝΗΜΕΡΩΣΗ (UPDATE)
 
    if best_d > 10
        X = X_pred;
        P = P_pred;
    else
        % Χρήση του H_mat αντί για H
        K = P_pred * H_mat' / (H_mat * P_pred * H_mat' + R);
        X = X_pred + K * (Z - H_mat * X_pred);
        P = (eye(4) - K * H_mat) * P_pred;
    end
    
    %  Εμφάνιση 
    imshow(frame, 'Parent', gca); hold on;
    
    bbox_x = X(1) - W/2;
    bbox_y = X(2) - H/2;
    rectangle('Position', [bbox_x, bbox_y, W, H], 'EdgeColor', 'r', 'LineWidth', 2);
    plot(X_pred(1), X_pred(2), 'b+', 'MarkerSize', 10, 'LineWidth', 2);
    
    hold off; drawnow limitrate;
    
    current_F = getframe(fig);
    if ~exist('base_size', 'var'), base_size = [size(current_F.cdata, 1), size(current_F.cdata, 2)]; end
    writeVideo(out_video, imresize(current_F.cdata, base_size));
end
close(out_video);
disp('Φίλτρο Kalman Ολοκληρώθηκε!');