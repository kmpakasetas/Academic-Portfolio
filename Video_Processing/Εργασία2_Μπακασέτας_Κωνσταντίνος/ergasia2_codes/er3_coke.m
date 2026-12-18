image_folder = 'Coke/img'; % Προσαρμόστε το path αν χρειάζεται
image_files = dir(fullfile(image_folder, '*.jpg'));
if isempty(image_files), image_files = dir(fullfile(image_folder, '*.png')); end
if isempty(image_files), error('Δεν βρέθηκαν εικόνες!'); end

num_frames = length(image_files);
frame = imread(fullfile(image_folder, image_files(1).name));

W = 30; 
H_box = 75; % Ονομασία H_box για αποφυγή conflict με τον πίνακα H_mat

figure('Name', 'Αρχικοποίηση Kalman Coke'); imshow(frame); title('ΚΛΙΚ στο ΚΕΝΤΡΟ της Coke');
[x_init, y_init] = ginput(1); close;
if isempty(x_init) || isnan(x_init), x_init = 300; y_init = 210; end

% --- 1. ΑΡΧΙΚΟΠΟΙΗΣΗ ΠΙΝΑΚΩΝ KALMAN ---
dt = 1; 

% Διάνυσμα Κατάστασης X = [x, y, theta, v_x, v_y, v_theta]'
X = [x_init; y_init; 0; 0; 0; 0]; 

% Πίνακας Μετάβασης Α (Κινηματικό Μοντέλο 6x6)
A = eye(6);
A(1, 4) = dt; A(2, 5) = dt; A(3, 6) = dt;

% Πίνακας Παρατήρησης H_mat (Μετράμε x, y, και theta)
H_mat = zeros(3, 6);
H_mat(1, 1) = 1; 
H_mat(2, 2) = 1; 
H_mat(3, 3) = 1;

% Πίνακες Θορύβου (Tuning parameters)
Q = diag([5, 5, 0.01, 10, 10, 0.05]); % Process Noise
R = diag([10, 10, 0.05]);             % Measurement Noise
P = eye(6) * 100;                     % Αρχική αβεβαιότητα

% Σημεία δειγματοληψίας (Το ίδιο κόλπο από το Particle Filter)
y_unrot = linspace(5, H_box/2, 15); 
x_unrot_left = repmat(-W/2, 1, length(y_unrot));
x_unrot_right = repmat(W/2, 1, length(y_unrot));

fig = figure('Name', 'Kalman Filter Tracking - Coke');
out_video = VideoWriter('result_kalman_coke.avi');
open(out_video);

for k = 1:num_frames
    frame = imread(fullfile(image_folder, image_files(k).name));
    if size(frame, 3) == 3, gray_frame = rgb2gray(frame); else, gray_frame = frame; end
    
    
    %  ΠΡΟΒΛΕΨΗ (PREDICTION)
    
    X_pred = A * X;
    P_pred = A * P * A' + Q;
    
    % Φραγμός στη γωνία για να μην περιστρέφεται τρελά η πρόβλεψη
    X_pred(3) = max(-0.5, min(0.5, X_pred(3)));
    
    
    %  ΕΞΑΓΩΓΗ ΜΕΤΡΗΣΗΣ Z
    
    window_size = 120;
    c_min = max(1, round(X_pred(1) - window_size/2));
    c_max = min(size(gray_frame, 2), round(X_pred(1) + window_size/2));
    r_min = max(1, round(X_pred(2) - window_size/2));
    r_max = min(size(gray_frame, 1), round(X_pred(2) + window_size/2));
    
    window = gray_frame(r_min:r_max, c_min:c_max);
    edges = edge(window, 'canny');
    dist_map = bwdist(edges);
    
    best_d = inf;
    Z = [X_pred(1); X_pred(2); X_pred(3)]; 
    
    % Τοπική αναζήτηση για το καλύτερο [x, y, theta]
    for dx = -15:5:15
        for dy = -10:5:10
            for dtheta = -0.1:0.05:0.1
                
                test_x = X_pred(1) + dx;
                test_y = X_pred(2) + dy;
                test_theta = X_pred(3) + dtheta;
                
                px = test_x - c_min + 1;
                py = test_y - r_min + 1;
                
                rot_x_left = round(px + x_unrot_left * cos(test_theta) - y_unrot * sin(test_theta));
                rot_y_left = round(py + x_unrot_left * sin(test_theta) + y_unrot * cos(test_theta));
                rot_x_right = round(px + x_unrot_right * cos(test_theta) - y_unrot * sin(test_theta));
                rot_y_right = round(py + x_unrot_right * sin(test_theta) + y_unrot * cos(test_theta));
                
                valid_l = rot_x_left >= 1 & rot_x_left <= size(dist_map, 2) & rot_y_left >= 1 & rot_y_left <= size(dist_map, 1);
                valid_r = rot_x_right >= 1 & rot_x_right <= size(dist_map, 2) & rot_y_right >= 1 & rot_y_right <= size(dist_map, 1);
                
                if sum(valid_l) < 3 || sum(valid_r) < 3
                    continue;
                end
                
                idx_l = sub2ind(size(dist_map), rot_y_left(valid_l), rot_x_left(valid_l));
                idx_r = sub2ind(size(dist_map), rot_y_right(valid_r), rot_x_right(valid_r));
                
                d = mean([dist_map(idx_l), dist_map(idx_r)]);
                
                if d < best_d
                    best_d = d;
                    Z = [test_x; test_y; test_theta];
                end
            end
        end
    end
    
    
    % ΕΝΗΜΕΡΩΣΗ (UPDATE)
    
    if best_d > 15
        X = X_pred;
        P = P_pred;
    else
        K = P_pred * H_mat' / (H_mat * P_pred * H_mat' + R);
        X = X_pred + K * (Z - H_mat * X_pred);
        P = (eye(6) - K * H_mat) * P_pred;
    end
    
    % --- Εμφάνιση ---
    imshow(frame, 'Parent', gca); hold on;
    
    est_x = X(1);
    est_y = X(2);
    est_theta = X(3);
    
    corners_x = [-W/2, W/2, W/2, -W/2, -W/2];
    corners_y = [-H_box/2, -H_box/2, H_box/2, H_box/2, -H_box/2];
    
    rot_corners_x = est_x + corners_x * cos(est_theta) - corners_y * sin(est_theta);
    rot_corners_y = est_y + corners_x * sin(est_theta) + corners_y * cos(est_theta);
    
    % Κόκκινο κουτί για το Kalman
    plot(rot_corners_x, rot_corners_y, 'r-', 'LineWidth', 2); 
    
    % Μπλε σταυρός για την Πρόβλεψη του επόμενου frame
    plot(X_pred(1), X_pred(2), 'b+', 'MarkerSize', 10, 'LineWidth', 2);
    
    hold off; drawnow limitrate;
    
    current_F = getframe(fig);
    if k == 1, base_size = [size(current_F.cdata, 1), size(current_F.cdata, 2)]; end
    writeVideo(out_video, imresize(current_F.cdata, base_size));
end

close(out_video);
disp('Φίλτρο Kalman για την Coke Ολοκληρώθηκε!');