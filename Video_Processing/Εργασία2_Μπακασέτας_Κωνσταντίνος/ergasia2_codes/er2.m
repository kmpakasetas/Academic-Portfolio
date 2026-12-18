image_folder = 'Coke/img'; 
image_files = dir(fullfile(image_folder, '*.jpg'));
if isempty(image_files), image_files = dir(fullfile(image_folder, '*.png')); end
if isempty(image_files), error('Δεν βρέθηκαν εικόνες!'); end

num_frames = length(image_files);
frame = imread(fullfile(image_folder, image_files(1).name));


W = 30; 
H = 75; 

figure('Name', 'Αρχικοποίηση'); imshow(frame); title('ΚΛΙΚ στο ΚΕΝΤΡΟ της Coke');
[x_init, y_init] = ginput(1); close;
if isempty(x_init) || isnan(x_init), x_init = 300; y_init = 210; end

num_particles = 800; % Περισσότερα σωματίδια για γρήγορες κινήσεις
particles = repmat([x_init, y_init, 0], num_particles, 1);
weights = ones(num_particles, 1) / num_particles;

% --- ΠΑΡΑΜΕΤΡΟΙ ΚΙΝΗΣΗΣ ---
sigma_x = 22;        
sigma_y = 8;         
sigma_theta = 0.05;  
a = 0.4;          


y_unrot = linspace(5, H/2, 15); 
x_unrot_left = repmat(-W/2, 1, length(y_unrot));
x_unrot_right = repmat(W/2, 1, length(y_unrot));

fig = figure('Name', 'Particle Filter Tracking with Rotation');
out_video = VideoWriter('result_coke_rotation.avi');
open(out_video);

for k = 1:num_frames
    frame = imread(fullfile(image_folder, image_files(k).name));
    if size(frame, 3) == 3, gray_frame = rgb2gray(frame); else, gray_frame = frame; end
    
   
    particles(:, 1) = particles(:, 1) + randn(num_particles, 1) * sigma_x;
    particles(:, 2) = particles(:, 2) + randn(num_particles, 1) * sigma_y;
    particles(:, 3) = particles(:, 3) + randn(num_particles, 1) * sigma_theta; 
    
    % ΦΡΑΓΜΟΙ ΑΣΦΑΛΕΙΑΣ
    particles(:, 2) = max(y_init - 20, min(y_init + 20, particles(:, 2)));
    particles(:, 3) = max(-0.5, min(0.5, particles(:, 3)));
    
    mean_state = mean(particles, 'omitnan');
    
   
    window_w = 140; 
    window_h = 100;
    
    c_min = max(1, round(mean_state(1) - window_w/2));
    c_max = min(size(gray_frame, 2), round(mean_state(1) + window_w/2));
    r_min = max(1, round(mean_state(2) - window_h/2));
    r_max = min(size(gray_frame, 1), round(mean_state(2) + window_h/2));
    
    window = gray_frame(r_min:r_max, c_min:c_max);
    edges = edge(window, 'canny');
    dist_map = bwdist(edges);
    
    for i = 1:num_particles
        px = particles(i, 1) - c_min + 1;
        py = particles(i, 2) - r_min + 1;
        theta = particles(i, 3); 
        
        rot_x_left = round(px + x_unrot_left * cos(theta) - y_unrot * sin(theta));
        rot_y_left = round(py + x_unrot_left * sin(theta) + y_unrot * cos(theta));
        rot_x_right = round(px + x_unrot_right * cos(theta) - y_unrot * sin(theta));
        rot_y_right = round(py + x_unrot_right * sin(theta) + y_unrot * cos(theta));
        
        valid_l = rot_x_left >= 1 & rot_x_left <= size(dist_map, 2) & rot_y_left >= 1 & rot_y_left <= size(dist_map, 1);
        valid_r = rot_x_right >= 1 & rot_x_right <= size(dist_map, 2) & rot_y_right >= 1 & rot_y_right <= size(dist_map, 1);
        
        if sum(valid_l) < 3 || sum(valid_r) < 3
            weights(i) = 0; continue;
        end
        
        idx_l = sub2ind(size(dist_map), rot_y_left(valid_l), rot_x_left(valid_l));
        idx_r = sub2ind(size(dist_map), rot_y_right(valid_r), rot_x_right(valid_r));
        
        distances = [dist_map(idx_l), dist_map(idx_r)];
        d = mean(distances);
        
        weights(i) = exp(-a * d);
    end
    
    weight_sum = sum(weights);
    if weight_sum > 1e-8
        weights = weights / weight_sum;
        estimated_state = sum(particles .* weights, 1);
    else
        weights = ones(num_particles, 1) / num_particles; 
        estimated_state = mean_state; 
    end
    
    % Οπτικοποίηση
    imshow(frame, 'Parent', gca); hold on;
    
    est_x = estimated_state(1);
    est_y = estimated_state(2);
    est_theta = estimated_state(3);
    
    corners_x = [-W/2, W/2, W/2, -W/2, -W/2];
    corners_y = [-H/2, -H/2, H/2, H/2, -H/2];
    
    rot_corners_x = est_x + corners_x * cos(est_theta) - corners_y * sin(est_theta);
    rot_corners_y = est_y + corners_x * sin(est_theta) + corners_y * cos(est_theta);
    
    plot(rot_corners_x, rot_corners_y, 'g-', 'LineWidth', 2);
    hold off; drawnow limitrate;
    
    current_F = getframe(fig);
    if k == 1, base_size = [size(current_F.cdata, 1), size(current_F.cdata, 2)]; end
    writeVideo(out_video, imresize(current_F.cdata, base_size));
    
    % Resampling 
    indices = randsample(1:num_particles, num_particles, true, weights);
    particles = particles(indices, :);
end
close(out_video);