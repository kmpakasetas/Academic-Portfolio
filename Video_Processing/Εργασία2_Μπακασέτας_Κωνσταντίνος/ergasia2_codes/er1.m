video_filename = 'sevenup.m4v'; 
video = VideoReader(video_filename);
frame = readFrame(video);


W = 55; 
H = 100; 

figure('Name', 'Αρχικοποίηση'); imshow(frame); title('Κάνε ΚΛΙΚ στο κέντρο του 7Up');
[x_init, y_init] = ginput(1); close;
if isempty(x_init) || isnan(x_init), x_init = 265; y_init = 145; end

num_particles = 500; 
particles = repmat([x_init, y_init], num_particles, 1);
weights = ones(num_particles, 1) / num_particles;

% 2. Μοντέλο κίνησης
sigma_x = 10; 
sigma_y = 0;  
a = 0.6;     

fig = figure('Name', 'Particle Filter Tracking');
out_video = VideoWriter('result_seven_up.avi');
open(out_video);

while hasFrame(video)
    frame = readFrame(video);
    if size(frame, 3) == 3, gray_frame = rgb2gray(frame); else, gray_frame = frame; end
    
    % -- Πρόβλεψη --
    particles(:, 1) = particles(:, 1) + randn(num_particles, 1) * sigma_x;
    particles(:, 2) = y_init; % Αυστηρό κλείδωμα στον άξονα Υ
    
    mean_pos = mean(particles, 'omitnan');
    if isnan(mean_pos(1)), mean_pos = [x_init, y_init]; end
    
    % -- Παράθυρο Αναζήτησης --
    window_w = 120;  
    window_h = 100;  
    
    c_min = max(1, round(mean_pos(1) - window_w/2));
    c_max = min(size(gray_frame, 2), round(mean_pos(1) + window_w/2));
    r_min = max(1, round(mean_pos(2) - window_h/2));
    r_max = min(size(gray_frame, 1), round(mean_pos(2) + window_h/2));
    
    window = gray_frame(r_min:r_max, c_min:c_max);
    
    % Ανίχνευση ακμών
    edges = edge(window, 'canny');
    dist_map = bwdist(edges);
    
    for i = 1:num_particles
        px = round(particles(i, 1) - c_min + 1);
        py = round(particles(i, 2) - r_min + 1);
        
        left_x = round(px - W/2);
        right_x = round(px + W/2);
        
       
        y_samples = round(py + H/4 : 3 : py + H/2); 
        
        valid_y = y_samples > 0 & y_samples <= size(dist_map, 1);
        y_samples = y_samples(valid_y);
        
        if isempty(y_samples) || left_x < 1 || right_x > size(dist_map, 2) || left_x > size(dist_map, 2) || right_x < 1
            weights(i) = 0; continue;
        end
        
        idx_left = sub2ind(size(dist_map), y_samples, repmat(left_x, size(y_samples)));
        idx_right = sub2ind(size(dist_map), y_samples, repmat(right_x, size(y_samples)));
        
        distances = [dist_map(idx_left), dist_map(idx_right)];
        
        d = mean(distances);
        weights(i) = exp(-a * d);
    end
    
    % -- Κανονικοποίηση --
    weight_sum = sum(weights);
    if weight_sum > 1e-8
        weights = weights / weight_sum;
        estimated_pos = sum(particles .* weights, 1);
    else
        weights = ones(num_particles, 1) / num_particles; 
        estimated_pos = mean_pos; 
    end
    
  % -- Εμφάνιση --
    imshow(frame, 'Parent', gca); hold on;
    bbox_x = estimated_pos(1) - W/2;
    bbox_y = estimated_pos(2) - H/2;
    rectangle('Position', [bbox_x, bbox_y, W, H], 'EdgeColor', 'g', 'LineWidth', 2);
    
    % Εμφάνιση των σημείων δειγματοληψίας 
    est_left_x = estimated_pos(1) - W/2;
    est_right_x = estimated_pos(1) + W/2;
    
    
    est_y_samples = round(estimated_pos(2) + H/4 : 3 : estimated_pos(2) + H/2); 
    
    
    plot(repmat(est_left_x, size(est_y_samples)), est_y_samples, 'r*', 'MarkerSize', 4);
    plot(repmat(est_right_x, size(est_y_samples)), est_y_samples, 'r*', 'MarkerSize', 4);
    

    hold off; drawnow limitrate;
    
    current_F = getframe(fig);
    if ~exist('base_size', 'var'), base_size = [size(current_F.cdata, 1), size(current_F.cdata, 2)]; end
    writeVideo(out_video, imresize(current_F.cdata, base_size));
    
    % -- Resampling --
    indices = randsample(1:num_particles, num_particles, true, weights);
    particles = particles(indices, :);
end
close(out_video);