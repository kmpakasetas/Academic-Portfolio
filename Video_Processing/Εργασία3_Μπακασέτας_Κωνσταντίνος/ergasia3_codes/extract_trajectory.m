function trajectory = extract_trajectory(seq_folder_path)
    img_files = dir(fullfile(seq_folder_path, '*.pnm'));
    [~, idx] = sort({img_files.name});
    img_files = img_files(idx);
    
    num_frames = length(img_files);
    trajectory = zeros(num_frames, 4); % [i, j, width, height]
    
    for t = 1:num_frames
        img = imread(fullfile(seq_folder_path, img_files(t).name));
        if size(img, 3) == 3, gray = rgb2gray(img); else, gray = img; end
        
        % Αφαίρεση ενιαίου υποβάθρου (κατωφλίωση)
        binary_hand = gray > 40; 
        
        stats = regionprops(binary_hand, 'Centroid', 'BoundingBox');
        
        if ~isempty(stats)
            [~, max_idx] = max([regionprops(binary_hand, 'Area').Area]);
            centroid = stats(max_idx).Centroid; 
            bbox = stats(max_idx).BoundingBox;   
            
            trajectory(t, 1) = centroid(2); % i
            trajectory(t, 2) = centroid(1); % j
            trajectory(t, 3) = bbox(3);     % width
            trajectory(t, 4) = bbox(4);     % height
        else
            if t > 1, trajectory(t, :) = trajectory(t-1, :); end
        end
    end
    
    % Κανονικοποίηση πεδίων (Min-Max στο [0, 1])
    min_vals = min(trajectory, [], 1);
    max_vals = max(trajectory, [], 1);
    denom = max_vals - min_vals;
    denom(denom == 0) = 1; 
    
    trajectory = (trajectory - min_vals) ./ denom;
end