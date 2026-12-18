function mei = extract_mei(seq_folder_path, threshold)
    if nargin < 2
        threshold = 25; 
    end
    
    % Διάβασμα όλων των αρχείων .pnm μέσα στον φάκελο της ακολουθίας
    img_files = dir(fullfile(seq_folder_path, '*.pnm'));
    
    % Φυσική/Αλφαβητική ταξινόμηση των εικόνων για να είναι στη σωστή χρονική σειρά
    [~, idx] = sort({img_files.name});
    img_files = img_files(idx);
    
    num_images = length(img_files);
    if num_images < 2
        mei = [];
        return;
    end
    
    % Διάβασμα της 1ης εικόνας
    frame1 = imread(fullfile(seq_folder_path, img_files(1).name));
    if size(frame1, 3) == 3
        gray1 = rgb2gray(frame1);
    else
        gray1 = frame1;
    end
    
    % Αρχικοποίηση MEI
    mei = zeros(size(gray1), 'logical');
    
    % Loop μέσα από όλες τις υπόλοιπες εικόνες της ακολουθίας
    for t = 2:num_images
        frame2 = imread(fullfile(seq_folder_path, img_files(t).name));
        if size(frame2, 3) == 3
            gray2 = rgb2gray(frame2);
        else
            gray2 = frame2;
        end
        
        % Απόλυτη διαφορά διαδοχικών frames
        diff = abs(double(gray2) - double(gray1));
        
        % Κατωφλίωση και συσσώρευση με λογικό OR
        thresh = diff > threshold;
        mei = mei | thresh;
        
        % Ενημέρωση του προηγούμενου frame
        gray1 = gray2;
    end
end