function ret = videoStabilization5(invideo, outvideo)
    try
        % Αρχικοποίηση
        vidObj = VideoReader(invideo);
        numFrames = floor(vidObj.Duration * vidObj.FrameRate);
        fprintf('Έναρξη Επεξεργασίας: %d frames\n', numFrames);
        
        % Πίνακας για αποθήκευση των 6 παραμέτρων του Affine μετασχηματισμού
        % [a11, a21, a12, a22, tx, ty]
        transforms = zeros(numFrames-1, 6); 
        
        %  Υπολογισμός Τροχιών (Raw Motion) ---
        fprintf('Φάση 1: Υπολογισμός οπτικής ροής και RANSAC...\n');
        prevFrame = readFrame(vidObj);
        prevGray = im2double(rgb2gray(prevFrame));
        
        for k = 1:numFrames-1
            currFrame = readFrame(vidObj);
            currGray = im2double(rgb2gray(currFrame));
            
            % 1. Εύρεση γωνιών στο προηγούμενο frame 
            [r, c] = cornerDetection(prevGray, 7, 0.05); 
            
            % 2. Υπολογισμός οπτικής ροής
            [u, v] = calculate_of(prevGray, currGray, 7, 0.001);
            
            p_prev = []; p_curr = [];
            for i = 1:length(r)
                y = round(r(i)); x = round(c(i));
                % Έλεγχος ορίων και ύπαρξης κίνησης
                if x > 0 && x <= size(u,2) && y > 0 && y <= size(u,1)
                    if u(y,x) ~= 0 || v(y,x) ~= 0
                        p_prev = [p_prev; x, y];
                        p_curr = [p_curr; x + u(y,x), y + v(y,x)];
                    end
                end
            end
            
            % 3. Εκτίμηση Affine με RANSAC 
            if size(p_prev, 1) >= 3
                try
                    
                    [tform, ~] = estimateGeometricTransform2D(p_curr, p_prev, 'affine');
                    T = tform.T; % Ο πίνακας είναι 3x3
                    transforms(k, :) = [T(1,1), T(2,1), T(1,2), T(2,2), T(3,1), T(3,2)];
                catch
                    transforms(k, :) = [1 0 0 1 0 0]; % Ταυτότητα σε αποτυχία
                end
            else
                transforms(k, :) = [1 0 0 1 0 0];
            end
            
            prevGray = currGray;
            if mod(k, 100) == 0, fprintf('Frame %d/%d\n', k, numFrames); end
        end
        
        %  Βαθυπερατό Φιλτράρισμα (Smoothing) ---
        fprintf('Φάση 2: Εφαρμογή κινητού μέσου όρου (Low-pass)...\n');
        % Παράθυρο Ν frames για απόσβεση μικροκινήσεων
        windowSize = 10; 
        smoothTransforms = smoothdata(transforms, 1, 'movmean', windowSize);
        
       
        fprintf('Φάση 3: Warping και δημιουργία τελικού βίντεο...\n');
        vidObj.CurrentTime = 0; % Επαναφορά στην αρχή
        outputVideo = VideoWriter(outvideo, 'MPEG-4');
        open(outputVideo);
        
        % Γράφουμε το 1ο frame
        firstFrame = readFrame(vidObj);
        writeVideo(outputVideo, firstFrame);
        
        for k = 1:numFrames-1
            currFrame = readFrame(vidObj);
            
            % Ανακατασκευή του ομαλοποιημένου πίνακα μετασχηματισμού
            p = smoothTransforms(k, :);
            T_smooth = [p(1) p(3) 0; p(2) p(4) 0; p(5) p(6) 1];
            tform_smooth = affine2d(T_smooth);
            
            % Εφαρμογή warping
            stabFrame = imwarp(currFrame, tform_smooth, 'OutputView', imref2d(size(currFrame)));
            writeVideo(outputVideo, stabFrame);
        end
        
        close(outputVideo);
        ret = 1;
        fprintf('Η σταθεροποίηση ολοκληρώθηκε!\n');
    catch ME
        fprintf('Σφάλμα: %s\n', ME.message);
        ret = 0;
    end
end