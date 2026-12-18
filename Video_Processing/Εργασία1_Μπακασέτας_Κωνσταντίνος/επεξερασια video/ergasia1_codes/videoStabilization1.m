function ret = videoStabilization1(invideo, outvideo)
    try
        vidObj = VideoReader(invideo);
        outputVideo = VideoWriter(outvideo);
        outputVideo.FrameRate = vidObj.FrameRate;
        open(outputVideo);
        
        firstFrameRGB = read(vidObj, 1);
        [M, N, C] = size(firstFrameRGB);
        [X, Y] = meshgrid(1:N, 1:M);
        
        % Αρχικοποίηση με το 1ο frame
        prevFrameGray = im2double(rgb2gray(imresize(firstFrameRGB, 0.5)));
        writeVideo(outputVideo, firstFrameRGB);

        for k = 2:vidObj.NumFrames
            currFrameRGB = read(vidObj, k);
            currFrameGray = im2double(rgb2gray(imresize(currFrameRGB, 0.5)));
            
            %  Υπολογισμός Οπτικής Ροής και Γωνιών
            [u, v] = calculate_of(prevFrameGray, currFrameGray, 7, 0.001);
            [rows, cols] = cornerDetection(prevFrameGray, 7, 0.05); 
            
            %  Εξαγωγή κίνησης ΜΟΝΟ από τις γωνίες
            u_vals = []; v_vals = [];
            for i = 1:length(rows)
                val_u = u(round(rows(i)), round(cols(i)));
                val_v = v(round(rows(i)), round(cols(i)));
                if val_u ~= 0 || val_v ~= 0
                    u_vals = [u_vals; val_u];
                    v_vals = [v_vals; val_v];
                end
            end
            
            %  Υπολογισμός μέσης μετατόπισης (χρήση median για ευστάθεια)
            if ~isempty(u_vals)
                dx = median(u_vals) * 2; 
                dy = median(v_vals) * 2;
            else
                dx = 0; dy = 0;
            end

            % ΔΙΟΡΘΩΣΗ (Warping)
            % Αλλάζουμε το πρόσημο σε ΜΕΙΟΝ (-) αν η εικόνα "φεύγει" αντί να μένει
            X_stab = X + dx; 
            Y_stab = Y + dy;
            
            stabFrame = zeros(M, N, C, 'uint8');
            for ch = 1:C
                stabFrame(:,:,ch) = uint8(interp2(X, Y, double(currFrameRGB(:,:,ch)), X_stab, Y_stab, 'linear', 0));
            end
            
            writeVideo(outputVideo, stabFrame);
            prevFrameGray = currFrameGray;
            
            if mod(k,20) == 0, fprintf('Frame %d processed...\n', k); end
        end
        close(outputVideo);
        ret = 1;
    catch
        ret = 0;
    end
end