function ret = videoStabilization1_affine(invideo, outvideo)
    try
        vidObj = VideoReader(invideo);
        outputVideo = VideoWriter(outvideo);
        outputVideo.FrameRate = vidObj.FrameRate;
        open(outputVideo);
        
        % Διάβασμα πρώτου frame ως αναφορά (Reference)
        prevFrameRGB = readFrame(vidObj);
        prevGray = im2double(rgb2gray(prevFrameRGB));
        [M, N, ~] = size(prevFrameRGB);
        
        % Το πρώτο frame γράφεται χωρίς μετασχηματισμό
        writeVideo(outputVideo, prevFrameRGB);
        
        while hasFrame(vidObj)
            currFrameRGB = readFrame(vidObj);
            currGray = im2double(rgb2gray(currFrameRGB));
            
            %  Εύρεση γωνιών (Harris) στο προηγούμενο frame 
            [r, c] = cornerDetection(prevGray, 7, 0.05); 
            
            %  Υπολογισμός οπτικής ροής στις γωνίες 
            [u, v] = opticalFlow(prevGray, currGray, 7); 
            
            fixedPoints = []; % Σημεία στο Frame t
            movingPoints = []; % Σημεία στο Frame t+1
            
            for i = 1:length(r)
                y = round(r(i)); x = round(c(i));
                if u(y,x) ~= 0 || v(y,x) ~= 0
                    fixedPoints = [fixedPoints; x, y];
                    movingPoints = [movingPoints; x + u(y,x), y + v(y,x)];
                end
            end
            
            %  Επίλυση συστήματος Affine (AM = b) 
            if size(movingPoints, 1) >= 3
               
                tform = cp2tform(movingPoints, fixedPoints, 'affine'); 
                
                %  Αντίστροφος μετασχηματισμός (Warping) 
                stabFrame = imtransform(currFrameRGB, tform, 'XData', [1 N], 'YData', [1 M]);
            else
                stabFrame = currFrameRGB;
            end
            
            writeVideo(outputVideo, stabFrame);
            prevGray = currGray; % Ενημέρωση για το επόμενο frame
        end
        
        close(outputVideo);
        ret = 1;
    catch
        ret = 0;
    end
end