function [ret, avgTime] = videoStabilization6(invideo, outvideo, detectorType)
    try
        vidObj = VideoReader(invideo);
        numFrames = floor(vidObj.Duration * vidObj.FrameRate);
        outputVideo = VideoWriter(outvideo, 'MPEG-4');
        open(outputVideo);
        
        % Αποθήκευση μετασχηματισμών
        transforms = zeros(numFrames-1, 6);
        totalTime = 0;
        
        prevFrame = readFrame(vidObj);
        prevGray = im2double(rgb2gray(prevFrame));
        writeVideo(outputVideo, prevFrame);
        
        for k = 1:numFrames-1
            tic; % Έναρξη μέτρησης χρόνου για το συγκεκριμένο frame
            currFrame = readFrame(vidObj);
            currGray = im2double(rgb2gray(currFrame));
            
            
            switch upper(detectorType)
                case 'FAST'
                    pointsPrev = detectFASTFeatures(prevGray);
                    pointsCurr = detectFASTFeatures(currGray);
                case 'SURF'
                    pointsPrev = detectSURFFeatures(prevGray);
                    pointsCurr = detectSURFFeatures(currGray);
                case 'SIFT'
                    pointsPrev = detectSIFTFeatures(prevGray);
                    pointsCurr = detectSIFTFeatures(currGray);
                otherwise
                    error('Unknown detector type');
            end
            
            % Εξαγωγή περιγραφέων και matching
            [featuresPrev, vptsPrev] = extractFeatures(prevGray, pointsPrev);
            [featuresCurr, vptsCurr] = extractFeatures(currGray, pointsCurr);
            indexPairs = matchFeatures(featuresPrev, featuresCurr);
            
            matchedPrev = vptsPrev(indexPairs(:, 1), :);
            matchedCurr = vptsCurr(indexPairs(:, 2), :);
            
            % Εκτίμηση Affine με RANSAC
            if size(matchedPrev, 1) >= 3
                [tform, ~] = estimateGeometricTransform2D(matchedCurr, matchedPrev, 'affine');
                T = tform.T;
                transforms(k, :) = [T(1,1), T(2,1), T(1,2), T(2,2), T(3,1), T(3,2)];
                stabFrame = imwarp(currFrame, tform, 'OutputView', imref2d(size(currFrame)));
            else
                transforms(k, :) = [1 0 0 1 0 0];
                stabFrame = currFrame;
            end
            
            writeVideo(outputVideo, stabFrame);
            prevGray = currGray;
            totalTime = totalTime + toc;
        end
        
        close(outputVideo);
        avgTime = totalTime / (numFrames-1);
        ret = 1;
    catch
        ret = 0;
        avgTime = 0;
    end
end