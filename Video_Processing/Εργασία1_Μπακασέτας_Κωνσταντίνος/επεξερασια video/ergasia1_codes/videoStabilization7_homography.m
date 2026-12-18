function [ret, avgTime] = videoStabilization7_homography(invideo, outvideo, detectorType)
    try
        vidObj = VideoReader(invideo);
        numFrames = floor(vidObj.Duration * vidObj.FrameRate);
        outputVideo = VideoWriter(outvideo, 'MPEG-4');
        open(outputVideo);
        
        totalTime = 0;
        prevFrame = readFrame(vidObj);
        prevGray = im2double(rgb2gray(prevFrame));
        [M, N, ~] = size(prevFrame);
        writeVideo(outputVideo, prevFrame);
        
        for k = 1:numFrames-1
            tic; % Έναρξη μέτρησης χρόνου
            currFrame = readFrame(vidObj);
            currGray = im2double(rgb2gray(currFrame));
            
            % Επιλογή Περιγραφέα βάσει Ερωτήματος 6 & 7
            switch upper(detectorType)
                case 'FAST'
                    pPrev = detectFASTFeatures(prevGray);
                    pCurr = detectFASTFeatures(currGray);
                case 'SURF'
                    pPrev = detectSURFFeatures(prevGray);
                    pCurr = detectSURFFeatures(currGray);
                case 'SIFT'
                    pPrev = detectSIFTFeatures(prevGray);
                    pCurr = detectSIFTFeatures(currGray);
            end
            
            [fPrev, vPrev] = extractFeatures(prevGray, pPrev);
            [fCurr, vCurr] = extractFeatures(currGray, pCurr);
            indexPairs = matchFeatures(fPrev, fCurr);
            
            mPrev = vPrev(indexPairs(:, 1), :);
            mCurr = vCurr(indexPairs(:, 2), :);
            
            % Χρήση Ομογραφίας (Projective)
            if size(mPrev, 1) >= 4
                try
                    [tform, ~] = estimateGeometricTransform2D(mCurr, mPrev, 'projective');
                    stabFrame = imwarp(currFrame, tform, 'OutputView', imref2d([M N]));
                catch
                    stabFrame = currFrame;
                end
            else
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
        ret = 0; avgTime = 0;
    end
end