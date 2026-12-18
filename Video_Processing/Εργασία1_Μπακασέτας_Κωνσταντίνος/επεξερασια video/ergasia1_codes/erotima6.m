clear; clc;

videoFile = 'video2.mp4';
detectors = {'FAST', 'SURF', 'SIFT'};
results = table();

for i = 1:length(detectors)
    type = detectors{i};
    outputFile = sprintf('video2_stab_%s.mp4', type);
    
    fprintf('Running stabilization with %s...\n', type);
    [status, avgTime] = videoStabilization6(videoFile, outputFile, type);
    
    if status
        results(i, :) = {type, avgTime};
    end
end

% Εμφάνιση πίνακα αποτελεσμάτων
results.Properties.VariableNames = {'Detector', 'Average_Time_Per_Frame'};
disp(results);


bar(categorical(results.Detector), results.Average_Time_Per_Frame);
ylabel('Seconds per Frame');
title('Speed Comparison of Feature Detectors');