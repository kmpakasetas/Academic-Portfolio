clear; clc; close all;
videoFile = 'video2.mp4';
detectors = {'FAST', 'SURF', 'SIFT'};
stats = table();

fprintf('--- Έναρξη Συγκριτικής Μελέτης Ομογραφίας (Ερώτημα 7) ---\n');

for i = 1:length(detectors)
    type = detectors{i};
    outFile = sprintf('video2_homography_%s.mp4', type);
    
    fprintf('Επεξεργασία με %s + Homography...\n', type);
    % Καλούμε τη συνάρτηση 
    [status, timeVal] = videoStabilization7_homography(videoFile, outFile, type);
    
    if status
        
        newRow = table({type}, timeVal, 'VariableNames', {'Detector', 'AvgTime'});
        stats = [stats; newRow];
    end
end

% Εμφάνιση πίνακα στο Command Window
disp('Αποτελέσματα Ταχύτητας:');
disp(stats);


figure;
bar(categorical(stats.Detector), stats.AvgTime);


title('Σύγκριση Ταχύτητας με Μετασχηματισμό Ομογραφίας');
xlabel('Περιγραφέας (Detector)');
ylabel('Μέσος Χρόνος ανά Frame (sec)');
grid on;