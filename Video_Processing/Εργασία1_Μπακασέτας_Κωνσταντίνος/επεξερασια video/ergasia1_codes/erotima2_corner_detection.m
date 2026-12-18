close all; clear;

vidObj = VideoReader('video1.avi'); 
numFrames = vidObj.NumFrames;

% Παράμετροι Corner Detection
window = 7;           
thresCorner = 0.01;   

f1 = figure('Name', 'Corner Detection Only');

for i = 1:numFrames
    frame = read(vidObj, i);
    frame_gray = im2double(rgb2gray(imresize(frame, 0.5)));
    
    % Κλήση συνάρτησης 
    [rows, cols] = cornerDetection(frame_gray, window, thresCorner); 
    
    % Εμφάνιση
    imshow(frame_gray); hold on;
    plot(cols, rows, 'r+', 'MarkerSize', 3); 
    title(['Corner Detection - Frame: ', num2str(i), ' | Corners: ', num2str(length(rows))]);
    hold off;
    
    fprintf('Frame %d: %d corners\n', i, length(rows));
    pause(0.01);
end