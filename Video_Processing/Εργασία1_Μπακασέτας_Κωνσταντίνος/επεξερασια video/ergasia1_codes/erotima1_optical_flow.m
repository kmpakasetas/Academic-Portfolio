close all; clear; clc;

% 1. Φόρτωση του Video
vidObj = VideoReader('video2.mp4'); 
numFrames = vidObj.NumFrames;

% Παράμετροι Optical Flow
window = 15;        
thresOF = 0.001;    
STEP = 15;          

f2 = figure('Name', 'Optical Flow Only');

for i = 1:numFrames-1
    % Ανάγνωση διαδοχικών frames
    frame1 = read(vidObj, i);
    frame2 = read(vidObj, i+1);
    
    % Προεπεξεργασία (Grayscale & Resize)
    frame1_gray = im2double(rgb2gray(imresize(frame1, 0.5)));
    frame2_gray = im2double(rgb2gray(imresize(frame2, 0.5)));
    
    % Κλήση συνάρτησης 
    
    [u, v] = calculate_of(frame1_gray, frame2_gray, window, thresOF); 
    
    % Δημιουργία πλέγματος για τα βέλη
    [m, n] = size(u);
    [X, Y] = meshgrid(1:n, 1:m);
    
    % Επιλογή υποσυνόλου σημείων (Decimation) για καθαρή εμφάνιση
    X_deci = X(1:STEP:end, 1:STEP:end);
    Y_deci = Y(1:STEP:end, 1:STEP:end);
    u_deci = u(1:STEP:end, 1:STEP:end);
    v_deci = v(1:STEP:end, 1:STEP:end);
    
    % Εμφάνιση αποτελεσμάτων
    imshow(frame1_gray); hold on;
    quiver(X_deci, Y_deci, u_deci, v_deci, 2, 'Color', 'r'); 
    title(['Optical Flow (Lucas-Kanade) - Frame: ', num2str(i)]);
    hold off;
    
    pause(0.01);
end