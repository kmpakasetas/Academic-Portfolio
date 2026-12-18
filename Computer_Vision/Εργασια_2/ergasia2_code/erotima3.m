%% ΕΡΩΤΗΜΑ 3: Δημιουργία Βίντεο με Στρέβλωση (Shearing)


clear; clc; close all;


filename = 'pudding.png';

if exist(filename, 'file')
    img = imread(filename);
else
    error('Το αρχείο pudding.png δεν βρέθηκε στον τρέχοντα φάκελο.');
end

[rows, cols, channels] = size(img);


videoName = 'sheared_pudding_Q3.avi';
writerObj = VideoWriter(videoName);
writerObj.FrameRate = 20; 
open(writerObj);


pad_x = cols; 
outputView = imref2d([rows, cols + 2*pad_x]);

outputView.XWorldLimits = [-pad_x, cols + pad_x];
outputView.YWorldLimits = [0, rows];


disp('Δημιουργία βίντεο σε εξέλιξη...');


step = 0.1; 
for t = 0 : step : 4*pi
    
   
    amplitude = 0.5; 
    sh = amplitude * sin(t); 
    
    % --- Δημιουργία Πίνακα Affine ---
    % Ο βασικός πίνακας για οριζόντια στρέβλωση (Horizontal Shear) είναι:
    % [ 1   0   0
    %   sh  1   0
    %   0   0   1 ]
    % Αυτός ο μετασχηματισμός κρατάει σταθερό το πάνω μέρος (y=0).
    
    T = [1   0   0;
         sh  1   0;
         0   0   1];
     
    tform = affine2d(T);
    
    
    warpedImg = imwarp(img, tform, 'OutputView', outputView, 'FillValues', 0);
    
    
    writeVideo(writerObj, warpedImg);
    
   
end


close(writerObj);
disp(['Η διαδικασία ολοκληρώθηκε. Το βίντεο αποθηκεύτηκε ως: ', videoName]);


implay(videoName);