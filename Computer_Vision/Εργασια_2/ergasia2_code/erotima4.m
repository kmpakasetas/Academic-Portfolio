%% ΕΡΩΤΗΜΑ 4: Στρέβλωση (Shearing) με Σταθερή Βάση


clear; clc; close all;


filename = 'pudding.png';

if exist(filename, 'file')
    img = imread(filename);
else
    error('Το αρχείο pudding.png δεν βρέθηκε! Τοποθετήστε το στον φάκελο.');
end

[rows, cols, channels] = size(img);


videoName = 'sheared_pudding.avi';
writerObj = VideoWriter(videoName);
writerObj.FrameRate = 20; % 20 καρέ το δευτερόλεπτο
open(writerObj);


pad_x = cols; 
outputView = imref2d([rows, cols + 2*pad_x]);
outputView.XWorldLimits = [-pad_x, cols + pad_x];
outputView.YWorldLimits = [0, rows];

disp('Δημιουργία βίντεο sheared_pudding.avi ...');


step = 0.1;
for t = 0 : step : 4*pi
    
  
    amplitude = 0.6; 
    sh = amplitude * sin(t); 
    
  
  
    
    tx = -sh * rows; 
    
    % Ο πίνακας affine2d στη Matlab (για post-multiplication) είναι:
    % [  1   0   0
    %   sh   1   0
    %   tx   0   1 ]
    
    T = [1      0    0; 
         sh     1    0; 
         tx     0    1];
     
    tform = affine2d(T);
    
    
    warpedImg = imwarp(img, tform, 'OutputView', outputView, 'FillValues', 0);
    
    
    writeVideo(writerObj, warpedImg);
    
    
end

close(writerObj);
disp(['Ολοκληρώθηκε! Το αρχείο αποθηκεύτηκε ως: ', videoName]);


implay(videoName);