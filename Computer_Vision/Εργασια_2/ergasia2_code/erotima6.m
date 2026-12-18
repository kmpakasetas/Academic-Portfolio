%% ΕΡΩΤΗΜΑ 5: Ανεμόμυλος (Τελική Διορθωμένη Έκδοση)
clear; clc; close all;


try
    back = imread('windmill_back.jpeg');
    wing = imread('windmill.png');
    mask = imread('windmill_mask.png');
catch
    error('Σφάλμα: Κάποιο αρχείο λείπει (back, wing, ή mask).');
end


back = im2double(back);
wing = im2double(wing);
mask = im2double(mask);


if size(mask, 3) == 3
    mask = rgb2gray(mask);
end


mask = 1 - mask; 

target_x = 665.25; 
target_y = 406.25;


scale_factor = 0.6; 


videoName = 'transf_windmill_linear.avi'; 
writerObj = VideoWriter(videoName);
writerObj.FrameRate = 20;
open(writerObj);

disp('Δημιουργία βίντεο... Παρακαλώ περιμένετε.');


for theta = 0 : 5 : 360
    
    
    th_rad = deg2rad(-theta); 
    
    % Πίνακας Κλιμάκωσης
    S = [scale_factor 0 0; 0 scale_factor 0; 0 0 1];
    
    % Πίνακας Περιστροφής
    R = [cos(th_rad) sin(th_rad) 0; -sin(th_rad) cos(th_rad) 0; 0 0 1];
    
    % Τελικός Πίνακας (S * R)
    tform = affine2d(S * R);
    
    % (Warping)
    rot_wing = imwarp(wing, tform, 'linear'); %rot_wing = imwarp(wing, tform, 'nearest'); 
    rot_mask = imwarp(mask, tform, 'linear'); %rot_mask = imwarp(mask, tform, 'nearest');
    
    % (Centering)
    
    [h_rot, w_rot, ~] = size(rot_wing);
    
   
    c_start = round(target_x - w_rot/2);
    r_start = round(target_y - h_rot/2);
    
    c_end = c_start + w_rot - 1;
    r_end = r_start + h_rot - 1;
    
    % (Alpha Blending)
    frame = back; 
    
   
    if r_start > 0 && c_start > 0 && r_end <= size(back,1) && c_end <= size(back,2)
        
        
        bg_crop = frame(r_start:r_end, c_start:c_end, :);
        
        
        mask_3ch = repmat(rot_mask, [1, 1, 3]);
        
        
        blended = (rot_wing .* mask_3ch) + (bg_crop .* (1 - mask_3ch));
        
        
        frame(r_start:r_end, c_start:c_end, :) = blended;
    end
    
    
    writeVideo(writerObj, im2uint8(frame));
end

close(writerObj);
disp(['Ολοκληρώθηκε! Το βίντεο αποθηκεύτηκε ως: ', videoName]);

% Αναπαραγωγή
implay(videoName);