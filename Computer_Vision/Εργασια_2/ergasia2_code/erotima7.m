%% ΕΡΩΤΗΜΑ 7: Η Μπάλα (Final Version - Slow & Damped)
clear; clc; close all;


try
    bg = imread('beach.jpg');
    ball = imread('ball.jpg');
    mask = imread('ball_mask.jpg');
catch
    error('Σφάλμα: Λείπουν αρχεία (ball, mask ή beach).');
end


bg = im2double(bg);
ball = im2double(ball);
mask = im2double(mask);


if size(mask, 3) == 3
    mask = rgb2gray(mask);
end


mask = 1 - mask; 


ground_y = 663.0;  
scale = 0.18;      

% 3. Ρυθμίσεις Βίντεο
videoName = 'ball_beach_final.avi';
writerObj = VideoWriter(videoName);
writerObj.FrameRate = 20; 
open(writerObj);

[bg_h, bg_w, ~] = size(bg);


total_frames = 200; 

start_x = 50;
end_x = bg_w - 50;
x_path = linspace(start_x, end_x, total_frames);

disp('Δημιουργία τελικού βίντεο... Παρακαλώ περιμένετε.');

for i = 1 : total_frames
    
    
    cur_x = x_path(i);
    
    
    initial_bounce_height = 280; 
    
    
    damping_factor = exp(-0.008 * i); 
    
    
    current_height = initial_bounce_height * damping_factor;
    
    
    cur_y = ground_y - abs(sin(i / 10) * current_height);
    
    % Γ. Περιστροφή (Rotation)
   
    theta = -5 * i; 
    
    % Δ. Μετασχηματισμός (Scale * Rotate)
    S = [scale 0 0; 0 scale 0; 0 0 1];
    R = [cosd(theta) sind(theta) 0; -sind(theta) cosd(theta) 0; 0 0 1];
    tform = affine2d(S * R);
    
    % Ε. Warping (Cubic για ποιότητα)
    ball_rot = imwarp(ball, tform, 'cubic');
    mask_rot = imwarp(mask, tform, 'cubic');
    
    
    [h_b, w_b, ~] = size(ball_rot);
    
    
    r_start = round(cur_y - h_b); 
    c_start = round(cur_x - w_b/2);
    
    r_end = r_start + h_b - 1;
    c_end = c_start + w_b - 1;
    
    frame = bg; % Αντίγραφο φόντου
    
    
    if r_start > 0 && c_start > 0 && r_end <= bg_h && c_end <= bg_w
        
        bg_crop = frame(r_start:r_end, c_start:c_end, :);
        mask_3ch = repmat(mask_rot, [1, 1, 3]);
        
        % Alpha Blending
        blended = (ball_rot .* mask_3ch) + (bg_crop .* (1 - mask_3ch));
        
        frame(r_start:r_end, c_start:c_end, :) = blended;
    end
    
    writeVideo(writerObj, im2uint8(frame));
end

close(writerObj);
disp(['Ολοκληρώθηκε! Το αρχείο ', videoName, ' δημιουργήθηκε.']);


implay(videoName);