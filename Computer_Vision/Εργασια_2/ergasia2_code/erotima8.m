%% ΕΡΩΤΗΜΑ 8: Ευθεία Κίνηση προς τον Ορίζοντα (Με Clipping)
clear; clc; close all;

% 1. Φόρτωση
try
    bg = imread('beach.jpg');
    ball = imread('ball.jpg');
    mask = imread('ball_mask.jpg');
catch
    error('Σφάλμα: Λείπουν αρχεία.');
end

bg = im2double(bg);
ball = im2double(ball);
mask = im2double(mask);
if size(mask, 3) == 3, mask = rgb2gray(mask); end
mask = 1 - mask; 

[bg_h, bg_w, ~] = size(bg);


start_y = 663.0;    
horizon_y = 641.0;   

% --- ΕΥΘΕΙΑ ΚΙΝΗΣΗ ---

start_x = bg_w / 2;  
end_x = bg_w / 2;    

start_scale = 0.7;   
end_scale = 0.01;    


videoName = 'transf_beach.avi';
writerObj = VideoWriter(videoName);
writerObj.FrameRate = 20;
open(writerObj);

frames = 150; 
x_path = linspace(start_x, end_x, frames);
y_floor_path = linspace(start_y, horizon_y, frames);
scale_path = linspace(start_scale, end_scale, frames);

disp('Δημιουργία βίντεο (Ευθεία Κίνηση)...');

for i = 1 : frames
    
    cur_x = x_path(i);
    cur_scale = scale_path(i);
    floor_y = y_floor_path(i);
    
    % Αναπήδηση
    base_bounce = 300; 
    current_bounce_height = base_bounce * cur_scale;
    cur_y = floor_y - abs(sin(i / 6) * current_bounce_height);
    
    % Περιστροφή
    theta = -10 * i;
    
    % Μετασχηματισμός
    S = [cur_scale 0 0; 0 cur_scale 0; 0 0 1];
    R = [cosd(theta) sind(theta) 0; -sind(theta) cosd(theta) 0; 0 0 1];
    tform = affine2d(S * R);
    
    if cur_scale < 0.005
        frame = bg;
    else
        ball_rot = imwarp(ball, tform, 'cubic');
        mask_rot = imwarp(mask, tform, 'cubic');
        
        [h_b, w_b, ~] = size(ball_rot);
        
        
        r1 = round(cur_y - h_b); 
        c1 = round(cur_x - w_b/2);
        r2 = r1 + h_b - 1;
        c2 = c1 + w_b - 1;
        
        frame = bg;
        
        % --- Smart Clipping 
        r1_bg = max(1, r1);
        r2_bg = min(bg_h, r2);
        c1_bg = max(1, c1);
        c2_bg = min(bg_w, c2);
        
        if r1_bg <= r2_bg && c1_bg <= c2_bg
            
            
            r1_obj = r1_bg - r1 + 1;
            r2_obj = r1_obj + (r2_bg - r1_bg);
            c1_obj = c1_bg - c1 + 1;
            c2_obj = c1_obj + (c2_bg - c1_bg);
            
            obj_crop = ball_rot(r1_obj:r2_obj, c1_obj:c2_obj, :);
            mask_part = mask_rot(r1_obj:r2_obj, c1_obj:c2_obj);
            bg_crop = frame(r1_bg:r2_bg, c1_bg:c2_bg, :);
            
            % Blending
            mask_3ch = repmat(mask_part, [1, 1, 3]);
            blended = (obj_crop .* mask_3ch) + (bg_crop .* (1 - mask_3ch));
            
            frame(r1_bg:r2_bg, c1_bg:c2_bg, :) = blended;
        end
        % -------------------------------------------------------
    end
    
    writeVideo(writerObj, im2uint8(frame));
end

close(writerObj);
disp('Έτοιμο! Η μπάλα πηγαίνει ευθεία στο βάθος.');
implay(videoName);