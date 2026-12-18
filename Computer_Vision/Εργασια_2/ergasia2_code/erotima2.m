%% Ερώτημα 2: Σύνθεση Εικόνας με 4 Κλιμακώσεις


img = imread('peppers.png'); 
[rows, cols, channels] = size(img);


% 1η Κλιμάκωση (70%)
scale1 = 0.7;
tform1 = affine2d([scale1 0 0; 0 scale1 0; 0 0 1]);
img_2 = imwarp(img, tform1);

% 2η Κλιμάκωση (40%)
scale2 = 0.4;
tform2 = affine2d([scale2 0 0; 0 scale2 0; 0 0 1]);
img_3 = imwarp(img, tform2);

% 3η Κλιμάκωση (20%) Η νέα πολύ μικρή εικόνα
scale3 = 0.2;
tform3 = affine2d([scale3 0 0; 0 scale3 0; 0 0 1]);
img_4 = imwarp(img, tform3);


padding = 20; 


canvas_width = cols + size(img_2, 2) + size(img_3, 2) + size(img_4, 2) + 3*padding;
canvas_height = rows; 


final_composition = zeros(canvas_height, canvas_width, channels, class(img));



% --> Εικόνα 1 (Αρχική) - Αριστερά
final_composition(1:rows, 1:cols, :) = img;

% --> Εικόνα 2 (Μεσαία)
start_col_2 = cols + padding + 1;
end_col_2   = start_col_2 + size(img_2, 2) - 1;
end_row_2   = size(img_2, 1);
final_composition(1:end_row_2, start_col_2:end_col_2, :) = img_2;

% --> Εικόνα 3 (Μικρή)
start_col_3 = end_col_2 + padding + 1;
end_col_3   = start_col_3 + size(img_3, 2) - 1;
end_row_3   = size(img_3, 1);
final_composition(1:end_row_3, start_col_3:end_col_3, :) = img_3;

% --> Εικόνα 4 (Πολύ Μικρή) 
start_col_4 = end_col_3 + padding + 1;
end_col_4   = start_col_4 + size(img_4, 2) - 1;
end_row_4   = size(img_4, 1);
final_composition(1:end_row_4, start_col_4:end_col_4, :) = img_4;


figure;
imshow(final_composition);
title('Σύνθεση με 4 Κλιμακώσεις');

imwrite(final_composition, 'composition_4_images.png');