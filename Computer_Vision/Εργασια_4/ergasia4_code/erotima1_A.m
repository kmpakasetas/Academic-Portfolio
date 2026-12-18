% 1. Άνοιγμα του αρχείου βίντεο
v = VideoReader('video1_low.avi'); 

% 2. Ανάγνωση πλαισίων (frames)
% Διαλέγουμε το 1 και το 2 για να είναι σίγουρο ότι θα συγκλίνει
frame_temp = read(v, 1);
frame_img  = read(v, 2); 

% 3. Προετοιμασία
temp = double(frame_temp); 
img  = double(frame_img);

% 4. Παράμετροι - ΠΡΟΣΟΧΗ: levels = 1 για να μη ζητάει το next_level
levels = 1;               
noi = 50;                 
transform = 'affine';     
delta_p_init = [1 0 0; 0 1 0]; 

% 5. Κλήση της συνάρτησης
[res, res_lk, mse, rho, mselk] = ecc_lk_alignment(img, temp, levels, noi, transform, delta_p_init);