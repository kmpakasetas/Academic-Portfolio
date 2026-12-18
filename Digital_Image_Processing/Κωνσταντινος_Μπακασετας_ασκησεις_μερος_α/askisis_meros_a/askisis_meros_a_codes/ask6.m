%% ΑΣΚΗΣΗ 6: Ανίχνευση Ακμών & Μετασχηματισμός Hough
clear; clc; close all;

img = imread('hallway.png');
if size(img, 3) == 3
    img = rgb2gray(img); 
end
img = double(img) / 255; 

%% --- ΠΡΟ-ΕΠΕΞΕΡΓΑΣΙΑ: Φιλτράρισμα με Gaussian Blur ---
h_blur = fspecial('gaussian', [5 5], 1.5);
img_smoothed = imfilter(img, h_blur, 'replicate');

%% --- Μάσκες Sobel & Gradient Magnitude ---
Hx = fspecial('sobel'); 
Hy = Hx';               

Gx = imfilter(img_smoothed, Hx, 'replicate');
Gy = imfilter(img_smoothed, Hy, 'replicate');
gradient_magnitude = sqrt(Gx.^2 + Gy.^2);

%% --- Κατωφλίωση (Thresholding) ---
threshold_value = 0.25; % Το ιδανικό κατώφλι που καθάρισε το χαλί
img_edges = gradient_magnitude > threshold_value;

%% --- Αποτύπωση των ανιχνευθέντων ακμών Sobel στην αρχική εικόνα ---
img_rgb_sobel = cat(3, img, img, img); 

% Ξεχωρίζουμε τα κανάλια (R, G, B)
R_channel = img_rgb_sobel(:,:,1);
G_channel = img_rgb_sobel(:,:,2);
B_channel = img_rgb_sobel(:,:,3);

% Όπου υπάρχει ακμή από τον Sobel, κάνουμε το pixel ΠΡΑΣΙΝΟ (R=0, G=1, B=0)
R_channel(img_edges) = 0;
G_channel(img_edges) = 1;
B_channel(img_edges) = 0;

img_edges_overlay = cat(3, R_channel, G_channel, B_channel);

%% --- Μετασχηματισμός Hough ---
[H, theta, rho] = hough(img_edges);
peaks = houghpeaks(H, 20, 'Threshold', ceil(0.3 * max(H(:))));
lines = houghlines(img_edges, theta, rho, peaks, 'FillGap', 20, 'MinLength', 40);


%% ΑΠΕΙΚΟΝΙΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ (Όλα τα ερωτήματα βήμα-βήμα)

% Τα βασικά στάδια του Sobel
figure('Name', 'Στάδια Ανίχνευσης Ακμών Sobel', 'NumberTitle', 'off');
subplot(1,3,1); imshow(img); title('1. Αρχική Εικόνα');
subplot(1,3,2); imshow(gradient_magnitude, []); title('2. Gradient Magnitude');
subplot(1,3,3); imshow(img_edges); title(['3. Δυαδικές Ακμές (Threshold = ', num2str(threshold_value), ')']);

% Αποτύπωση Ακμών Sobel με Πράσινο Χρώμα
figure('Name', 'Ερώτημα 5: Αποτύπωση Ακμών Sobel', 'NumberTitle', 'off');
imshow(img_rgb_sobel); hold on;
% Σχεδιάζουμε τις ακμές Sobel ως πράσινα σημεία
[row, col] = find(img_edges);
plot(col, row, 'g.', 'MarkerSize', 3);
title('Ερώτημα 5: Αποτύπωση Ακμών Sobel στην Αρχική Εικόνα (Πράσινο)');
hold off;

% Ευθύγραμμα Τμήματα Hough με Κόκκινο Χρώμα
figure('Name', 'Bonus: Ανnative Ευθειών με Μετασχηματισμό Hough', 'NumberTitle', 'off');
imshow(img); hold on;
title('Bonus: Ανιχνευμένα Ευθύγραμμα Τμήματα με Μετασχηματισμό Hough (Κόκκινο)');

for k = 1:length(lines)
    xy = [lines(k).point1; lines(k).point2];
    plot(xy(:,1), xy(:,2), 'LineWidth', 2, 'Color', 'red'); % Κόκκινες γραμμές Hough
    plot(xy(1,1), xy(1,2), 'x', 'LineWidth', 2, 'Color', 'green');
    plot(xy(2,1), xy(2,2), 'x', 'LineWidth', 2, 'Color', 'green');
end
hold off;