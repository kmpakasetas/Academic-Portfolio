%% ΑΣΚΗΣΗ 2: Βελτίωση Εικόνας – Εξίσωση Ιστογράμματος
clear; clc; close all;


image_files = {'dark_road_1.jpg', 'dark_road_2.jpg', 'dark_road_3.jpg'};


window_size = [32 32]; 


for k = 1:3
    
    %% --- Ερώτημα 1: Ανάγνωση & Μετατροπή σε Grayscale ---
    img = imread(image_files{k});
    
    
    if size(img, 3) == 3
        img = rgb2gray(img); 
    end
    
    %% --- Ερώτημα 2: Ολική Εξίσωση Ιστογράμματος (Global HE) ---
    % Εφαρμογή της κλασικής ολικής εξίσωσης ιστογράμματος σε όλη την εικόνα
    img_global = histeq(img);
    
    %% --- Ερωτήματα 3 & 4: Τοπική / Προσαρμοστική Εξίσωση (Adaptive HE - CLAHE) ---
   
    num_tiles = round(size(img) ./ window_size);
    
    % Εφαρμογή της μεθόδου CLAHE με το επιλεγμένο μέγεθος τοπικού παραθύρου
    img_local = adapthisteq(img, 'NumTiles', num_tiles);
    
    %% --- Απεικόνιση Αποτελεσμάτων (Figures και Subplots) ---
    
    figure('Name', ['Αποτελέσματα για την εικόνα: ' , image_files{k}], 'NumberTitle', 'off');
    
    
    % 1. Αρχική Σκοτεινή Εικόνα
    subplot(2, 3, 1); 
    imshow(img);
    title('1. Αρχική Εικόνα');
    
    % 2. Εικόνα μετά από Ολική Εξίσωση
    subplot(2, 3, 2); 
    imshow(img_global);
    title('2. Ολική Εξίσωση');
    
    % 3. Εικόνα μετά από Τοπική Εξίσωση (CLAHE)
    subplot(2, 3, 3); 
    imshow(img_local);
    title(['3. Τοπική Εξίσωση (', num2str(window_size(1)), 'x', num2str(window_size(2)), ')']);
    
    
    % 4. Ιστόγραμμα Αρχικής Εικόνας (συγκεντρωμένο στα αριστερά/σκοτεινά)
    subplot(2, 3, 4); 
    imhist(img);
    title('Αρχικό Ιστόγραμμα');
    
    % 5. Ιστόγραμμα Ολικής Εξίσωσης (απλωμένο σε όλο το εύρος 0-255)
    subplot(2, 3, 5); 
    imhist(img_global);
    title('Ιστόγραμμα Ολικής');
    
    % 6. Ιστόγραμμα Τοπικής Εξίσωσης (εξισορροπημένο ανά περιοχές)
    subplot(2, 3, 6); 
    imhist(img_local);
    title('Ιστόγραμμα Τοπικής');
    
end