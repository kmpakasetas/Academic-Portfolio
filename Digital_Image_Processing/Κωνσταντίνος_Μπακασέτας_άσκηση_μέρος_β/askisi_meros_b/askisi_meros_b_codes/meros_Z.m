
disp('------------------------------------------------------------');
disp('ΜΕΡΟΣ Ζ: Feature-based Ευθυγράμμιση...');
disp('------------------------------------------------------------');

I_ref = imread('left01.jpg');
I_mov = imread('right01.jpg');

if size(I_ref, 3) == 3, I_ref_gray = rgb2gray(I_ref); else, I_ref_gray = I_ref; end
if size(I_mov, 3) == 3, I_mov_gray = rgb2gray(I_mov); else, I_mov_gray = I_mov; end

% Features
pts_ref = detectSURFFeatures(I_ref_gray);
pts_mov = detectSURFFeatures(I_mov_gray);

% Descriptors & Αντιστοίχιση
[features_ref, valid_pts_ref] = extractFeatures(I_ref_gray, pts_ref);
[features_mov, valid_pts_mov] = extractFeatures(I_mov_gray, pts_mov);

% Αντιστοίχιση των χαρακτηριστικών μεταξύ των δύο εικόνων
indexPairs = matchFeatures(features_ref, features_mov);
matched_ref = valid_pts_ref(indexPairs(:, 1));
matched_mov = valid_pts_mov(indexPairs(:, 2));

% Εκτίμηση Προβολικού Μετασχηματισμού (Projective) με RANSAC
try
    [tform, inlierIdx, status] = estimateGeometricTransform2D(matched_mov, matched_ref, 'projective');
catch
    error('Δεν βρέθηκαν αρκετά κοινά σημεία. Δοκιμάστε άλλες εικόνες!');
end

inlier_ref = matched_ref(inlierIdx, :);
inlier_mov = matched_mov(inlierIdx, :);

disp('  [Αποτελέσματα Αλγορίθμου RANSAC]');
fprintf('    Αρχικά ζεύγη αντιστοίχισης (Matched) : %d\n', length(indexPairs));
fprintf('    Έγκυρα ζεύγη (Inliers - Διατηρήθηκαν): %d\n', sum(inlierIdx));
fprintf('    Λανθασμένα (Outliers - Απορρίφθηκαν) : %d\n', length(indexPairs) - sum(inlierIdx));

outputView = imref2d(size(I_ref_gray));
I_aligned = imwarp(I_mov, tform, 'OutputView', outputView);

figure('Name', 'Μέρος Ζ: Feature-Based Matching & RANSAC', 'NumberTitle', 'off', 'Position', [100, 100, 1400, 450]);

% Τα αρχικά Matched Points 
subplot(1,3,1);
showMatchedFeatures(I_ref, I_mov, matched_ref, matched_mov, 'montage');
title('Όλα τα Matched Points (Πριν το RANSAC)');

% Τα Inliers
subplot(1,3,2);
showMatchedFeatures(I_ref, I_mov, inlier_ref, inlier_mov, 'montage');
title('Μόνο τα Inliers (Μετά το RANSAC)');

subplot(1,3,3);
imshowpair(I_ref, I_aligned, 'falsecolor');
title('Τελικό Overlay (Projective Transform)');