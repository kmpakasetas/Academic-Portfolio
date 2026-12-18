function [u, v] = calculate_of(im1, im2, windowSize, thres)
    % Μετατροπή των εικόνων σε double 
    im1 = double(im1);
    im2 = double(im2);

    %  Υπολογισμός παραγώγων Ix, Iy με φίλτρο διαφορών (conv2)
    Ix = conv2(im1, [-1 1], 'same');
    Iy = conv2(im1, [-1; 1], 'same');
    % Χρονική παράγωγος It (διαφορά μεταξύ frames)
    It = im2 - im1;

    %  Εφαρμογή βαθυπερατού φίλτρου (Low-pass) στα Ix, Iy, It 
    h_smooth = fspecial('gaussian', [3 3], 0.5);
    Ix = imfilter(Ix, h_smooth);
    Iy = imfilter(Iy, h_smooth);
    It = imfilter(It, h_smooth);

    % Υπολογισμός στοιχείων του πίνακα A'A 
    % Χρήση Gaussian παραθύρου για έμφαση στα κεντρικά pixels 
    weight = fspecial('gaussian', [windowSize windowSize], windowSize/6);
    
    % Υπολογισμός των αθροισμάτων διανυσματικά (χωρίς for) 
    Sxx = conv2(Ix.^2, weight, 'same');
    Syy = conv2(Iy.^2, weight, 'same');
    Sxy = conv2(Ix.*Iy, weight, 'same');
    Sxt = conv2(Ix.*It, weight, 'same');
    Syt = conv2(Iy.*It, weight, 'same');

    % Υπολογισμός ιδιοτιμών για τη διάκριση των 4 περιπτώσεων 
    % Χρησιμοποιούμε το ίχνος (Trace) και την ορίζουσα (Determinant) του 2x2 πίνακα
    Trace = Sxx + Syy;
    Det = Sxx.*Syy - Sxy.^2;
    
    % λ1 (μεγαλύτερη) και λ2 (μικρότερη) ιδιοτιμή
    L1 = (Trace + sqrt(Trace.^2 - 4*Det + eps)) / 2;
    L2 = (Trace - sqrt(Trace.^2 - 4*Det + eps)) / 2;
    
    % Αρχικοποίηση διανυσμάτων κίνησης (u, v) με μηδενικά 
    u = zeros(size(im1));
    v = zeros(size(im1));

    % Εφαρμογή κατωφλίου (Threshold) 
    % Υπολογίζουμε την οπτική ροή μόνο αν η μικρότερη ιδιοτιμή L2 > thres.
    % Αυτό αντιστοιχεί στην περίπτωση 4 (Γωνίες/Έντονη υφή).
    mask = (L2 >= thres);
    
    % Επίλυση του συστήματος (Cramer's rule) μόνο για τα έγκυρα pixels
    u(mask) = (Sxy(mask).*Syt(mask) - Syy(mask).*Sxt(mask)) ./ (Det(mask) + eps);
    v(mask) = (Sxy(mask).*Sxt(mask) - Sxx(mask).*Syt(mask)) ./ (Det(mask) + eps);
end