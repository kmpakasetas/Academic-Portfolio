function [i, j] = cornerDetection(im, windowSize, thres)
    im = double(im);
    
    % Παράγωγοι (δοκίμασε χωρίς smoothing εδώ για να είναι πιο "κοφτερές")
    Ix = conv2(im, [-1 1], 'same');
    Iy = conv2(im, [-1; 1], 'same');
    
    % Στοιχεία A'A
    kernel = ones(windowSize);
    Sxx = conv2(Ix.^2, kernel, 'same');
    Syy = conv2(Iy.^2, kernel, 'same');
    Sxy = conv2(Ix.*Iy, kernel, 'same');
    
    % Υπολογισμός L2
    Trace = Sxx + Syy;
    Det = Sxx.*Syy - Sxy.^2;
    L2 = (Trace - sqrt(max(0, Trace.^2 - 4*Det))) / 2;
    
    % --- ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ (Για να πιάνει περισσότερα σημεία) ---
    if max(L2(:)) > 0
        L2 = L2 / max(L2(:)); 
    end
    
    % Non-Maximum Suppression (3x3 για να μην χάνουμε γωνίες)
    mask = imregionalmax(L2); 
    
    % Τελική επιλογή
    % Με την κανονικοποίηση, ένα thres = 0.01 σημαίνει το 1% της μέγιστης τιμής
    final_mask = mask & (L2 > thres);
    
    [i, j] = find(final_mask);
end