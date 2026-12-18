function warp = next_level(warp, transform, switching)
% Αλλαγή των παραμέτρων του μετασχηματισμού για το επόμενο επίπεδο πυραμίδας
% warp: ο πίνακας μετασχηματισμού
% transform: 'affine' ή 'homography'
% switching: 0 για αρχικοποίηση, 1 για μετάβαση σε υψηλότερη ανάλυση

if strcmp(transform, 'affine')
    if switching == 0
        % Αρχικοποίηση (από υψηλή σε χαμηλή ανάλυση)
        warp(1:2,3) = warp(1:2,3) / (2^(1)); 
    else
        % Μετάβαση (από χαμηλή σε υψηλή ανάλυση)
        warp(1:2,3) = 2 * warp(1:2,3);
    end
elseif strcmp(transform, 'homography')
    % Αντίστοιχη λογική για homography (πολλαπλασιασμός/διαίρεση στοιχείων μετάθεσης)
    if switching == 0
        warp(1:2,3) = warp(1:2,3) / 2;
        warp(3,1:2) = warp(3,1:2) * 2;
    else
        warp(1:2,3) = warp(1:2,3) * 2;
        warp(3,1:2) = warp(3,1:2) / 2;
    end
end
end