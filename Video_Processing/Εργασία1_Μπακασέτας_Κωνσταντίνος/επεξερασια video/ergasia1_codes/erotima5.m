clear; clc; close all;


input_file = 'video2.mp4'; 
output_file = 'video2_stabilized_final.mp4';

% Έλεγχος αρχείου
if ~exist(input_file, 'file')
    error('Το αρχείο %s δεν βρέθηκε!', input_file);
end


tic;
status = videoStabilization5(input_file, output_file);
toc;

if status == 1
    implay(output_file); % Προβολή αποτελέσματος
else
    disp('Η σταθεροποίηση απέτυχε.');
end