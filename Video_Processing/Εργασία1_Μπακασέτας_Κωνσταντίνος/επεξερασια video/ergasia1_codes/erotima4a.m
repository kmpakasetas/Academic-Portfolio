
clear; clc; close all;


input_video = 'video1.avi';
output_video = 'stabilized_final_a.avi';

fprintf('Έναρξη επεξεργασίας... Παρακαλώ περιμένετε.\n');


tic; % Χρονομέτρηση
status = videoStabilization1(input_video, output_video);
toc;

if status == 1
    fprintf('\nΣυγχαρητήρια! Η σταθεροποίηση ολοκληρώθηκε.\n');
    fprintf('Το νέο αρχείο αποθηκεύτηκε ως: %s\n', output_video);
    
    % Προβολή του αποτελέσματος
    disp('Ανοίγει ο Video Player για προβολή...');
    implay(output_video);
else
    fprintf('\nΣφάλμα: Η σταθεροποίηση απέτυχε. Ελέγξτε αν:\n');
    fprintf('1. Το αρχείο %s υπάρχει στον φάκελο.\n', input_video);
    fprintf('2. Οι συναρτήσεις calculate_of.m και cornerDetection.m είναι παρούσες.\n');
end