clear; clc;
input_vid = 'video1.avi';
output_vid = 'video1_stabilized_affine.avi';

fprintf('Έναρξη σταθεροποίησης με μοντέλο Affine...\n');
status = videoStabilization1(input_vid, output_vid);

if status == 1
    fprintf('Επιτυχία! Το βίντεο αποθηκεύτηκε.\n');
    implay(output_vid);
else
    fprintf('Αποτυχία κατά την επεξεργασία.\n');
end