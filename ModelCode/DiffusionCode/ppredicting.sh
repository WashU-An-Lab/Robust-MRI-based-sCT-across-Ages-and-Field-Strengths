#!/bin/sh

gpu_id=$1

#############################################################################################################################################

model_path=/path/to/model_checkpoint  # Input your own path for model checkpoint path
image_path=/path/to/validation_data  # Input your own path for validation data directory
output_path=/path/to/validation_data  # Input your own path for validation data directory

python predicting.py --image_path $image_path --batch_size 18 --log_path $model_path --gpu_id $gpu_id --output_path $output_path  --using_c2 1 --using_pr 0 --patch_x 96 --patch_y 96 --patch_z 96 --step_x 24 --step_y 24 --step_z 24 --start 9000 --end 10000 --inter 100
