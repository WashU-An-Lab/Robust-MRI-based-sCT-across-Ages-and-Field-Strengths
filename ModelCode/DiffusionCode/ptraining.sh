#!/bin/sh

gpu_id=$1

#############################################################################################################
dir_image=/path/to/training_data  # Input your own path for training data directory
dir_image_val=/path/to/validation_data  # Input your own path for validation data directory
dir_model=/path/to/model_checkpoint  # Input your own path for model checkpoint path

python train.py --train_image_path $dir_image --val_image_path $dir_image_val --num_channels 1 --batch_size 1 --model_path $dir_model --save_model_every 100 --gpu_id $gpu_id --num_iterations 300000