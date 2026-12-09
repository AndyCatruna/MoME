#!/bin/bash

python main.py --train_data_path data/psymo_train.csv --test_data_path data/psymo_test.csv --batch_size 48 --sequence_length 55 --sampler_num_sample 6 --num_identities 48 --num_workers 5 --test_augmentations --test_aug_num_samples 2 --predict_personality --predict_id --predict_gender --predict_bmi --expert_dropout 0.1 --num_experts 8 --expert_size_amplifier 2 --seed 42 --load_checkpoint_path checkpoints/mome --run_type test
