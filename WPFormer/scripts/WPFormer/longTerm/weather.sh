export CUDA_VISIBLE_DEVICES=0

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

model_name=WPFormer
root_path_name=./dataset/
data_path_name=weather.csv
model_id_name=weather
data_name=weather

random_seed=2025
#self.period_list = [720, 360, 140, 70, 48]
seq_len=720

for pred_len in  96 192 336 720
do
  python -u run.py \
    --task_name long_term_forecast \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path weather.csv \
    --model_id weather'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data weather \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 21 \
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 768 \
    --dropout 0.3 \
    --fc_dropout 0.25 \
    --kernel_list 5 7 11 15 \
    --period_list  720 360 140 70 48 \
    --patch_len 48 32 16 6 3 \
    --des Exp \
    --lradj 'TST' \
    --train_epochs 100 \
    --patience 5 \
    --top_k 5 \
    --itr 3 --batch_size 128 --learning_rate 0.0001 >logs/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log
done
