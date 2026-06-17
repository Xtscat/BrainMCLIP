##################################
# log parameter
##################################
wandb_log=True
wandb_project="your_wandb_project_name"
model_name="your_model_name"

##################################
# data parameter
##################################
data_path="/path/to/nsd_data"
subj=7
num_workers=2
prefetch_factor=5
seed=42

##################################
# training parameter
##################################
gpu_id=0
trainer_select="fmri_image"
lr_scheduler_type="cycle"
max_lr=1e-3
batch_size=150
val_batch_size=50
num_epochs=500

stage_layer_lists='[[9,10,11,12,13,14,15,16,17,18,19],[23]]'

cka_mult=1e3
attn_mult=1e2
mse_mult=2e6
# mae_mult=1e3
# infonce_mult=1e0
# infonce_temp=1.0
rec_mult=1e1
cyc_mult=1e1

ckpt_folder="./checkpoints"
eval_interval=1
ckpt_interval=5

##################################
# model parameter
##################################
adapter_hidden_states_dim=256
model_hidden_states_dim=2048
num_mlp_blocks=2
adapter_dropout=0.15
embedder_dropout=0.5
mlp_dropout=0.15
model_cache_dir="./cache_weights"

##################################
# launch 
##################################
cd src/
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1

export CUDA_VISIBLE_DEVICES=$gpu_id
python main.py \
--wandb_log $wandb_log \
--wandb_project $wandb_project \
--model_name $model_name \
--data_path $data_path \
--subj $subj \
--num_workers $num_workers \
--prefetch_factor $prefetch_factor \
--seed $seed \
--gpu_id $gpu_id \
--trainer_select $trainer_select \
--lr_scheduler_type $lr_scheduler_type \
--max_lr $max_lr \
--batch_size $batch_size \
--val_batch_size $val_batch_size \
--num_epochs $num_epochs \
--stage_layer_lists $stage_layer_lists \
--cka_mult $cka_mult \
--attn_mult $attn_mult \
--mse_mult $mse_mult \
--rec_mult $rec_mult \
--ckpt_folder $ckpt_folder \
--eval_interval $eval_interval \
--ckpt_interval $ckpt_interval \
--adapter_hidden_states_dim $adapter_hidden_states_dim \
--model_hidden_states_dim $model_hidden_states_dim \
--num_mlp_blocks $num_mlp_blocks \
--adapter_dropout $adapter_dropout \
--embedder_dropout $embedder_dropout \
--mlp_dropout $mlp_dropout \
--model_cache_dir $model_cache_dir \
