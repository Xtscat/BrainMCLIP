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
ckpt_folder="./checkpoints"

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
# recon parameter
##################################
ckpt_from='best'
image_model_name='image_wo_cyc_loss'
text_model_name='fMRI2img_text_wo_lowlevel'
results_path='./recon_images'
text_image_ratio=0.5
guidance_scale=5.0
num_inference_steps=20
recons_per_sample=8

# ##################################
# # launch recon
# ##################################
# cd src/
#
# CUDA_VISIBLE_DEVICES=$gpu_id
# python recon.py \
# --data_path $data_path \
# --subj $subj \
# --num_workers $num_workers \
# --prefetch_factor $prefetch_factor \
# --seed $seed \
# --gpu_id $gpu_id \
# --ckpt_folder $ckpt_folder \
# --adapter_hidden_states_dim $adapter_hidden_states_dim \
# --model_hidden_states_dim $model_hidden_states_dim \
# --num_mlp_blocks $num_mlp_blocks \
# --adapter_dropout $adapter_dropout \
# --embedder_dropout $embedder_dropout \
# --mlp_dropout $mlp_dropout \
# --model_cache_dir $model_cache_dir \
# --ckpt_from $ckpt_from \
# --image_model_name $image_model_name \
# --text_model_name $text_model_name \
# --results_path $results_path \
# --text_image_ratio $text_image_ratio \
# --guidance_scale $guidance_scale \
# --num_inference_steps $num_inference_steps \
# --recons_per_sample $recons_per_sample

##################################
# launch eval
##################################
cd src/
python eval.py \
--subj $subj \
--gpu_id $gpu_id \
--results_path $results_path \
