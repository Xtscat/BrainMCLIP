import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description = "MindBridge Configuration")

##################################
# log parameter
##################################
parser.add_argument("--wandb_log", type = bool, default = True, help = "Whether to log to wandb", )
parser.add_argument("--wandb_project", type = str, default = "fMRI2img", help = "Wandb project name")
parser.add_argument(
    "--model_name",
    type = str,
    default = "testing",
    help = "name of model, used for ckpt saving and wandb logging (if enabled)",
)

##################################
# data parameter
##################################
parser.add_argument(
    "--data_path",
    type = str,
    default = "/media/SSD_1_2T/xt/data/natural-scenes-dataset",
    help = "Path to where NSD data is stored / where to download it to",
)
parser.add_argument("--subj", type = int, default = 1, choices = [1, 2, 5, 7], help = "Subject index to train on")
parser.add_argument("--num_workers", type = int, default = 0, help = "Number of workers in dataloader")
parser.add_argument("--prefetch_factor", type = int, default = 0, help = "Number of preloads")
parser.add_argument("--seed", type = int, default = 42, help = "Seed for reproducibility")

##################################
# training parameter
##################################
parser.add_argument("--gpu_id", type = int, default = None, help = "ID of the GPU to be used")
parser.add_argument(
    "--trainer_select",
    type = str,
    default = "fmri_text",
    choices = ['fmri_text', 'fmri_image'],
    help = "name of trainer [fmri_text, fmri_image]"
)
parser.add_argument(
    "--lr_scheduler_type",
    type = str,
    default = 'cycle',
    choices = ['cycle', 'linear', 'plateau'],
    help = "Type of learning rate scheduler",
)
parser.add_argument("--max_lr", type = float, default = 0, help = "Max learning rate")
parser.add_argument("--batch_size", type = int, default = 0, help = "Batch size per GPU")
parser.add_argument("--val_batch_size", type = int, default = 0, help = "Validation batch size per GPU")
parser.add_argument("--num_epochs", type = int, default = 0, help = "number of epochs of training")

parser.add_argument("--stage_layer_lists", type = str, default = '[1]', help = "How to organize stages")

parser.add_argument("--rdm_mult", type = float, default = 0, help = "The weight of rdm loss")
parser.add_argument("--cka_mult", type = float, default = 0, help = "The weight of cka loss")
parser.add_argument("--attn_mult", type = float, default = 0, help = "The weight of attn loss")
parser.add_argument("--mse_mult", type = float, default = 0, help = "The weight of mse loss")
parser.add_argument("--mae_mult", type = float, default = 0, help = "The weight of mae loss")
parser.add_argument("--infonce_mult", type = float, default = 0, help = "The weight of info nce loss")
parser.add_argument("--infonce_temp", type = float, default = 0, help = "The temperture of info nce loss")
parser.add_argument(
    "--cls_token_softclip_mult", type = float, default = 0, help = "The weight of softclip loss of cls token"
)
parser.add_argument("--cls_token_cos_mult", type = float, default = 0, help = "The weight of cos loss of cls token")
parser.add_argument("--rec_mult", type = float, default = 0, help = "The weight of rec loss")
parser.add_argument("--cyc_mult", type = float, default = 0, help = "The weight of cyc loss")

parser.add_argument(
    "--ckpt_folder",
    type = str,
    default = f"{Path(__file__).resolve().parent.parent}/checkpoints",
    help = "The path of model checkpoints"
)
parser.add_argument("--eval_interval", type = int, default = 10, help = "Evaluate the model every x epochs")
parser.add_argument(
    "--ckpt_interval", type = int, default = 10, help = "Save backup ckpt and reconstruct every x epochs",
)

##################################
# model parameter
##################################
parser.add_argument("--adapter_hidden_states_dim", type = int, default = 256, help = "Hidden size of adapter")
parser.add_argument("--model_hidden_states_dim", type = int, default = 2048, help = "Hidden size of MLP")
parser.add_argument("--num_mlp_blocks", type = int, default = 2, help = "Number of Hidden layers in MLP")
parser.add_argument("--adapter_dropout", type = float, default = 0, help = "Dropout parameter of adapter")
parser.add_argument("--embedder_dropout", type = float, default = 0.5, help = "Dropout parameter of embedder")
parser.add_argument("--mlp_dropout", type = float, default = 0.5, help = "Dropout parameter of MLP")
parser.add_argument(
    "--model_cache_dir",
    type = str,
    default = f"{Path(__file__).resolve().parent.parent}/cache_weights",
    # default = '../weights',
    help = "Where is cached Versatile Diffusion model; if not cached will download to this path",
)

##################################
# image recon parameter
##################################
parser.add_argument(
    "--ckpt_from", type = str, default = 'last', choices = ['last', 'best'], help = "ckpt_from ['last', 'best']",
)
parser.add_argument(
    "--image_model_name", type = str, default = None, help = "Which pretrained fmri_image model to load"
)
parser.add_argument("--text_model_name", type = str, default = None, help = "Which pretrained fmri_text model to load")
parser.add_argument("--results_path", type = str, default = None, help = "path to save reconstructed images")
parser.add_argument(
    "--text_image_ratio",
    type = float,
    default = 0.5,
    help = "text_image_ratio in Versatile Diffusion. Only valid when use_text=True. 0.5 means equally weight text and image, 0 means use only image",
)
parser.add_argument("--guidance_scale", type = float, default = 5.0, help = "Guidance scale for diffusion model.")
parser.add_argument(
    "--num_inference_steps", type = int, default = 20, help = "Number of inference steps for diffusion model.",
)
parser.add_argument(
    "--recons_per_sample",
    type = int,
    default = 8,
    help = "How many recons to output, to then automatically pick the best one (MindEye uses 16)",
)

args = parser.parse_args()
args.stage_layer_lists = json.loads(args.stage_layer_lists)
