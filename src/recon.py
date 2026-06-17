import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

import data
import utils
from models.CLIP_model import Clipper
from models.fMRI2img_model import Brain_image, Brain_text
from models.VD_pipe import VD_pipe, reconstruction
from options import args


def prepare_data(args):
    test_path = "{}/webdataset_avg_split/test/subj0{}".format(args.data_path, args.subj)
    test_dl = data.get_dataloader(
        root_dir = test_path,
        batch_size = 1,
        num_workers = args.num_workers,
        seed = args.seed,
        is_shuffle = False,
        extensions = ['nsdgeneral.npy', 'nsdgeneral_wo_lowlevel.npy', 'jpg', 'coco73k.npy'],
        # extensions = ['nsdgeneral.npy', 'jpg', 'coco73k.npy'],
        prefetch_factor = args.prefetch_factor
    )
    return test_dl


def prepare_VD(args, device):
    vd_pipe = VD_pipe(args.model_cache_dir, args.text_image_ratio, device)
    return vd_pipe


def prepare_CLIP(args, device):
    clip_extractor = Clipper(model_cache_dir = args.model_cache_dir, use_hook = False, device = device)

    return clip_extractor


def prepare_voxel2clip(
    args,
    subj_dim_dict: dict = None,
    subj_dim_dict_wo_lowlevel: dict = None,
    out_dim_dict: dict = None,
    device: str = None
):
    if args.trainer_select == "fmri_text":
        voxel2clip_kwargs = dict(
            in_dim = subj_dim_dict_wo_lowlevel[args.subj],
            out_dim_text = out_dim_dict[args.trainer_select],
            adapter_hidden_states_dim = args.adapter_hidden_states_dim,
            model_hidden_states_dim = args.model_hidden_states_dim,
            num_mlp_blocks = args.num_mlp_blocks,
            adapter_dropout = args.adapter_dropout,
            embedder_dropout = args.embedder_dropout,
            mlp_dropout = args.mlp_dropout,
        )
        voxel2clip = Brain_text(**voxel2clip_kwargs).to(device)
        ckpt_path = os.path.join(args.ckpt_folder, args.text_model_name, f'subj0{args.subj}', f"{args.ckpt_from}.pth")
    elif args.trainer_select == "fmri_image":
        voxel2clip_kwargs = dict(
            in_dim = subj_dim_dict[args.subj],
            in_dim_wo_lowlevel = subj_dim_dict_wo_lowlevel[args.subj],
            out_dim_image = out_dim_dict[args.trainer_select],
            adapter_hidden_states_dim = args.adapter_hidden_states_dim,
            model_hidden_states_dim = args.model_hidden_states_dim,
            num_mlp_blocks = args.num_mlp_blocks,
            adapter_dropout = args.adapter_dropout,
            embedder_dropout = args.embedder_dropout,
            mlp_dropout = args.mlp_dropout,
        )
        voxel2clip = Brain_image(**voxel2clip_kwargs).to(device)
        ckpt_path = os.path.join(args.ckpt_folder, args.image_model_name, f'subj0{args.subj}', f"{args.ckpt_from}.pth")

    print("=" * 40)
    print(f"ckeckpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location = 'cpu')
    state_dict = checkpoint['model_state_dict']
    voxel2clip.load_state_dict(state_dict, strict = False)
    voxel2clip.requires_grad_(False)
    voxel2clip.eval().to(device)
    utils.count_params(voxel2clip, 'voxel2clip')
    print(f"EPOCH: {checkpoint['epoch']}")
    print("=" * 40)

    return voxel2clip


def main(device):
    subj_dim_dict = {1: 15724, 2: 14278, 5: 13039, 7: 12682}
    subj_dim_dict_wo_lowlevel = {1: 11067, 2: 10521, 5: 9378, 7: 9431}
    out_dim_dict = {"fmri_text": 77 * 768, "fmri_image": 257 * 768}

    # load data
    test_dl = prepare_data(args)

    # load models
    clip_extractor = prepare_CLIP(args, device)

    args.trainer_select = 'fmri_image'
    voxel2clip_image = prepare_voxel2clip(args, subj_dim_dict, subj_dim_dict_wo_lowlevel, out_dim_dict, device)

    args.trainer_select = 'fmri_text'
    voxel2clip_text = prepare_voxel2clip(args, subj_dim_dict, subj_dim_dict_wo_lowlevel, out_dim_dict, device)

    vd_pipe = prepare_VD(args, device)
    unet = vd_pipe.image_unet
    vae = vd_pipe.vae
    noise_scheduler = vd_pipe.scheduler

    # prepare save dir
    save_dir = os.path.join(args.results_path, f"subj0{str(args.subj)}")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # recon loop
    for val_i, (voxel, voxel_wo_lowlevel, image, coco) in enumerate(tqdm(test_dl, total = len(test_dl))):
        voxel = torch.mean(voxel, dim = 1).float().to(device)
        voxel_wo_lowlevel = torch.mean(voxel_wo_lowlevel, dim = 1).float().to(device)
        image = image.to(device)

        with torch.no_grad():
            grid, brain_recons, best_picks, recon_img = reconstruction(
                image = image,
                voxel = voxel,
                voxel_wo_lowlevel = voxel_wo_lowlevel,
                voxel2clip_text = voxel2clip_text,
                voxel2clip_image = voxel2clip_image,
                clip_extractor = clip_extractor,
                unet = unet,
                vae = vae,
                noise_scheduler = noise_scheduler,
                num_inference_steps = args.num_inference_steps,
                recons_per_sample = args.recons_per_sample,
                guidance_scale = args.guidance_scale,
                seed = args.seed,
                device = device
            )

            grid.savefig(os.path.join(save_dir, f'{val_i}.png'))
            plt.close(grid)
            brain_recons = brain_recons[:, best_picks.astype(np.int8)]
            torch.save(image, os.path.join(save_dir, f'{val_i}_img.pt'))
            torch.save(brain_recons, os.path.join(save_dir, f'{val_i}_rec.pt'))

    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print("save path:", save_dir)


if __name__ == "__main__":
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    utils.seed_everything(seed = args.seed)
    main(device)
