import os

import torch

import utils
from models.CLIP_model import Clipper
from models.fMRI2img_model import Brain_image, Brain_text
from nsd_access import NSDAccess
from options import args
from trainer import Trainer_image, Trainer_text


def config_device(args):
    if torch.cuda.is_available():
        number_devices = torch.cuda.device_count()
        print(f"Number os available GPUs: {number_devices}")

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    return device


def prepare_coco(args):
    nsda = NSDAccess(args.data_path)
    coco_73k = list(range(0, 73000))
    prompts_list = nsda.read_image_coco_info(coco_73k, info_type = 'captions')

    return prompts_list


def prepare_CLIP(args, device):
    clip_extractor = Clipper(model_cache_dir = args.model_cache_dir, use_hook = True, device = device)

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

    utils.count_params(voxel2clip, 'voxel2clip')
    return voxel2clip


def prepare_trainer(args, voxel2clip, clip_extractor, prompts_list, device):
    if args.trainer_select == "fmri_text":
        trainer = Trainer_text(args, voxel2clip, clip_extractor, prompts_list, device)
    elif args.trainer_select == "fmri_image":
        trainer = Trainer_image(args, voxel2clip, clip_extractor, prompts_list, device)
    return trainer


def main():
    args.ckpt_folder = os.path.join(args.ckpt_folder, args.model_name, f'subj0{args.subj}')

    subj_dim_dict = {1: 15724, 2: 14278, 5: 13039, 7: 12682}
    subj_dim_dict_wo_lowlevel = {1: 11067, 2: 10521, 5: 9378, 7: 9431}
    out_dim_dict = {"fmri_text": 77 * 768, "fmri_image": 257 * 768}

    print("*" * 60)
    print("****  Preparing device......  ****")
    device = config_device(args)
    print("*" * 60)

    utils.seed_everything(args.seed, cudnn_deterministic = False)

    # init prompts list
    print("*" * 60)
    print("****  Preparing coco......  ****")
    prompts_list = prepare_coco(args)
    print("*" * 60)

    # prepare models and trainer
    print("*" * 60)
    print("****  Preparing models......  ****")
    clip_extractor = prepare_CLIP(args, device)
    voxel2clip = prepare_voxel2clip(
        args = args,
        subj_dim_dict = subj_dim_dict,
        subj_dim_dict_wo_lowlevel = subj_dim_dict_wo_lowlevel,
        out_dim_dict = out_dim_dict,
        device = device
    )
    print("*" * 60)

    print("*" * 60)
    print("****    Preparing trainer......    ****")
    trainer = prepare_trainer(
        args = args,
        voxel2clip = voxel2clip,
        clip_extractor = clip_extractor,
        prompts_list = prompts_list,
        device = device
    )
    print("*" * 60)
    trainer.prepare_wandb(args)
    trainer.prepare_multi_gpu()

    # the ckpt folder should not contain any ckpt. If it contains something, which means you forget to change experiment name, and will cause overwrite.
    file_count = len(os.listdir(trainer.outdir))
    if file_count > 0:
        raise RuntimeError("The folder is not empty, please check to avoid overwriting! \n {}\n".format(trainer.outdir))

    # Train
    trainer.train()

    print("\n===Finished!===\n")


if __name__ == '__main__':
    main()
