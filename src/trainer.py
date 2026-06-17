import os
from abc import abstractmethod
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

import data
import utils


class Trainer:
    def __init__(self, args, voxel2clip, clip_extractor, prompts_list, device) -> None:
        self.args = args
        self.outdir = self.args.ckpt_folder

        if not os.path.exists(self.outdir):
            os.makedirs(self.outdir, exist_ok = True)

        self.voxel2clip = voxel2clip.to(device) if voxel2clip is not None else None

        self.clip_extractor = clip_extractor
        self.prompts_list = prompts_list
        self.device = device
        self.epoch_start = 0

        self.prepare_dataloader()
        self.prepare_optimizer()
        self.prepare_scheduler()

    @abstractmethod
    def prepare_dataloader(self):
        pass

    def prepare_optimizer(self):
        no_decay = ['bias', 'Norm', 'temperature']
        opt_grouped_parameters = [
            {
                'params': [p for n, p in self.voxel2clip.named_parameters() if not any(nd in n for nd in no_decay)],
                'weight_decay': 1e-2
            }, {
                'params': [p for n, p in self.voxel2clip.named_parameters() if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        self.optimizer = torch.optim.AdamW(opt_grouped_parameters, lr = self.args.max_lr)

    def prepare_scheduler(self):
        one_epoch_steps = len(self.train_dl)
        total_steps = self.args.num_epochs * one_epoch_steps
        print("one_epoch_steps_per_gpu:", one_epoch_steps)
        print("total_steps:", total_steps)

        if self.args.lr_scheduler_type == 'linear':
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, total_iters = total_steps, last_epoch = -1
            )
        elif self.args.lr_scheduler_type == 'cycle':
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr = self.args.max_lr,
                total_steps = total_steps,
                final_div_factor = 100,
                last_epoch = -1,
                pct_start = 2 / self.args.num_epochs,
            )

    def prepare_wandb(self, args):
        if args.wandb_log:
            import wandb
            wandb_run = args.model_name
            wandb_notes = ''

            print(f"Wandb project {args.wandb_project} run {wandb_run}")
            wandb.login(host = 'https://api.wandb.ai')
            wandb_config = vars(args)
            print("wandb_config:\n", wandb_config)
            wandb.init(project = args.wandb_project, name = wandb_run, config = wandb_config, notes = wandb_notes)
            wandb.run.log_code(f"{Path(__file__).resolve().parent.parent}/src/")
            wandb.run.log_code(f"{Path(__file__).resolve().parent.parent}/scripts/")

    def process_sublist(self, sublist: list = None):
        if len(sublist) < 5:
            sublist.extend([sublist[-1]] * (5 - len(sublist)))
        elif len(sublist) > 5:
            sublist = sublist[: 5]
        return sublist

    @abstractmethod
    def prepare_multi_gpu(self):
        pass

    @abstractmethod
    def train(self, local_rank):
        pass

    @abstractmethod
    def train_epoch(self, epoch: int = None):
        pass

    @abstractmethod
    def train_step(
        self, voxel: torch.tensor = None, image: torch.tensor = None, captions: list = None, epoch: int = None
    ):
        pass

    @abstractmethod
    def eval_epoch(self, epoch: int = None):
        pass

    @abstractmethod
    def eval_step(
        self, voxel: torch.tensor = None, image: torch.tensor = None, captions: list = None, epoch: int = None
    ):
        pass

    def save_ckpt(self, tag, epoch):
        ckpt_path = self.outdir + f'/{tag}.pth'
        print(f'saving {ckpt_path}', flush = True)
        try:
            torch.save(
                {
                    'epoch': epoch,
                    'model_state_dict': self.voxel2clip.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'lr_scheduler': self.lr_scheduler.state_dict(),
                    'train_losses': self.losses,
                    'val_losses': self.val_losses,
                    'lrs': self.lrs,
                }, ckpt_path
            )
        except:
            print("Couldn't save... moving on to prevent crashing.")

    def save(self, epoch):
        self.save_ckpt(f'last', epoch)
        # save best model
        current_sim = (self.val_cos_sims) / (self.val_i + 1)
        if current_sim > self.best_sim:
            self.best_sim = current_sim
            self.best_epoch = epoch
            self.save_ckpt(f'best', epoch)
        else:
            print(
                f'Not best - current_similarity: {current_sim:.3f} @ epoch {epoch}, best_similarity: {self.best_sim:.3f} @ epoch {self.best_epoch}'
            )

    @abstractmethod
    def log_train(self):
        pass

    @abstractmethod
    def log_val(self):
        pass


class Trainer_image(Trainer):
    def __init__(self, args, voxel2clip, clip_extractor, prompts_list, device) -> None:
        super().__init__(args, voxel2clip, clip_extractor, prompts_list, device)

    def prepare_dataloader(self):
        # Prepare data and dataloader
        print("****  Preparing data and dataloader......  ****")
        self.train_dl, self.val_dl = data.get_dls(
            subj = self.args.subj,
            data_path = self.args.data_path,
            batch_size = self.args.batch_size,
            val_batch_size = self.args.val_batch_size,
            num_workers = self.args.num_workers,
            seed = self.args.seed,
            is_shuffle = True,
            extensions = ['nsdgeneral.npy', 'nsdgeneral_wo_lowlevel.npy', 'jpg'],
            prefetch_factor = self.args.prefetch_factor
        )
        self.num_batches = len(self.train_dl)

    def train(self):
        epoch = self.epoch_start
        self.losses, self.val_losses, self.lrs = [], [], []
        self.best_sim = 0
        self.best_epoch = 0

        print(f"{self.args.model_name} starting with epoch {epoch} / {self.args.num_epochs}")
        progress_bar = tqdm(range(epoch, self.args.num_epochs))

        for epoch in progress_bar:
            self.voxel2clip.train()

            # train loss
            self.cos_sims = 0.
            self.loss_cka_image_sum = 0.
            self.loss_attn_image_sum = 0.
            self.loss_mse_image_sum = 0.
            self.loss_mse_image_stage_1_sum = 0.
            self.loss_mse_image_stage_2_sum = 0.
            self.loss_mae_image_sum = 0.
            self.loss_infonce_image_sum = 0.
            self.loss_rec_sum = 0.
            self.loss_rec_wo_lowlevel_sum = 0.
            self.loss_cyc_sum = 0.
            self.loss_cyc_wo_lowlevel_sum = 0.

            # val loss
            self.val_cos_sims = 0.
            self.val_loss_cka_image_sum = 0.
            self.val_loss_attn_image_sum = 0.
            self.val_loss_mse_image_sum = 0.
            self.val_loss_mse_image_stage_1_sum = 0.
            self.val_loss_mse_image_stage_2_sum = 0.
            self.val_loss_mae_image_sum = 0.
            self.val_loss_infonce_image_sum = 0.
            self.val_loss_rec_sum = 0.
            self.val_loss_rec_wo_lowlevel_sum = 0.
            self.val_loss_cyc_sum = 0.
            self.val_loss_cyc_wo_lowlevel_sum = 0.

            # wandb logging
            self.train_epoch(epoch)
            self.log_train()

            if epoch % self.args.eval_interval == 0:
                self.eval_epoch(epoch)
                self.log_val()

            progress_dict = {"epoch": epoch, "lr": self.logs["train/lr"], "loss": self.logs["train/loss"], }

            progress_bar.set_postfix(progress_dict)

            # Uploading logs to wandb
            if self.args.wandb_log:
                wandb.log(self.logs)
            # Save model
            if epoch % self.args.ckpt_interval == 0 or epoch == self.args.num_epochs - 1:
                self.save(epoch)

    def train_epoch(self, epoch: int = None):
        with tqdm(total = len(self.train_dl), desc = f'Epoch {epoch} Training', leave = False) as pbar:
            for train_i, data_i in enumerate(self.train_dl):
                self.train_i = train_i
                voxel, voxel_wo_lowlevel, image = data_i
                voxel = torch.mean(voxel, dim = 1).float().to(self.device)
                voxel_wo_lowlevel = torch.mean(voxel_wo_lowlevel, dim = 1).float().to(self.device)
                image = image.to(self.device)

                self.train_step(voxel, voxel_wo_lowlevel, image, epoch)
                pbar.update(1)

    def train_step(
        self,
        voxel: torch.tensor = None,
        voxel_wo_lowlevel: torch.tensor = None,
        image: torch.tensor = None,
        epoch: int = None
    ):
        loss = 0.
        self.optimizer.zero_grad()

        clip_image_feature_maps = self.clip_extractor.embed_image_with_hook(image)

        clip_stage_1 = [clip_image_feature_maps[i] for i in self.args.stage_layer_lists[0]]
        clip_stage_1 = torch.mean(torch.stack(clip_stage_1, dim = 0), dim = 0)
        clip_stage_2 = [clip_image_feature_maps[i] for i in self.args.stage_layer_lists[1]]
        clip_stage_2 = torch.mean(torch.stack(clip_stage_2, dim = 0), dim = 0)
        clip_embedding = torch.mean(torch.stack((clip_stage_1, clip_stage_2), dim = 0), dim = 0)

        clip_cls_token = clip_embedding[0]
        clip_patch_tokens = clip_embedding[1 :]
        clip_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, clip_patch_tokens)

        fmri_stage_1, fmri_stage_2, rec_loss, rec_loss_wo_lowlevel, cyc_loss, cyc_loss_wo_lowlevel = self.voxel2clip(
            voxel, voxel_wo_lowlevel
        )
        fmri_embedding = torch.mean(torch.stack((fmri_stage_1, fmri_stage_2), dim = 0), dim = 0)

        fmri_embedding = fmri_embedding.reshape(-1, 257, 768)
        fmri_patch_tokens = fmri_embedding[1 :]
        fmri_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, fmri_patch_tokens)
        del clip_cls_token, clip_patch_tokens, fmri_patch_tokens

        clip_norm_embedding = nn.functional.normalize(clip_embedding.flatten(1), dim = -1)
        fmri_norm_embedding = nn.functional.normalize(fmri_embedding.flatten(1), dim = -1)

        # image mse loss
        if self.args.mse_mult:
            loss_mse_image = nn.MSELoss()(fmri_norm_embedding, clip_norm_embedding)
            loss_mse_image_stage_1 = nn.MSELoss()(
                nn.functional.normalize(fmri_stage_1), nn.functional.normalize(clip_stage_1.flatten(1))
            )
            loss_mse_image_stage_2 = nn.MSELoss()(
                nn.functional.normalize(fmri_stage_2), nn.functional.normalize(clip_stage_2.flatten(1))
            )
            del fmri_stage_1, fmri_stage_2, clip_stage_1, clip_stage_2
            utils.check_nan(loss_mse_image, "loss_mse_image")
            loss += self.args.mse_mult * (loss_mse_image+loss_mse_image_stage_1+loss_mse_image_stage_2)
            self.loss_mse_image_sum += loss_mse_image.item()
            self.loss_mse_image_stage_1_sum += loss_mse_image_stage_1.item()
            self.loss_mse_image_stage_2_sum += loss_mse_image_stage_2.item()

        # image cka loss
        if self.args.cka_mult:
            loss_cka_image = utils.cka_loss(clip_embedding, fmri_embedding)
            del clip_embedding, fmri_embedding
            utils.check_nan(loss_cka_image, 'loss_cka_image')
            loss += self.args.cka_mult * loss_cka_image
            self.loss_cka_image_sum += loss_cka_image.item()

        # image attention map loss
        if self.args.attn_mult:
            loss_attn_image = nn.MSELoss()(clip_attention_map, fmri_attention_map)
            utils.check_nan(loss_attn_image, 'loss_attn_image')
            loss += self.args.attn_mult * loss_attn_image
            self.loss_attn_image_sum += loss_attn_image.item()

        # image mae loss
        if self.args.mae_mult:
            loss_mae_image = nn.L1Loss()(fmri_norm_embedding, clip_norm_embedding)
            utils.check_nan(loss_mae_image, "loss_mae_image")
            loss += self.args.mae_mult * loss_mae_image
            self.loss_mae_image_sum += loss_mae_image.item()

        # image infonce loss
        if self.args.infonce_mult:
            loss_infonce_image = utils.infonce_loss(fmri_norm_embedding, clip_norm_embedding, self.args.infonce_temp)
            utils.check_nan(loss_infonce_image, 'loss_infonce_image')
            loss += self.args.infonce_mult * loss_infonce_image
            self.loss_infonce_image_sum += loss_infonce_image.item()

        # rec loss
        if self.args.rec_mult:
            utils.check_nan(rec_loss, "rec_loss")
            utils.check_nan(rec_loss_wo_lowlevel, "rec_loss_wo_lowlevel")
            loss += self.args.rec_mult * rec_loss
            loss += self.args.rec_mult * rec_loss_wo_lowlevel
            self.loss_rec_sum += rec_loss.item()
            self.loss_rec_wo_lowlevel_sum += rec_loss_wo_lowlevel.item()

        # cyc loss
        if self.args.cyc_mult:
            utils.check_nan(cyc_loss, 'cyc_loss')
            utils.check_nan(cyc_loss_wo_lowlevel, 'cyc_loss_wo_lowlevel')
            loss += self.args.cyc_mult * cyc_loss
            loss += self.args.cyc_mult * cyc_loss_wo_lowlevel
            self.loss_cyc_sum += cyc_loss.item()
            self.loss_cyc_wo_lowlevel_sum += cyc_loss_wo_lowlevel.item()

        loss.backward()

        self.optimizer.step()
        self.losses.append(loss.item())
        self.lrs.append(self.optimizer.param_groups[0]['lr'])
        self.lr_scheduler.step()

        self.cos_sims += nn.functional.cosine_similarity(fmri_norm_embedding, clip_norm_embedding).mean().item()

    def eval_epoch(self, epoch: int = None):
        print("Evaluating...")
        self.voxel2clip.eval()

        for val_i, data_i in enumerate(self.val_dl):
            self.val_i = val_i
            voxel, voxel_wo_lowlevel, image = data_i
            voxel = torch.mean(voxel, dim = 1).float().to(self.device)
            voxel_wo_lowlevel = torch.mean(voxel_wo_lowlevel, dim = 1).float().to(self.device)
            image = image.to(self.device)

            print(">>> Eopch{} | Eval{} | voxel: {}".format(epoch, val_i, voxel.shape), flush = True)
            self.eval_step(voxel, voxel_wo_lowlevel, image, epoch)

    def eval_step(
        self,
        voxel: torch.tensor = None,
        voxel_wo_lowlevel: torch.tensor = None,
        image: torch.tensor = None,
        epoch: int = None
    ):
        val_loss = 0.0
        with torch.no_grad():
            clip_image_feature_maps = self.clip_extractor.embed_image_with_hook(image)

            clip_stage_1 = [clip_image_feature_maps[i] for i in self.args.stage_layer_lists[0]]
            clip_stage_1 = torch.mean(torch.stack(clip_stage_1, dim = 0), dim = 0)
            clip_stage_2 = [clip_image_feature_maps[i] for i in self.args.stage_layer_lists[1]]
            clip_stage_2 = torch.mean(torch.stack(clip_stage_2, dim = 0), dim = 0)
            clip_embedding = torch.mean(torch.stack((clip_stage_1, clip_stage_2), dim = 0), dim = 0)

            clip_cls_token = clip_embedding[0]
            clip_patch_tokens = clip_embedding[1 :]
            clip_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, clip_patch_tokens)

            fmri_stage_1, fmri_stage_2, val_rec_loss, val_rec_loss_wo_lowlevel, val_cyc_loss, val_cyc_loss_wo_lowlevel = self.voxel2clip(
                voxel, voxel_wo_lowlevel
            )
            fmri_embedding = torch.mean(torch.stack((fmri_stage_1, fmri_stage_2), dim = 0), dim = 0)

            fmri_embedding = fmri_embedding.reshape(-1, 257, 768)
            fmri_other_tokens = fmri_embedding[1 :]
            fmri_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, fmri_other_tokens)
            del clip_cls_token, clip_patch_tokens, fmri_other_tokens

            clip_norm_embedding = nn.functional.normalize(clip_embedding.flatten(1), dim = -1)
            fmri_norm_embedding = nn.functional.normalize(fmri_embedding.flatten(1), dim = -1)

            # image mse loss
            if self.args.mse_mult:
                val_loss_mse_image = nn.MSELoss()(fmri_norm_embedding, clip_norm_embedding)
                val_loss_mse_image_stage_1 = nn.MSELoss()(
                    nn.functional.normalize(fmri_stage_1), nn.functional.normalize(clip_stage_1.flatten(1))
                )
                val_loss_mse_image_stage_2 = nn.MSELoss()(
                    nn.functional.normalize(fmri_stage_2), nn.functional.normalize(clip_stage_2.flatten(1))
                )
                del fmri_stage_1, fmri_stage_2, clip_stage_1, clip_stage_2
                utils.check_nan(val_loss_mse_image, "val_loss_mse_image")
                val_loss += self.args.mse_mult * (
                    val_loss_mse_image+val_loss_mse_image_stage_1+val_loss_mse_image_stage_2
                )
                self.val_loss_mse_image_sum += val_loss_mse_image.item()
                self.val_loss_mse_image_stage_1_sum += val_loss_mse_image_stage_1.item()
                self.val_loss_mse_image_stage_2_sum += val_loss_mse_image_stage_2.item()

            # image cka loss
            if self.args.cka_mult:
                val_loss_cka_image = utils.cka_loss(clip_embedding, fmri_embedding)
                del clip_embedding, fmri_embedding
                utils.check_nan(val_loss_cka_image, 'val_loss_cka_image')
                val_loss += self.args.cka_mult * val_loss_cka_image
                self.val_loss_cka_image_sum += val_loss_cka_image.item()

            # image attention map loss
            if self.args.attn_mult:
                val_loss_attn_image = nn.MSELoss()(clip_attention_map, fmri_attention_map)
                utils.check_nan(val_loss_attn_image, 'val_loss_attn_image')
                val_loss += self.args.attn_mult * val_loss_attn_image
                self.val_loss_attn_image_sum += val_loss_attn_image.item()

            # image mae loss
            if self.args.mae_mult:
                val_loss_mae_image = nn.L1Loss()(fmri_norm_embedding, clip_norm_embedding)
                utils.check_nan(val_loss_mae_image, "val_loss_mae_image")
                val_loss += self.args.mae_mult * val_loss_mae_image
                self.val_loss_mae_image_sum += val_loss_mae_image.item()

            # image infonce loss
            if self.args.infonce_mult:
                val_loss_infonce_image = utils.infonce_loss(
                    fmri_norm_embedding, clip_norm_embedding, self.args.infonce_temp
                )
                utils.check_nan(val_loss_infonce_image, "val_loss_infonce_image")
                val_loss += self.args.infonce_mult * val_loss_infonce_image
                self.val_loss_infonce_image_sum += val_loss_infonce_image.item()

            # rec loss
            if self.args.rec_mult:
                utils.check_nan(val_rec_loss, "val_rec_loss")
                val_loss += self.args.rec_mult * val_rec_loss
                val_loss += self.args.rec_mult * val_rec_loss_wo_lowlevel
                self.val_loss_rec_sum += val_rec_loss.item()
                self.val_loss_rec_wo_lowlevel_sum += val_rec_loss_wo_lowlevel.item()

            # cyc loss
            if self.args.cyc_mult:
                utils.check_nan(val_cyc_loss, 'cyc_loss')
                utils.check_nan(val_cyc_loss_wo_lowlevel, 'cyc_loss_wo_lowlevel')
                val_loss += self.args.cyc_mult * val_cyc_loss
                val_loss += self.args.cyc_mult * val_cyc_loss_wo_lowlevel
                self.val_loss_cyc_sum += val_cyc_loss.item()
                self.val_loss_cyc_wo_lowlevel_sum += val_cyc_loss_wo_lowlevel.item()

            self.val_losses.append(val_loss.item())

            self.val_cos_sims += nn.functional.cosine_similarity(fmri_norm_embedding, clip_norm_embedding).mean().item()

    def log_train(self):
        self.logs = {
            "train/loss": np.mean(self.losses[-(self.train_i + 1):]),
            "train/lr": self.lrs[-1],
            "train/num_steps": len(self.losses),
            "train/cosine_sim_image": self.cos_sims / (self.train_i + 1),
            "train/loss_attn_image": self.loss_attn_image_sum / (self.train_i + 1),
            "train/loss_cka_image": self.loss_cka_image_sum / (self.train_i + 1),
            "train/loss_mse_image": self.loss_mse_image_sum / (self.train_i + 1),
            "train/loss_mse_image_stage_1": self.loss_mse_image_stage_1_sum / (self.train_i + 1),
            "train/loss_mse_image_stage_2": self.loss_mse_image_stage_2_sum / (self.train_i + 1),
            "train/loss_mae_iamge": self.loss_mae_image_sum / (self.train_i + 1),
            "train/loss_infonce_image": self.loss_infonce_image_sum / (self.train_i + 1),
            "train/loss_rec": self.loss_rec_sum / (self.train_i + 1),
            "train/loss_rec_wo_lowlevel": self.loss_rec_wo_lowlevel_sum / (self.train_i + 1),
            "train/loss_cyc": self.loss_cyc_sum / (self.train_i + 1),
            "train/loss_cyc_wo_lowlevel": self.loss_cyc_wo_lowlevel_sum / (self.train_i + 1)
        }
        print(f"train/loss: {np.mean(self.losses[-(self.train_i + 1):])}")
        print(f"train/loss_attn_image: {self.loss_attn_image_sum / (self.train_i + 1)}")
        print(f"train/loss_cka_image: {self.loss_cka_image_sum / (self.train_i + 1)}")
        print(f"train/loss_mse_image: {self.loss_mse_image_sum / (self.train_i + 1)}")
        print(f"train/loss_mse_image_stage_1: {self.loss_mse_image_stage_1_sum / (self.train_i + 1)}")
        print(f"train/loss_mse_image_stage_2: {self.loss_mse_image_stage_2_sum / (self.train_i + 1)}")
        print(f"train/loss_mae_iamge: {self.loss_mae_image_sum / (self.train_i + 1)}")
        print(f"train/loss_infonce_image: {self.loss_infonce_image_sum / (self.train_i + 1)}")
        print(f"train/loss_rec: {self.loss_rec_sum / (self.train_i + 1)}")
        print(f"train/loss_rec_wo_lowlevel: {self.loss_rec_wo_lowlevel_sum / (self.train_i + 1)}")
        print(f"train/loss_cyc: {self.loss_cyc_sum / (self.train_i + 1)}")
        print(f"train/loss_cyc_wo_lowlevel: {self.loss_cyc_wo_lowlevel_sum / (self.train_i + 1)}")
        print(f"train/cosine_sim_image: {self.cos_sims / (self.train_i + 1)}")

    def log_val(self):
        self.logs.update(
            {
                "val/loss": np.mean(self.val_losses[-(self.val_i + 1):]),
                "val/num_steps": len(self.val_losses),
                "val/cosine_sim_image": self.val_cos_sims / (self.val_i + 1),
                "val/loss_attn_image": self.val_loss_attn_image_sum / (self.val_i + 1),
                "val/loss_cka_image": self.val_loss_cka_image_sum / (self.val_i + 1),
                "val/loss_mse_image": self.val_loss_mse_image_sum / (self.val_i + 1),
                "val/loss_mse_image_stage_1": self.val_loss_mse_image_stage_1_sum / (self.val_i + 1),
                "val/loss_mse_image_stage_2": self.val_loss_mse_image_stage_2_sum / (self.val_i + 1),
                "val/loss_mae_iamge": self.val_loss_mae_image_sum / (self.val_i + 1),
                "val/loss_infonce_image": self.val_loss_infonce_image_sum / (self.val_i + 1),
                "val/loss_rec": self.val_loss_rec_sum / (self.val_i + 1),
                "val/loss_rec_wo_lowlevel": self.val_loss_rec_wo_lowlevel_sum / (self.val_i + 1),
                "val/loss_cyc": self.val_loss_cyc_sum / (self.val_i + 1),
                "val/loss_cyc_wo_lowlevel": self.val_loss_cyc_wo_lowlevel_sum / (self.val_i + 1)
            }
        )
        print(f"val/loss: {np.mean(self.val_losses[-(self.val_i + 1):])}")
        print(f"val/loss_attn_image: {self.val_loss_attn_image_sum / (self.val_i + 1)}")
        print(f"val/loss_cka_image: {self.val_loss_cka_image_sum / (self.val_i + 1)}")
        print(f"val/loss_mse_image: {self.val_loss_mse_image_sum / (self.val_i + 1)}")
        print(f"val/loss_mse_image_stage_1: {self.val_loss_mse_image_stage_1_sum / (self.val_i + 1)}")
        print(f"val/loss_mse_image_stage_2: {self.val_loss_mse_image_stage_2_sum / (self.val_i + 1)}")
        print(f"val/loss_mae_iamge: {self.val_loss_mae_image_sum / (self.val_i + 1)}")
        print(f"val/loss_infonce_image: {self.val_loss_infonce_image_sum / (self.val_i + 1)}")
        print(f"val/loss_rec: {self.val_loss_rec_sum / (self.val_i + 1)}")
        print(f"val/loss_rec_wo_lowlevel: {self.val_loss_rec_wo_lowlevel_sum / (self.val_i + 1)}")
        print(f"val/loss_cyc: {self.val_loss_cyc_sum / (self.val_i + 1)}")
        print(f"val/loss_cyc_wo_lowlevel: {self.val_loss_cyc_wo_lowlevel_sum / (self.val_i + 1)}")
        print(f"val/cosine_sim_image: {self.val_cos_sims / (self.val_i + 1)}")


class Trainer_text(Trainer):
    def __init__(self, args, voxel2clip, clip_extractor, prompts_list, device) -> None:
        super().__init__(args, voxel2clip, clip_extractor, prompts_list, device)

    def prepare_dataloader(self):
        # Prepare data and dataloader
        print("****  Preparing data and dataloader......  ****")
        self.train_dl, self.val_dl = data.get_dls(
            subj = self.args.subj,
            data_path = self.args.data_path,
            batch_size = self.args.batch_size,
            val_batch_size = self.args.val_batch_size,
            num_workers = self.args.num_workers,
            seed = self.args.seed,
            is_shuffle = True,
            extensions = ['nsdgeneral_wo_lowlevel.npy', 'coco73k.npy'],
            prefetch_factor = self.args.prefetch_factor
        )
        self.num_batches = len(self.train_dl)

    def train(self):
        epoch = self.epoch_start
        self.losses, self.val_losses, self.lrs = [], [], []
        self.best_sim = 0
        self.best_epoch = 0

        print(f"{self.args.model_name} starting with epoch {epoch} / {self.args.num_epochs}")
        progress_bar = tqdm(range(epoch, self.args.num_epochs))

        for epoch in progress_bar:
            self.voxel2clip.train()

            # train loss
            self.cos_sims = 0.
            self.loss_cka_text_sum = 0.
            self.loss_attn_text_sum = 0.
            self.loss_mse_text_sum = 0.
            self.loss_mae_text_sum = 0.
            self.loss_infonce_text_sum = 0.
            self.loss_text_text_sum = 0.
            self.loss_rec_sum = 0.

            # val loss
            self.val_cos_sims = 0.
            self.val_loss_cka_text_sum = 0.
            self.val_loss_attn_text_sum = 0.
            self.val_loss_mse_text_sum = 0.
            self.val_loss_mae_text_sum = 0.
            self.val_loss_infonce_text_sum = 0.
            self.val_loss_text_text_sum = 0.
            self.val_loss_rec_sum = 0.

            # wandb logging
            self.train_epoch(epoch)
            self.log_train()

            if epoch % self.args.eval_interval == 0:
                self.eval_epoch(epoch)
                self.log_val()

            progress_dict = {"epoch": epoch, "lr": self.logs["train/lr"], "loss": self.logs["train/loss"], }
            progress_bar.set_postfix(progress_dict)

            # Uploading logs to wandb
            if self.args.wandb_log:
                wandb.log(self.logs)
            # Save model
            if epoch % self.args.ckpt_interval == 0 or epoch == self.args.num_epochs - 1:
                self.save(epoch)

    def train_epoch(self, epoch):
        with tqdm(total = len(self.train_dl), desc = f'Epoch {epoch} Training', leave = False) as pbar:
            for train_i, data_i in enumerate(self.train_dl):
                self.train_i = train_i
                voxel, coco = data_i
                voxel = torch.mean(voxel, dim = 1).to(self.device).float()

                coco_ids = coco.squeeze().tolist()
                if type(coco_ids) is int:
                    coco_ids = [coco_ids, ]
                current_prompt_list = [self.prompts_list[coco_id] for coco_id in coco_ids]
                captions = [
                    item['caption'] for sublist in current_prompt_list for item in self.process_sublist(sublist)
                ]

                self.train_step(voxel, captions, epoch)
                pbar.update(1)

    def train_step(self, voxel: torch.tensor = None, captions: list = None, epoch: int = None):
        loss = 0.
        self.optimizer.zero_grad()

        clip_embedding = self.clip_extractor.embed_text(captions)
        clip_embedding = clip_embedding.reshape(-1, 5, 77, 768)
        clip_embedding = clip_embedding.mean(dim = 1)

        clip_cls_token = clip_embedding[0]
        clip_patch_tokens = clip_embedding[1 :]
        clip_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, clip_patch_tokens)

        fmri_embedding, rec_loss = self.voxel2clip(voxel)
        fmri_embedding = fmri_embedding.reshape(-1, 77, 768)
        fmri_path_tokens = fmri_embedding[1 :]
        fmri_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, fmri_path_tokens)
        del clip_cls_token, clip_patch_tokens, fmri_path_tokens

        clip_norm_embedding = nn.functional.normalize(clip_embedding.flatten(1), dim = -1)
        fmri_norm_embedding = nn.functional.normalize(fmri_embedding.flatten(1), dim = -1)

        # image cka loss
        if self.args.cka_mult:
            loss_cka_text = utils.cka_loss(clip_embedding, fmri_embedding)
            del clip_embedding, fmri_embedding
            utils.check_nan(loss_cka_text, 'loss_cka_text')
            loss += self.args.cka_mult * loss_cka_text
            self.loss_cka_text_sum += loss_cka_text.item()

        # image attention map loss
        if self.args.attn_mult:
            loss_attn_text = nn.MSELoss()(clip_attention_map, fmri_attention_map)
            utils.check_nan(loss_attn_text, 'loss_attn_text')
            loss += self.args.attn_mult * loss_attn_text
            self.loss_attn_text_sum += loss_attn_text.item()

        # image mse loss
        if self.args.mse_mult:
            loss_mse_text = nn.MSELoss()(fmri_norm_embedding, clip_norm_embedding)
            utils.check_nan(loss_mse_text, "loss_mse_text")
            loss += self.args.mse_mult * loss_mse_text
            self.loss_mse_text_sum += loss_mse_text.item()

        # text mae loss
        if self.args.mae_mult:
            loss_mae_text = nn.L1Loss()(fmri_norm_embedding, clip_norm_embedding)
            utils.check_nan(loss_mae_text, "loss_mae_text")
            loss += self.args.mae_mult * loss_mae_text
            self.loss_mae_text_sum += loss_mae_text.item()

        # text infonce loss
        if self.args.infonce_mult:
            loss_infonce_text = utils.infonce_loss(fmri_norm_embedding, clip_norm_embedding, self.args.infonce_temp)
            loss += self.args.infonce_mult * loss_infonce_text
            self.loss_infonce_text_sum += loss_infonce_text.item()

        # rec loss
        if self.args.rec_mult:
            utils.check_nan(rec_loss, "rec_loss")
            loss += self.args.rec_mult * rec_loss
            self.loss_rec_sum += rec_loss.item()

        utils.check_nan(loss)
        loss.backward()

        self.optimizer.step()
        self.losses.append(loss.item())
        self.lrs.append(self.optimizer.param_groups[0]['lr'])
        self.lr_scheduler.step()

        self.cos_sims += nn.functional.cosine_similarity(fmri_norm_embedding, clip_norm_embedding).mean().item()

    def eval_epoch(self, epoch):
        print("Evaluating...")
        self.voxel2clip.eval()
        for val_i, data_i in enumerate(self.val_dl):
            self.val_i = val_i
            voxel, coco = data_i
            voxel = torch.mean(voxel, dim = 1).to(self.device).float()

            coco_ids = coco.squeeze().tolist()
            current_prompt_list = [self.prompts_list[coco_id] for coco_id in coco_ids]
            captions = [item['caption'] for sublist in current_prompt_list for item in self.process_sublist(sublist)]

            print(">>> Eopch{} | Eval{} | voxel: {}".format(epoch, val_i, voxel.shape))
            self.eval_step(voxel, captions, epoch)

    def eval_step(self, voxel: torch.tensor = None, captions: list = None, epoch: int = None):
        loss = 0.

        with torch.no_grad():
            clip_embedding = self.clip_extractor.embed_text(captions)
            clip_embedding = clip_embedding.reshape(-1, 5, 77, 768)
            clip_embedding = clip_embedding.mean(dim = 1)

            clip_cls_token = clip_embedding[0]
            clip_patch_tokens = clip_embedding[1 :]
            clip_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, clip_patch_tokens)

            fmri_embedding, rec_loss = self.voxel2clip(voxel)
            fmri_embedding = fmri_embedding.reshape(-1, 77, 768)
            fmri_patch_tokens = fmri_embedding[1 :]
            fmri_attention_map = torch.nn.functional.cosine_similarity(clip_cls_token, fmri_patch_tokens)
            del clip_cls_token, clip_patch_tokens, fmri_patch_tokens

            clip_norm_embedding = nn.functional.normalize(clip_embedding.flatten(1), dim = -1)
            fmri_norm_embedding = nn.functional.normalize(fmri_embedding.flatten(1), dim = -1)

            # image cka loss
            if self.args.cka_mult:
                val_loss_cka_text = utils.cka_loss(clip_embedding, fmri_embedding)
                del clip_embedding, fmri_embedding
                utils.check_nan(val_loss_cka_text, 'val_loss_cka_text')
                loss += self.args.cka_mult * val_loss_cka_text
                self.val_loss_cka_text_sum += val_loss_cka_text.item()

            # image attention map loss
            if self.args.attn_mult:
                val_loss_attn_text = nn.MSELoss()(clip_attention_map, fmri_attention_map)
                utils.check_nan(val_loss_attn_text, 'loss_attn_text')
                loss += self.args.attn_mult * val_loss_attn_text
                self.val_loss_attn_text_sum += val_loss_attn_text.item()

            # image mse loss
            if self.args.mse_mult:
                val_loss_mse_text = nn.MSELoss()(fmri_norm_embedding, clip_norm_embedding)
                utils.check_nan(val_loss_mse_text, "val_loss_mse_text")
                loss += self.args.mse_mult * val_loss_mse_text
                self.val_loss_mse_text_sum += val_loss_mse_text.item()

            # text mae loss
            if self.args.mae_mult:
                val_loss_mae_text = nn.L1Loss()(fmri_norm_embedding, clip_norm_embedding)
                utils.check_nan(val_loss_mae_text, "val_loss_mae_text")
                loss += self.args.mae_mult * val_loss_mae_text
                self.val_loss_mae_text_sum += val_loss_mae_text.item()

            # text infonce loss
            if self.args.infonce_mult:
                val_loss_infonce_text = utils.infonce_loss(
                    fmri_norm_embedding, clip_norm_embedding, self.args.infonce_temp
                )
                loss += self.args.infonce_mult * val_loss_infonce_text
                self.val_loss_infonce_text_sum += val_loss_infonce_text.item()

            # rec loss
            if self.args.rec_mult:
                utils.check_nan(rec_loss, "rec_loss")
                loss += self.args.rec_mult * rec_loss
                self.val_loss_rec_sum += rec_loss.item()

            utils.check_nan(loss)

            self.val_losses.append(loss.item())
            self.val_cos_sims += nn.functional.cosine_similarity(fmri_norm_embedding, clip_norm_embedding).mean().item()

    def log_train(self):
        self.logs = {
            "train/loss": np.mean(self.losses[-(self.train_i + 1):]),
            "train/lr": self.lrs[-1],
            "train/num_steps": len(self.losses),
            "train/cosine_sim_text": self.cos_sims / (self.train_i + 1),
            "train/loss_attn_text": self.loss_attn_text_sum / (self.train_i + 1),
            "train/loss_cka_text": self.loss_cka_text_sum / (self.train_i + 1),
            "train/loss_mse_text": self.loss_mse_text_sum / (self.train_i + 1),
            "train/loss_mae_iamge": self.loss_mae_text_sum / (self.train_i + 1),
            "train/loss_infonce_text": self.loss_infonce_text_sum / (self.train_i + 1),
            "train/loss_rec": self.loss_rec_sum / (self.train_i + 1),
        }
        print(f"train/loss: {np.mean(self.losses[-(self.train_i + 1):])}")
        print(f"train/loss_attn_text: {self.loss_attn_text_sum / (self.train_i + 1)}")
        print(f"train/loss_cka_text: {self.loss_cka_text_sum / (self.train_i + 1)}")
        print(f"train/loss_mse_text: {self.loss_mse_text_sum / (self.train_i + 1)}")
        print(f"train/loss_mae_iamge: {self.loss_mae_text_sum / (self.train_i + 1)}")
        print(f"train/loss_infonce_text: {self.loss_infonce_text_sum / (self.train_i + 1)}")
        print(f"train/loss_rec: {self.loss_rec_sum / (self.train_i + 1)}")
        print(f"train/cosine_sim_text: {self.cos_sims / (self.train_i + 1)}")

    def log_val(self):
        self.logs.update(
            {
                "val/loss": np.mean(self.val_losses[-(self.val_i + 1):]),
                "val/num_steps": len(self.val_losses),
                "val/cosine_sim_text": self.val_cos_sims / (self.val_i + 1),
                "val/loss_attn_text": self.val_loss_attn_text_sum / (self.val_i + 1),
                "val/loss_cka_text": self.val_loss_cka_text_sum / (self.val_i + 1),
                "val/loss_mse_text": self.val_loss_mse_text_sum / (self.val_i + 1),
                "val/loss_mae_iamge": self.val_loss_mae_text_sum / (self.val_i + 1),
                "val/loss_infonce_text": self.val_loss_infonce_text_sum / (self.val_i + 1),
                "val/loss_rec": self.val_loss_rec_sum / (self.val_i + 1),
            }
        )
        print(f"val/loss: {np.mean(self.val_losses[-(self.val_i + 1):])}")
        print(f"val/loss_attn_text: {self.val_loss_attn_text_sum / (self.val_i + 1)}")
        print(f"val/loss_cka_text: {self.val_loss_cka_text_sum / (self.val_i + 1)}")
        print(f"val/loss_mse_text: {self.val_loss_mse_text_sum / (self.val_i + 1)}")
        print(f"val/loss_mae_iamge: {self.val_loss_mae_text_sum / (self.val_i + 1)}")
        print(f"val/loss_infonce_text: {self.val_loss_infonce_text_sum / (self.val_i + 1)}")
        print(f"val/loss_rec: {self.val_loss_rec_sum / (self.val_i + 1)}")
        print(f"val/cosine_sim_text: {self.val_cos_sims / (self.val_i + 1)}")
