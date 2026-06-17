import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from diffusers import (UniPCMultistepScheduler,
                       VersatileDiffusionDualGuidedPipeline)
from diffusers.models import DualTransformer2DModel

from utils import batchwise_cosine_similarity, decode_latents, torch_to_Image


def VD_pipe(cache_dir, mix_ratio, device):
    vd_pipe = VersatileDiffusionDualGuidedPipeline.from_pretrained(
        "shi-labs/versatile-diffusion", cache_dir = cache_dir
    )

    vd_pipe.image_unet.eval().to(device)
    vd_pipe.vae.eval().to(device)
    vd_pipe.image_unet.requires_grad_(False)
    vd_pipe.vae.requires_grad_(False)

    vd_pipe.scheduler = UniPCMultistepScheduler.from_pretrained(
        "shi-labs/versatile-diffusion", cache_dir = cache_dir, subfolder = "scheduler"
    )

    # Set weighting of Dual-Guidance
    # text_image_ratio=0.5 means equally weight text and image, 0 means use only image
    for name, module in vd_pipe.image_unet.named_modules():
        if isinstance(module, DualTransformer2DModel):
            module.mix_ratio = mix_ratio
            for i, type in enumerate(("text", "image")):
                if type == "text":
                    module.condition_lengths[i] = 77
                    module.transformer_index_for_condition[i] = 1  # use the second (text) transformer
                else:
                    module.condition_lengths[i] = 257
                    module.transformer_index_for_condition[i] = 0  # use the first (image) transformer

    return vd_pipe


def reconstruction(
    image,
    voxel,
    voxel_wo_lowlevel,
    voxel2clip_text,
    voxel2clip_image,
    clip_extractor,
    unet,
    vae,
    noise_scheduler,
    num_inference_steps = 50,
    recons_per_sample = 1,
    guidance_scale = 7.5,
    seed = 42,
    plotting = True,
    verbose = True,
    n_samples_save = 1,
    device = None,
):
    assert n_samples_save == 1, "n_samples_save must = 1. Function must be called one image at a time"
    assert recons_per_sample > 0, "recons_per_sample must > 0"

    brain_recons = None

    voxel = voxel[: n_samples_save]
    voxel_wo_lowlevel = voxel_wo_lowlevel[: n_samples_save]
    image = image[: n_samples_save]

    B = voxel.shape[0]

    clip_extractor.to(device)
    unet.to(device)
    vae.to(device)

    if unet is not None:
        do_classifier_free_guidance = guidance_scale > 1.0
        vae_scale_factor = 2**(len(vae.config.block_out_channels) - 1)
        height = unet.config.sample_size * vae_scale_factor
        width = unet.config.sample_size * vae_scale_factor
    generator = torch.Generator(device = device)
    generator.manual_seed(seed)

    if voxel2clip_text and voxel2clip_image is not None:
        fmri_text, _ = voxel2clip_text(voxel_wo_lowlevel)
        fmri_text = fmri_text.reshape(B, 77, 768)

        fmri_image, fmri_image_wo_lowlevel, _, _ = voxel2clip_image(voxel, voxel_wo_lowlevel)
        fmri_image = fmri_image.reshape(B, 257, 768)
        fmri_image_wo_lowlevel = fmri_image_wo_lowlevel.reshape(B, 257, 768)
        fmri_image = torch.mean(torch.stack((fmri_image, fmri_image_wo_lowlevel), dim = 0), dim = 0)

        brain_clip_text_embeddings = fmri_text
        brain_clip_image_embeddings = fmri_image

        brain_clip_image_embeddings = brain_clip_image_embeddings.repeat(recons_per_sample, 1, 1)
        brain_clip_text_embeddings = brain_clip_text_embeddings.repeat(recons_per_sample, 1, 1)

    if recons_per_sample > 0:
        for samp in range(len(brain_clip_text_embeddings)):
            brain_clip_image_embeddings[samp] = brain_clip_image_embeddings[samp] / (
                brain_clip_image_embeddings[samp, 0].norm(dim = -1).reshape(-1, 1, 1) + 1e-6
            )
            brain_clip_text_embeddings[samp] = brain_clip_text_embeddings[samp] / (
                brain_clip_text_embeddings[samp, 0].norm(dim = -1).reshape(-1, 1, 1) + 1e-6
            )
        input_embedding = brain_clip_image_embeddings
        prompt_embeds = brain_clip_text_embeddings

        print("input_embedding", input_embedding.shape)
        print("prompt_embedding", prompt_embeds.shape)

        if do_classifier_free_guidance:
            input_embedding = torch.cat([torch.zeros_like(input_embedding), input_embedding]).to(device).to(unet.dtype)
            prompt_embeds = torch.cat([torch.zeros_like(prompt_embeds), prompt_embeds]).to(device).to(unet.dtype)

        # 3. dual_prompt_embeddings
        input_embedding = torch.cat([prompt_embeds, input_embedding], dim = 1)

        # 4. Prepare timesteps
        noise_scheduler.set_timesteps(num_inference_steps = num_inference_steps, device = device)

        # 5. Prepare latent variables
        timesteps = noise_scheduler.timesteps
        latents = torch.randn(
            [recons_per_sample, 4, 64, 64], device = device, generator = generator, dtype = input_embedding.dtype
        )
        latents = latents * noise_scheduler.init_noise_sigma

        # 7. Denoising loop
        for i, t in enumerate(timesteps):
            # expand the latents if we are doing classifier free guidance
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            latent_model_input = noise_scheduler.scale_model_input(latent_model_input, t)
            if verbose:
                print(
                    "timesteps: {}, latent_model_input: {}, input_embedding: {}".format(
                        i, latent_model_input.shape, input_embedding.shape
                    )
                )
            noise_pred = unet(latent_model_input, t, encoder_hidden_states = input_embedding).sample

            # perform guidance
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text-noise_pred_uncond)

            # compute the previous noisy sample x_t -> x_t-1
            latents = noise_scheduler.step(noise_pred, t, latents).prev_sample

        recons = decode_latents(latents.to(device), vae.to(device)).detach().cpu()

        brain_recons = recons.unsqueeze(0)

    print("brain_recons", brain_recons.shape, brain_recons.dtype)

    # pick best reconstruction out of several
    best_picks = np.zeros(n_samples_save).astype(np.int16)

    clip_image_target = clip_extractor.embed_image(image)
    clip_image_target_norm = nn.functional.normalize(clip_image_target.flatten(1), dim = -1)
    sims = []
    for im in range(recons_per_sample):
        # compute cosine sims
        currecon = clip_extractor.embed_image(brain_recons[0, [im]].float()).to(clip_image_target_norm.device
                                                                                ).to(clip_image_target_norm.dtype)
        currecon = nn.functional.normalize(currecon.view(len(currecon), -1), dim = -1)
        cursim = batchwise_cosine_similarity(clip_image_target_norm, currecon)
        sims.append(cursim.item())
    best_picks[0] = int(np.nanargmax(sims))

    print(sims)
    print(best_picks)

    num_xaxis_subplots = 1 + recons_per_sample
    if plotting:
        fig, ax = plt.subplots(
            n_samples_save,
            num_xaxis_subplots,
            figsize = (num_xaxis_subplots * 5, 6 * n_samples_save),
            facecolor = (1, 1, 1)
        )
    else:
        fig = None
        recon_img = None

    im = 0
    if plotting:
        ax[0].set_title(f"Original Image")
        ax[0].imshow(torch_to_Image(image[im]))

    for ii, i in enumerate(range(num_xaxis_subplots - recons_per_sample, num_xaxis_subplots)):
        recon = brain_recons[im][ii]
        if plotting:
            if ii == best_picks[im]:
                ax[i].set_title(f"Reconstruction", fontweight = 'bold')
                recon_img = recon
            else:
                ax[i].set_title(f"Recon {ii+1} from brain")
            ax[i].imshow(torch_to_Image(recon))
    if plotting:
        for i in range(num_xaxis_subplots):
            ax[i].axis('off')

    return fig, brain_recons, best_picks, recon_img
