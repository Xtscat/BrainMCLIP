import collections

import numpy as np
import torch
from torchvision.transforms import v2
from transformers import (CLIPTextModelWithProjection, CLIPTokenizer,
                          CLIPVisionModelWithProjection)


class Clipper(torch.nn.Module):
    def __init__(self, model_cache_dir: str = None, use_hook: bool = None, device: str = None):
        super().__init__()
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "openai/clip-vit-large-patch14", cache_dir = model_cache_dir
        ).eval().to(device)
        text_encoder = CLIPTextModelWithProjection.from_pretrained(
            "openai/clip-vit-large-patch14", cache_dir = model_cache_dir
        ).eval().to(device)

        for param in image_encoder.parameters():
            param.requires_grad = False
        for param in text_encoder.parameters():
            param.requires_grad = False

        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_size = (224, 224)

        if use_hook:
            for i in range(self.image_encoder.config.num_hidden_layers):
                self.image_encoder.vision_model.encoder.layers[i].register_forward_hook(self.make_hook(i))

        preprocess = v2.Compose(
            [
                v2.Resize(size = self.clip_size[0], interpolation = v2.InterpolationMode.BILINEAR, antialias = None),
                v2.ToDtype(torch.float32, scale = True),
                v2.CenterCrop(size = self.clip_size),
                v2.Normalize(mean = (0.48145466, 0.4578275, 0.40821073), std = (0.26862954, 0.26130258, 0.27577711))
            ]
        )

        self.preprocess = preprocess
        self.device = device

    def versatile_normalize_embeddings(self, encoder_output):
        embeds = encoder_output.last_hidden_state
        embeds = self.image_encoder.vision_model.post_layernorm(embeds)
        embeds = self.image_encoder.visual_projection(embeds)
        return embeds

    def make_hook(self, name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                for i, out in enumerate(output):
                    self.featuremaps[name] = out
            else:
                self.featuremaps[name] = output

        return hook

    def embed_image_with_hook(self, image):
        self.featuremaps = collections.OrderedDict()
        image = self.preprocess((image).to(self.device))
        clip_emb = self.image_encoder(image)
        featuremaps = [self.featuremaps[k] for k in range(self.image_encoder.config.num_hidden_layers)]

        for idx, image_layer_feature in enumerate(featuremaps):
            image_layer_feature = self.image_encoder.vision_model.post_layernorm(image_layer_feature)
            image_layer_feature = self.image_encoder.visual_projection(image_layer_feature)
            image_layer_feature = image_layer_feature / torch.norm(
                image_layer_feature[:, 0], dim = -1
            ).reshape(-1, 1, 1)

            featuremaps[idx] = image_layer_feature

        return featuremaps

    def embed_image(self, image):
        clip_emb = self.preprocess((image).to(self.device))
        clip_emb = self.image_encoder(clip_emb)
        clip_emb = self.versatile_normalize_embeddings(clip_emb)
        clip_emb = clip_emb / torch.norm(clip_emb[:, 0], dim = -1).reshape(-1, 1, 1)
        return clip_emb

    def embed_text(self, prompt):
        def normalize_embeddings(encoder_output):
            embeds = self.text_encoder.text_projection(encoder_output.last_hidden_state)
            embeds_pooled = encoder_output.text_embeds
            embeds = embeds / torch.norm(embeds_pooled.unsqueeze(1), dim = -1, keepdim = True)
            return embeds

        text_inputs = self.tokenizer(
            prompt,
            padding = "max_length",
            max_length = self.tokenizer.model_max_length,
            truncation = True,
            return_tensors = "pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_embeds = self.text_encoder(text_input_ids.to(self.device))

        prompt_embeds = normalize_embeddings(prompt_embeds)

        return prompt_embeds
