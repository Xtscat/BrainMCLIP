import os
import random

import numpy as np
import torch
from info_nce import InfoNCE
from torchvision import transforms


def seed_everything(seed = 0, cudnn_deterministic = True):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model, model_name):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('{}:\nparam counts:\n{:,} total\n{:,} trainable'.format(model_name, total, trainable))


def compute_rdm(x):
    x_square = torch.sum(x**2, dim = 1, keepdim = True)
    d = x_square + x_square.t() - 2 * torch.mm(x, x.t())
    d = torch.clamp(d, min = 1e-6)
    rdm = torch.sqrt(d)
    return rdm


def pearson_correlation(x, y):
    vx = x - torch.mean(x)
    vy = y - torch.mean(y)
    cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx**2)) * torch.sqrt(torch.sum(vy**2)))
    return cost


def rdm_correlation_loss(rdm1, rdm2):
    indices = torch.triu_indices(rdm1.size(0), rdm1.size(1), offset = 1)
    rdm1_triu = rdm1[indices[0], indices[1]]
    rdm2_triu = rdm2[indices[0], indices[1]]

    corr = pearson_correlation(rdm1_triu, rdm2_triu)
    loss = 1 - corr
    return loss


def compute_gram_matrix(tensor):
    tensor = tensor.permute(0, 2, 1)
    gram_matrix = torch.bmm(tensor, tensor.transpose(1, 2))
    return gram_matrix


def compute_cka(gram_a, gram_b):
    def center_gram_matrix(gram):
        # batch_size = gram.size(0)
        # n = gram.size(1)
        mean = gram.mean(dim = 1, keepdim = True)
        gram_centered = gram - mean - mean.transpose(1, 2) + mean.mean(dim = [1, 2], keepdim = True)
        return gram_centered

    gram_a_centered = center_gram_matrix(gram_a)
    gram_b_centered = center_gram_matrix(gram_b)

    cka_numerator = (gram_a_centered * gram_b_centered).sum(dim = [1, 2])
    cka_denominator = (gram_a_centered**2).sum(dim = [1, 2]) * (gram_b_centered**2).sum(dim = [1, 2])

    cka = cka_numerator / (torch.sqrt(cka_denominator) + 1e-8)
    return cka.mean()


def cka_loss(tensor_a, tensor_b):
    gram_a = compute_gram_matrix(tensor_a)
    gram_b = compute_gram_matrix(tensor_b)

    cka_a = compute_cka(gram_a, gram_a)
    cka_b = compute_cka(gram_b, gram_b)
    cka_ab = compute_cka(gram_a, gram_b)

    mse_loss = torch.nn.functional.mse_loss(cka_ab, (cka_a+cka_b) / 2)
    return mse_loss


def infonce_loss(preds, targs, temp = 0.07):
    batch_size, embedding_size = preds.shape
    info_nce = InfoNCE(temperature = temp)
    negative_keys = targs[torch.randperm(batch_size)]
    loss = info_nce(query = preds, positive_key = targs, negative_keys = negative_keys)
    return loss


def check_nan(loss, message = "loss"):
    if loss.isnan().any():
        raise ValueError(f'NaN loss in {message}')
    if loss.isinf().any():
        raise ValueError(f'inf loss in {message}')


def batchwise_cosine_similarity(Z, B):
    # https://www.h4pz.co/blog/2021/4/2/batch-cosine-similarity-in-pytorch-or-numpy-jax-cupy-etc
    B = B.T
    Z_norm = torch.linalg.norm(Z, dim = 1, keepdim = True)  # Size (n, 1).
    B_norm = torch.linalg.norm(B, dim = 0, keepdim = True)  # Size (1, b).
    cosine_similarity = ((Z@B) / (Z_norm@B_norm)).T
    return cosine_similarity


def decode_latents(latents, vae):
    latents = 1 / 0.18215 * latents
    image = vae.decode(latents).sample
    image = (image/2 + 0.5).clamp(0, 1)
    return image


def torch_to_Image(x):
    if x.ndim == 4:
        x = x[0]
    return transforms.ToPILImage()(x)
