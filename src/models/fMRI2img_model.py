import math

import torch
import torch.nn as nn


class Adapter_Layer(nn.Module):
    def __init__(
        self,
        in_dim: int = None,
        adapter_hidden_states_dim: int = None,
        out_dim: int = None,
        adapter_dropout: float = 0.0,
        init_option = "lora",
    ):
        super().__init__()
        # model parameters
        self.in_dim = in_dim
        self.adapter_hidden_states_dim = adapter_hidden_states_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        self.adapter_dropout = adapter_dropout

        # model layers
        self.encoder = nn.Linear(self.in_dim, self.adapter_hidden_states_dim)
        self.relu = nn.ReLU()
        self.decoder = nn.Linear(self.adapter_hidden_states_dim, self.out_dim)

        if init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.encoder.weight, a = math.sqrt(5))
                nn.init.zeros_(self.decoder.weight)
                nn.init.zeros_(self.encoder.bias)
                nn.init.zeros_(self.decoder.bias)

    def forward(self, x):
        residual = x

        x = self.encoder(x)
        x = self.relu(x)
        x = nn.functional.dropout(x, p = self.adapter_dropout, training = self.training)
        x = self.decoder(x)

        output = x + residual

        return output


class ResMLP(nn.Module):
    def __init__(self, model_hidden_states_dim: int = None, num_blocks: int = None, dropout: float = None, ):
        super().__init__()
        self.n_blocks = num_blocks
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(model_hidden_states_dim, model_hidden_states_dim), nn.LayerNorm(model_hidden_states_dim),
                    nn.GELU(), nn.Dropout(dropout),
                ) for _ in range(num_blocks)
            ]
        )

    def forward(self, x):
        residual = x
        for res_block in range(self.n_blocks):
            x = self.mlp[res_block](x)
            x += residual
            residual = x
        return x


class Brain_image(nn.Module):
    def __init__(
        self,
        in_dim: int = None,
        in_dim_wo_lowlevel: int = None,
        out_dim_image: int = None,
        adapter_hidden_states_dim: int = None,
        model_hidden_states_dim: int = None,
        num_mlp_blocks: int = None,
        adapter_dropout: float = None,
        embedder_dropout: float = None,
        mlp_dropout: float = None,
    ):
        super().__init__()

        self.embedder = nn.Sequential(
            Adapter_Layer(
                in_dim = in_dim,
                adapter_hidden_states_dim = adapter_hidden_states_dim,
                adapter_dropout = adapter_dropout,
            ), nn.Linear(in_dim, model_hidden_states_dim), nn.LayerNorm(model_hidden_states_dim), nn.GELU(),
            nn.Dropout(embedder_dropout),
        )
        self.builder = nn.Sequential(
            nn.Linear(model_hidden_states_dim, in_dim), nn.LayerNorm(in_dim), nn.GELU(),
            Adapter_Layer(
                in_dim = in_dim,
                adapter_hidden_states_dim = adapter_hidden_states_dim,
                adapter_dropout = adapter_dropout,
            ),
        )
        self.translator = ResMLP(model_hidden_states_dim, num_mlp_blocks, mlp_dropout)
        self.head_image = nn.Linear(model_hidden_states_dim, out_dim_image)

        self.embedder_wo_level = nn.Sequential(
            Adapter_Layer(
                in_dim = in_dim_wo_lowlevel,
                adapter_hidden_states_dim = adapter_hidden_states_dim,
                adapter_dropout = adapter_dropout,
            ), nn.Linear(in_dim_wo_lowlevel, model_hidden_states_dim), nn.LayerNorm(model_hidden_states_dim), nn.GELU(),
            nn.Dropout(embedder_dropout),
        )
        self.builder_wo_lowlevel = nn.Sequential(
            nn.Linear(model_hidden_states_dim, in_dim_wo_lowlevel), nn.LayerNorm(in_dim_wo_lowlevel), nn.GELU(),
            Adapter_Layer(
                in_dim = in_dim_wo_lowlevel,
                adapter_hidden_states_dim = adapter_hidden_states_dim,
                adapter_dropout = adapter_dropout,
            ),
        )

        self.rec_loss = nn.MSELoss()
        self.cyc_loss = nn.MSELoss()

    def forward(self, x, x_wo_lowlevel):
        output = self.embedder(x)
        output_wo_lowlevel = self.embedder_wo_level(x_wo_lowlevel)

        x_rec = self.builder(output)
        x_rec_wo_lowlevel = self.builder_wo_lowlevel(output_wo_lowlevel)

        x_rec_hat = self.builder(output_wo_lowlevel)
        x_rec_wo_lowlevel_hat = self.builder_wo_lowlevel(output)

        rec_loss = self.rec_loss(x, x_rec)
        rec_loss_wo_lowlevel = self.rec_loss(x_wo_lowlevel, x_rec_wo_lowlevel)

        cyc_loss = self.cyc_loss(x, x_rec_hat)
        cyc_loss_wo_lowlevel = self.cyc_loss(x_wo_lowlevel, x_rec_wo_lowlevel_hat)

        del x, x_wo_lowlevel, x_rec, x_rec_hat, x_rec_wo_lowlevel, x_rec_wo_lowlevel_hat

        output = self.translator(output)
        output = self.head_image(output)

        output_wo_lowlevel = self.translator(output_wo_lowlevel)
        output_wo_lowlevel = self.head_image(output_wo_lowlevel)

        return output, output_wo_lowlevel, rec_loss, rec_loss_wo_lowlevel, cyc_loss, cyc_loss_wo_lowlevel


class Brain_text(nn.Module):
    def __init__(
        self,
        in_dim: int = None,
        out_dim_text: int = None,
        adapter_hidden_states_dim: int = None,
        model_hidden_states_dim: int = None,
        num_mlp_blocks: int = None,
        adapter_dropout: float = None,
        embedder_dropout: float = None,
        mlp_dropout: float = None,
    ):
        super().__init__()

        self.embedder = nn.Sequential(
            Adapter_Layer(
                in_dim = in_dim,
                adapter_hidden_states_dim = adapter_hidden_states_dim,
                adapter_dropout = adapter_dropout,
            ), nn.Linear(in_dim, model_hidden_states_dim), nn.LayerNorm(model_hidden_states_dim), nn.GELU(),
            nn.Dropout(embedder_dropout),
        )
        self.builder = nn.Sequential(
            nn.Linear(model_hidden_states_dim, in_dim), nn.LayerNorm(in_dim), nn.GELU(),
            Adapter_Layer(in_dim, adapter_hidden_states_dim),
        )

        self.translator = ResMLP(model_hidden_states_dim, num_mlp_blocks, mlp_dropout)
        self.head_image = nn.Linear(model_hidden_states_dim, out_dim_text)
        self.rec_loss = nn.MSELoss()

    def forward(self, x):
        output = self.embedder(x)

        x_rec = self.builder(output)
        rec_loss = self.rec_loss(x, x_rec)
        del x_rec, x

        output = self.translator(output)
        output = self.head_image(output)

        return output, rec_loss
