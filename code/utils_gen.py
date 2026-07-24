import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool
from torch.utils.data import Dataset
from torch_geometric.data import Data, Dataset
import torch.nn.init as init
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import GATv2Conv, GCNConv, global_mean_pool, global_add_pool,global_max_pool,BatchNorm
from torch.nn import LayerNorm
from taming.modules.vqvae.quantize import VectorQuantizer2 as VQ2

import numpy as np
# class GNNEncoder(nn.Module):
#     def __init__(self, input_dim, hidden_dim=128, output_dim=128):
#         super().__init__()
#         self.conv1 = GATConv(input_dim, hidden_dim)
#         self.conv2 = GATConv(hidden_dim, hidden_dim)
#         self.fc = nn.Linear(hidden_dim, output_dim)

#     def forward(self, x, edge_index, batch):
#         x = self.conv1(x, edge_index)
#         x = torch.relu(x)
#         x = self.conv2(x, edge_index)
#         x = global_mean_pool(x, batch)  # [batch_size, hidden_dim]
#         z = self.fc(x)
#         return z  # [batch_size, output_dim]

class Generator(nn.Module):
    def __init__(self, cond_dim, img_shape=(1, 64, 64)):
        super().__init__()
        self.img_shape = img_shape
        self.model = nn.Sequential(
            nn.Linear(cond_dim, 512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.ReLU(True),
            nn.Linear(1024, int(torch.prod(torch.tensor(img_shape)))),
            nn.Tanh()
        )

    def forward(self, cond_vector):
        x = self.model(cond_vector)
        return x.view(cond_vector.size(0), *self.img_shape)

class Discriminator(nn.Module):
    def __init__(self, image_size=64):
        super().__init__()
        
        # Calculate the final feature map size after convolutions
        # Each Conv2d with stride=2 reduces dimension by factor of 2
        # Starting with image_size=64, after 3 stride-2 convs: 64 -> 32 -> 16 -> 8
        final_size = image_size // 8  # After 3 stride-2 convolutions
        
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),  # [B, 64, 32, 32]
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),  # [B, 128, 16, 16]
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),  # [B, 256, 8, 8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(256 * final_size * final_size, 1),  # Corrected dimensions
            nn.Sigmoid()
        )

    def forward(self, img):  # img: [B, 1, 64, 64]
        return self.net(img)

class MultiTaskDiscriminator(nn.Module):
    def __init__(self, image_size=64):
        super().__init__()
        
        # Image encoder
        self.image_encoder = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),  # [B, 64, 32, 32]
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),  # [B, 128, 16, 16]
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),  # [B, 256, 8, 8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1),  # [B, 512, 4, 4]
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Flatten()
        )
        
        # Authenticity classifier
        img_feature_dim = 512 * (image_size // 16) * (image_size // 16)
        self.authenticity_classifier = nn.Sequential(
            nn.Linear(img_feature_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 1)
        )
        
        # Location regression
        self.location_regressor = nn.Sequential(
            nn.Linear(img_feature_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 2),
            nn.Sigmoid()  # Normalize to [0, 1]
        )

    def forward(self, img):
        # Extract image features
        features = self.image_encoder(img)
        
        # Determine authenticity (real/fake)
        authenticity = self.authenticity_classifier(features)        
        return authenticity


class CustomGraphImageDataset(Dataset):
    def __init__(self, node_features, edge_index, target, image_list):
        super().__init__()
        self.target = target
        self.image_list = image_list  # list of [1, H, W] tensors
        self.node_features = torch.tensor(np.array(node_features), dtype=torch.float)
        self.edge_index = [
            torch.tensor(list(zip(*e)), dtype=torch.long) if isinstance(e, list) else torch.tensor(e.T, dtype=torch.long) 
            for e in edge_index
        ]

    def len(self):
        return len(self.node_features)

    def get(self, idx):
        x = self.node_features[idx]
        edge_index = self.edge_index[idx]
        y = self.target[idx]
        image = self.image_list[idx]  # shape: [1, 64, 64] or [C, H, W]

        data = Data(x=x, edge_index=edge_index, y=y)
        data.num_nodes = len(x)

        # Attach the image to the Data object as an attribute
        data.image = image  # accessible during training as `data.image`
        return data

class TwoLayerGAT(torch.nn.Module):
    def __init__(self, num_features, hidden_channels, num_classes, num_heads=8,dropout=0.1, negative_slope=0.01):
        """
        Modified Graph Attention Network architecture.

        Args:
        - num_features: Number of input node features.
        - hidden_channels: Number of hidden channels.
        - num_classes: Number of output classes.
        - num_heads: Number of attention heads.
        """
        super().__init__()
        self.negative_slope = negative_slope
        self.dropout = dropout
        # First GAT layer
        self.gat1 = GATv2Conv(hidden_channels, hidden_channels, heads=num_heads, concat=True,edge_dim=1)
        # Second GAT layer
        self.gat2 = GATv2Conv(hidden_channels * num_heads, hidden_channels, heads=num_heads, concat=True,edge_dim=1)
        
        # Add an MLP for final output with a 2D output
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels*num_heads, hidden_channels),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_channels, hidden_channels//2),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_channels//2, num_classes))  # Final output layer

        self.linear = nn.Linear(num_features, hidden_channels)
        self.linear2 = nn.Linear(num_features, hidden_channels * num_heads)  # Match GAT layer input
        self.initialize_weights()
    
    def initialize_weights(self):
        """Initialize weights for all layers."""
        for name, param in self.named_parameters():
            if param.requires_grad:
                if len(param.shape) >= 2:
                    if 'weight' in name:
                        torch.nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        torch.nn.init.zeros_(param)
    
    def forward(self, x, edge_index, batch):
        # First GAT layer with ReLU and normalization
        x = self.linear(x)
        x = F.tanh(x)
        x = self.gat1(x, edge_index)
        x = F.tanh(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        # # Second GAT layer
        x = self.gat2(x, edge_index)
        x = F.tanh(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        # Pooling layer to aggregate node features per graph
        x = global_max_pool(x, batch)  # Using add pooling to try a different aggregation
        # # Pass through the MLP for final output
        # location = self.mlp(image_feature)
        # image_like = torch.relu(self.linear(x))         # Linear layer: 1024 → 1×32×32 = 1024
        batch_size = batch.shape[0]
        image_like = x.reshape(batch, 256,2,2)

        return image_like


class GNNToImage(nn.Module):
    def __init__(self, node_dim,hidden_dim, image_size, num_heads=8,num_classes=2):
        super(GNNToImage, self).__init__()
        self.linear = nn.Linear(node_dim, hidden_dim)
        self.gnn1 = GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, concat=True,edge_dim=1)
        self.gnn2 = GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=num_heads, concat=True,edge_dim=1)        
        # Add an MLP for final output with a 2D output
        self.location_predictor = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim*num_heads, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, hidden_dim//2),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim//2, num_classes))  # Final output layer

        self.pool = global_mean_pool
        self.pool2 = global_max_pool
        # Image generation branch
        self.image_generator = nn.Sequential(
            nn.Linear(hidden_dim*num_heads, 256 * (image_size // 16) * (image_size // 16)),
            nn.BatchNorm1d(256 * (image_size // 16) * (image_size // 16)),
            nn.LeakyReLU(0.2)
        )
        
        self.conv_decoder = nn.Sequential(
            # (B, 256, image_size//16, image_size//16)
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # (B, 128, image_size//8, image_size//8)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # (B, 64, image_size//4, image_size//4)
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # (B, 32, image_size//2, image_size//2)
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(32, 1, 4, 2, 1),     # (B, 1, image_size, image_size)
            nn.Tanh()  # Normalize output to [-1, 1]
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim*num_heads, 1024),
            nn.ReLU(),
            nn.Linear(1024, image_size * image_size),
            nn.Tanh()  # output range [-1, 1]
        )

        self.image_size = image_size
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights for all layers."""
        for name, param in self.named_parameters():
            if param.requires_grad:
                if len(param.shape) >= 2:
                    if 'weight' in name:
                        torch.nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        torch.nn.init.zeros_(param)

    def forward(self, x, edge_index, batch):
        x = self.linear(x)
        x = F.tanh(x)
        x = self.gnn1(x, edge_index)
        x = F.tanh(x)
        x = self.gnn2(x, edge_index)
        x = F.tanh(x)
        shared_features = self.pool2(x, batch)  # [B, hidden_dim]
        img_features = self.decoder(shared_features)      # [B, H*W]
        image_output = img_features.view(-1, 1, self.image_size, self.image_size)  # [B, 1, H, W]
        # print(image_output.shape)
        # Generate image
        # img_features = self.image_generator(shared_features)
        # batch_size = img_features.size(0)
        # # print(batch_size)
        # spatial_size = int((img_features.size(1) // 256) ** 0.5)
        # img_features = img_features.reshape(batch_size, 256, spatial_size, spatial_size)
        # image_output = self.conv_decoder(img_features)

        location_output = self.location_predictor(shared_features)

        return image_output,location_output


class VQVAE2Model(nn.Module):
    def __init__(self, hidden_dim=128, embedding_dim=64, num_embeddings=512):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, hidden_dim, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),  # 64x64
            nn.ReLU(),
            nn.Conv2d(hidden_dim, embedding_dim, 1)
        )
        # Vector Quantizer
        self.vq_layer = VQ2(n_e=num_embeddings, e_dim=embedding_dim, beta=0.25)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embedding_dim, hidden_dim, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),  # 256x256
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, 1),
            nn.Tanh()
        )

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, vq_loss, _ = self.vq_layer(z_e)
        x_recon = self.decoder(z_q)
        return x_recon, vq_loss

class GATToVQVAEReshaper(nn.Module):
    """Module to reshape GAT output (batch, 1024) to VQ-VAE compatible format"""
    def __init__(self, gat_output_dim=1024, target_height=64, target_width=64, target_channels=256):
        super(GATToVQVAEReshaper, self).__init__()
        
        self.target_height = target_height
        self.target_width = target_width
        self.target_channels = target_channels
        self.target_size = target_height * target_width * target_channels
        
        # Linear layer to map GAT output to target size
        self.linear_projection = nn.Linear(gat_output_dim, self.target_size)
        
        # Optional: Additional processing layers
        self.processing_layers = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.target_size, self.target_size),
            nn.ReLU()
        )

    def forward(self, gat_output):
        # gat_output shape: (batch_size, 1024)
        batch_size = gat_output.size(0)
        
        # Project to target size
        x = self.linear_projection(gat_output)  # (batch_size, target_size)
        
        # Optional processing
        x = self.processing_layers(x)
        
        # Reshape to (batch_size, channels, height, width)
        x = x.view(batch_size, self.target_channels, self.target_height, self.target_width)
        
        return x
