

from torch_geometric.data import Data, Dataset
import torch
import torch.nn.init as init
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import pickle
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import GATv2Conv, GCNConv, global_mean_pool, global_add_pool,global_max_pool,BatchNorm
from torch.nn import LayerNorm
from sklearn.preprocessing import Normalizer,MinMaxScaler
import math
import matplotlib.pyplot as plt


class CustomGraphDataset(Dataset):
    def __init__(self, node_features, edge_index, target):
        super(CustomGraphDataset, self).__init__()
        # self.node_features = node_features
        # self.edge_index = edge_index
        self.target = target
        self.node_features = torch.tensor(np.array(node_features), dtype=torch.float)
        self.edge_index = [
            torch.tensor(list(zip(*e)), dtype=torch.long) if isinstance(e, list) else torch.tensor(e.T, dtype=torch.long) 
            for e in edge_index
        ]

    def len(self):
        return len(self.node_features)  # Number of graphs in the dataset

    def get(self, idx):
        # Create a Data object for each graph
        x = self.node_features[idx]        # Node features, shape: [num_nodes, num_features]
        edge_index = self.edge_index[idx]  # Edge index, shape: [2, num_edges]
        y = self.target[idx]               # Target for this graph
        data = Data(x=x, edge_index=edge_index, y=y)
        data.num_nodes = len(x)  # Number of nodes in the graph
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
        self.batchnorm = BatchNorm(32)
        # Second GAT layer
        self.gat2 = GATv2Conv(hidden_channels * num_heads, hidden_channels, heads=num_heads, concat=True,edge_dim=1)
        # Layer normalization to stabilize gradients
        # self.norm1 = LayerNorm(hidden_channels * num_heads)
        self.norm2 = LayerNorm(hidden_channels * num_heads)
        # self.norm3 = LayerNorm(hidden_channels * num_heads//4)
        self.norm4 = LayerNorm(hidden_channels)
        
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
        # x = global_mean_pool(x, batch)  # Using add pooling to try a different aggregation

        # Pass through the MLP for final output
        x = self.mlp(x)
        x = F.tanh(x)
        return x


class GraphAttentionNetwork(torch.nn.Module):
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
        # self.gat1 = GATv2Conv(32, hidden_channels, heads=num_heads, concat=True,edge_dim=1)

        # self.gat1 = GATv2Conv(num_features, hidden_channels, heads=num_heads, concat=True,edge_dim=1)
        self.batchnorm = BatchNorm(32)
        # Second GAT layer
        self.gat2 = GATv2Conv(hidden_channels * num_heads, hidden_channels, heads=num_heads//2, concat=True,edge_dim=1)
        self.gat3 = GATv2Conv(hidden_channels*num_heads//2, hidden_channels, heads=num_heads//4, concat=True,edge_dim=1)
        self.gat4 = GATv2Conv(hidden_channels*num_heads//4, hidden_channels, heads=num_heads//8, concat=False,edge_dim=1)
        # Add GCN layers with lower dropout
        self.conv1 = GCNConv(hidden_channels, hidden_channels* 4)
        self.conv2 = GCNConv(hidden_channels * 4, hidden_channels)
        
        # Layer normalization to stabilize gradients
        self.norm1 = LayerNorm(hidden_channels * num_heads)
        self.norm2 = LayerNorm(hidden_channels * num_heads//2)
        self.norm3 = LayerNorm(hidden_channels * num_heads//4)
        self.norm4 = LayerNorm(hidden_channels)
        
        # Add an MLP for final output with a 2D output
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels//2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels//2, hidden_channels//4),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels//4, num_classes)  # Final output layer
        )
        # self.linear = nn.Linear(num_features, 32)
        self.linear = nn.Linear(num_features, hidden_channels)
        self.linear2 = nn.Linear(num_features, hidden_channels * num_heads)  # Match GAT layer input
        self.initialize_weights()
    
    def initialize_weights(self):
    #     """Initialize weights for all layers."""
    #     for name, param in self.named_parameters():
    #         if param.requires_grad:
    #             if len(param.shape) >= 2:
    #                 if 'weight' in name:
    #                     torch.nn.init.xavier_uniform_(param)
    #                 elif 'bias' in name:
    #                     torch.nn.init.zeros_(param)
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
                
            if len(param.shape) >= 2:
                if 'attention' in name and 'weight' in name:
                    # GAT attention weights - scaled xavier uniform
                    gain = torch.nn.init.calculate_gain('relu')
                    torch.nn.init.xavier_uniform_(param, gain=gain)
                elif 'weight' in name:
                    # MLP weights - xavier uniform
                    torch.nn.init.xavier_uniform_(param)
            
            # Initialize bias terms
            if 'bias' in name:
                torch.nn.init.zeros_(param)
                
            # For GAT attention vectors (usually shape [heads, out_features])
            if 'att' in name and len(param.shape) == 2:
                # Initialize attention vectors with glorot
                stdv = math.sqrt(6.0 / (param.size(0) + param.size(1)))
                param.data.uniform_(-stdv, stdv)
    
    def reset_parameters(self):
    # """
    # Reset all learnable parameters of the network.
    # Ensures consistent initialization across different folds.
    # """
    # Reset linear layer
        if hasattr(self.linear, 'reset_parameters'):
            self.linear.reset_parameters()
        else:
            torch.nn.init.xavier_uniform_(self.linear.weight)
            if self.linear.bias is not None:
                torch.nn.init.zeros_(self.linear.bias)

        # Reset GAT layers
        for gat_layer in [self.gat1, self.gat2, self.gat3, self.gat4]:
            if hasattr(gat_layer, 'reset_parameters'):
                gat_layer.reset_parameters()
            else:
                # Fallback to manual initialization if no reset_parameters method
                if hasattr(gat_layer, 'lin'):
                    torch.nn.init.xavier_uniform_(gat_layer.lin.weight)
                    if gat_layer.lin.bias is not None:
                        torch.nn.init.zeros_(gat_layer.lin.bias)
                
                # For attention mechanisms
                if hasattr(gat_layer, 'att'):
                    torch.nn.init.xavier_uniform_(gat_layer.att)

        # Reset MLP layers
        if hasattr(self.mlp, 'reset_parameters'):
            self.mlp.reset_parameters()
        else:
            # Manually reset MLP if it's a custom implementation
            for layer in self.mlp:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        torch.nn.init.zeros_(layer.bias)

    def forward(self, x, edge_index, batch):
        # First GAT layer with ReLU and normalization
        x = self.linear(x)
        x = F.relu(x)
        # x = F.dropout(x, p=0.1, training=self.training)

        x = self.gat1(x, edge_index)
        x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # # Second GAT layer
        x = self.gat2(x, edge_index)
        x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat3(x, edge_index)
        x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        # # # # x = F.tanh(x,negative_slope=self.negative_slope)

        # # # Second GCN layer
        x = self.gat4(x, edge_index)
        x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        # Pooling layer to aggregate node features per graph
        x = global_max_pool(x, batch) 
        # x = global_mean_pool(x, batch)  # Using add pooling to try a different aggregation
        # Pass through the MLP for final output
        x = self.mlp(x)
        x = F.tanh(x)
        return x 


class TemporalGNN(torch.nn.Module):
    def __init__(self, input_dim, lstm_hidden_dim=128,hidden_channels=128, num_classes=2, dropout=0.3, num_heads=8):
        super(TemporalGNN, self).__init__()
        # self.negative_slope = negative_slope
        # First GAT layer
        self.dropout = dropout
        self.gat1 = GATv2Conv(32, hidden_channels, heads=num_heads, edge_dim=1,concat=True)
        self.batchnorm = BatchNorm(32)
        # Second GAT layer
        self.gat2 = GATv2Conv(hidden_channels * num_heads, hidden_channels, heads=num_heads//2, concat=True,edge_dim=1)
        self.gat3 = GATv2Conv(hidden_channels*num_heads//2, hidden_channels, heads=num_heads//4, concat=True, edge_dim=1)
        self.gat4 = GATv2Conv(hidden_channels*num_heads//4, hidden_channels, heads=num_heads//8, concat=False, edge_dim=1)
        # Add GCN layers with lower dropout
        self.conv1 = GCNConv(hidden_channels, hidden_channels* 4)
        self.conv2 = GCNConv(hidden_channels * 4, hidden_channels)
        
        # Layer normalization to stabilize gradients
        self.norm1 = LayerNorm(hidden_channels * num_heads)
        self.norm2 = LayerNorm(hidden_channels * num_heads//2)
        self.norm3 = LayerNorm(hidden_channels * num_heads//4)
        self.norm4 = LayerNorm(hidden_channels)
        
        # Add an MLP for final output with a 2D output
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes)  # Final output layer
        )
        # self.linear = nn.Linear(lstm_hidden_dim, 32)
        self.linear = nn.Linear(lstm_hidden_dim*16, 32)
        self.linear2 = nn.Linear(input_dim, hidden_channels * num_heads)  # Match GAT layer input
        self.initialize_weights()
        # LSTM Layer for temporal encoding
        self.lstm = torch.nn.LSTM(40, lstm_hidden_dim, batch_first=True)
    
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
        # print(x.shape)
        x = x.view(-1, 40, 16)  # Convert to (batch, seq_len, feature_dim)
        x = x.permute(2,0,1)  # Shape: (40, 256*120, 16)

        # Pass through LSTM
        x, _ = self.lstm(x)
        # Use the final output state of the LSTM as the node features
        x = x.permute(1,2,0)  # Shape: (256, 120, 40, 32)
        x = x.reshape(x.shape[0], -1)
        # Reshape back to (num_nodes, lstm_hidden_dim) if not batched
        x = self.linear(x)
        x = F.tanh(x)
        x = self.gat1(x, edge_index)
        x = self.norm1(x)  
        x = F.relu(x)
        
        # # Second GAT layer
        x = self.gat2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        # # # First GCN layer with reduced dropout
        x = self.gat3(x, edge_index)
        x = self.norm3(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        # # # # x = F.tanh(x,negative_slope=self.negative_slope)
        
        # # # Second GCN layer
        x = self.gat4(x, edge_index)
        x = self.norm4(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Pooling layer to aggregate node features per graph
        x = global_max_pool(x, batch)  # Using add pooling to try a different aggregation
        # Pass through the MLP for final output
        x = self.mlp(x)
        x = F.tanh(x)
        return x

def normalize_features(data_list,type,a=-1, b=1,scaler=None):
    # Collect all node features from each graph into a single NumPy array
    if type == 'single':
        # print(data_list)
        all_features = np.array(data_list)
        num_graph = 1
        # print(all_features)
    else:
        all_features = np.vstack([data for data in data_list])
        num_graph = len(data_list)
    # all_features = all_features.reshape(all_features.shape[0], -1)
    if type == 'target':
        X_min = -40
        X_max = 40
        X_norm = (all_features - X_min) / (X_max - X_min)
        normalize_features = (b - a) * X_norm + a
        # num_graph = 1855
        scaler = (X_min,X_max)
    elif type=='node':
        scaler = MinMaxScaler()
        all_features = all_features.reshape(all_features.shape[0], -1)
        scaler.fit(all_features)
        normalize_features = scaler.transform(all_features)
        normalize_features = np.array_split(normalize_features, num_graph)
    elif type=='single' or type=='test':
        scaler = scaler
        all_features = all_features.reshape(all_features.shape[0], -1)
        normalize_features = scaler.transform(all_features)
        normalize_features = np.array_split(normalize_features, num_graph)
    elif type == 'electrode' or type=='single':
        # Step 1: Compute min and max along the second dimension (axis=1)
        X_min = 0
        X_max = 25
        all_features = all_features.reshape(all_features.shape[0], -1)
        X_norm = (all_features - X_min) / (X_max - X_min)
        normalize_features = (b - a) * X_norm + a
        normalize_features = np.array_split(normalize_features, num_graph)   
    return normalize_features,scaler

    # scaler = MinMaxScaler()
    # scaler.fit(all_features)
    # normalize_features = scaler.transform(all_features)
    # num_graph = 1855
    # normalize_features = np.array_split(normalize_features, num_graph)
    # if type == 'target':
    #     normalize_features = np.array(normalize_features).squeeze(axis=1)  # Remove the singleton dimension at index 1
    #     normalize_features = list(normalize_features)
    # else:
    #     pass
    # return normalize_features,scalerW

# Define a function to denormalize data
def denormalize_data(predictions,scaler):
    # Convert predictions to numpy, reshape, and inverse transform
    predictions_np = predictions.cpu().detach().numpy().reshape(-1, 2)
    denormalized_predictions = scaler.inverse_transform(predictions_np)
    return torch.tensor(denormalized_predictions, dtype=torch.float32).to(predictions.device)


def save_as_pickle(my_list, filename='list.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(my_list, f)


class VAE_Decoder(nn.Module):
    def __init__(self, latent_dim, img_channels=3, img_size=64):
        super(VAE_Decoder, self).__init__()
        self.img_size = img_size
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)  # Upscale latent space
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),  # 64x64
            nn.Sigmoid(),  # Normalize output between 0 and 1
        )

    def forward(self, z):
        x = self.fc(z)  # Expand latent dim
        x = x.view(x.size(0), 256, 8, 8)  # Reshape to image-like format
        x = self.conv_blocks(x)  # Decode to image
        return x  # Output: (batch_size, 3, 64, 64)

class GNN2ImageVAE(nn.Module):
    def __init__(self, in_channels, hidden_dim, latent_dim, img_channels=3, img_size=64):
        super(GNN2ImageVAE, self).__init__()
        self.encoder = TwoLayerGAT(in_channels, hidden_dim, latent_dim)
        self.decoder = VAE_Decoder(latent_dim, img_channels, img_size)

    def forward(self, x, edge_index, batch):
        location,z = self.encoder(x, edge_index, batch)  # Graph to latent space
        img = self.decoder(z)  # Latent space to image
        return img,location  # Output: (batch_size, 3, 64, 64)

