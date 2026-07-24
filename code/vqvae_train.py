import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch
import numpy as np

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super(VectorQuantizer, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, inputs):
        # Convert inputs from BCHW -> BHWC
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        
        # Flatten input
        flat_input = inputs.view(-1, self.embedding_dim)
        
        # Calculate distances
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self.embedding.weight.t()))
            
        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize and unflatten
        quantized = torch.matmul(encodings, self.embedding.weight).view(input_shape)
        
        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        # Convert quantized from BHWC -> BCHW
        return quantized.permute(0, 3, 1, 2).contiguous(), loss, perplexity

class Encoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super(Encoder, self).__init__()

        self._conv_1 = nn.Conv2d(in_channels=in_channels,
                                 out_channels=num_hiddens//2,
                                 kernel_size=4,
                                 stride=2, padding=1)
        self._conv_2 = nn.Conv2d(in_channels=num_hiddens//2,
                                 out_channels=num_hiddens,
                                 kernel_size=4,
                                 stride=2, padding=1)
        self._conv_3 = nn.Conv2d(in_channels=num_hiddens,
                                 out_channels=num_hiddens,
                                 kernel_size=3,
                                 stride=1, padding=1)
        self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                           num_hiddens=num_hiddens,
                                           num_residual_layers=num_residual_layers,
                                           num_residual_hiddens=num_residual_hiddens)

    def forward(self, inputs):
        x = self._conv_1(inputs)
        x = F.relu(x)
        
        x = self._conv_2(x)
        x = F.relu(x)
        
        x = self._conv_3(x)
        return self._residual_stack(x)

class Decoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super(Decoder, self).__init__()
        
        self._conv_1 = nn.Conv2d(in_channels=in_channels,
                                 out_channels=num_hiddens,
                                 kernel_size=3,
                                 stride=1, padding=1)
        
        self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                           num_hiddens=num_hiddens,
                                           num_residual_layers=num_residual_layers,
                                           num_residual_hiddens=num_residual_hiddens)
        
        self._conv_trans_1 = nn.ConvTranspose2d(in_channels=num_hiddens,
                                                out_channels=num_hiddens//2,
                                                kernel_size=4,
                                                stride=2, padding=1)
        
        self._conv_trans_2 = nn.ConvTranspose2d(in_channels=num_hiddens//2,
                                                out_channels=3,
                                                kernel_size=4,
                                                stride=2, padding=1)

    def forward(self, inputs):
        x = self._conv_1(inputs)
        
        x = self._residual_stack(x)
        
        x = self._conv_trans_1(x)
        x = F.relu(x)
        
        return self._conv_trans_2(x)

class Residual(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super(Residual, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_channels=in_channels,
                      out_channels=num_residual_hiddens,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_residual_hiddens,
                      out_channels=num_hiddens,
                      kernel_size=1, stride=1, bias=False)
        )
    
    def forward(self, x):
        return x + self._block(x)

class ResidualStack(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super(ResidualStack, self).__init__()
        self._num_residual_layers = num_residual_layers
        self._layers = nn.ModuleList([Residual(in_channels, num_hiddens, num_residual_hiddens)
                                     for _ in range(self._num_residual_layers)])

    def forward(self, x):
        for i in range(self._num_residual_layers):
            x = self._layers[i](x)
        return F.relu(x)

class VQVAE(nn.Module):
    def __init__(self, num_hiddens, num_residual_layers, num_residual_hiddens,
                 num_embeddings, embedding_dim, commitment_cost, decay=0):
        super(VQVAE, self).__init__()
        
        self._encoder = Encoder(3, num_hiddens,
                                num_residual_layers, 
                                num_residual_hiddens)
        self._pre_vq_conv = nn.Conv2d(in_channels=num_hiddens, 
                                      out_channels=embedding_dim,
                                      kernel_size=1, 
                                      stride=1)
        self._vq_vae = VectorQuantizer(num_embeddings, embedding_dim,
                                       commitment_cost)
        self._decoder = Decoder(embedding_dim,
                                num_hiddens, 
                                num_residual_layers, 
                                num_residual_hiddens)

    def forward(self, x):
        z = self._encoder(x)
        z = self._pre_vq_conv(z)
        loss, quantized, perplexity, _ = self._vq_vae(z)
        x_recon = self._decoder(quantized)

        return loss, x_recon, perplexity

class ElectricalGAT(nn.Module):
    """GAT for processing electrical circuit/signal data"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_heads=4, num_layers=3):
        super(ElectricalGAT, self).__init__()
        
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        
        # First GAT layer
        self.gat_layers.append(GATConv(input_dim, hidden_dim, heads=num_heads, dropout=0.1))
        
        # Hidden GAT layers
        for _ in range(num_layers - 2):
            self.gat_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=0.1))
        
        # Final GAT layer
        self.gat_layers.append(GATConv(hidden_dim * num_heads, output_dim, heads=1, dropout=0.1))
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, batch=None):
        # Apply GAT layers
        for i, gat_layer in enumerate(self.gat_layers[:-1]):
            x = gat_layer(x, edge_index)
            x = F.elu(x)
            x = self.dropout(x)
        
        # Final layer
        x = self.gat_layers[-1](x, edge_index)
        
        # Global pooling to get graph-level representation
        if batch is not None:
            from torch_geometric.nn import global_mean_pool
            x = global_mean_pool(x, batch)
        else:
            # If single graph, just take mean
            x = torch.mean(x, dim=0, keepdim=True)
        
        return x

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

class IntegratedGATVQVAE(nn.Module):
    """Complete model combining GAT and VQ-VAE for image generation"""
    def __init__(self, 
                 gat_input_dim=10,  # Electrical signal features per node
                 gat_hidden_dim=128,
                 gat_output_dim=1024,
                 vqvae_num_hiddens=128,
                 vqvae_num_residual_layers=2,
                 vqvae_num_residual_hiddens=32,
                 vqvae_num_embeddings=512,
                 vqvae_embedding_dim=256,
                 vqvae_commitment_cost=0.25):
        
        super(IntegratedGATVQVAE, self).__init__()
        
        # GAT for electrical input processing
        self.gat = ElectricalGAT(
            input_dim=gat_input_dim,
            hidden_dim=gat_hidden_dim,
            output_dim=gat_output_dim
        )
        
        # Reshaper to convert GAT output to VQ-VAE input
        self.reshaper = GATToVQVAEReshaper(
            gat_output_dim=gat_output_dim,
            target_channels=vqvae_embedding_dim
        )
        
        # VQ-VAE decoder for image generation
        self.vqvae_decoder = Decoder(
            in_channels=vqvae_embedding_dim,
            num_hiddens=vqvae_num_hiddens,
            num_residual_layers=vqvae_num_residual_layers,
            num_residual_hiddens=vqvae_num_residual_hiddens
        )

    def forward(self, electrical_data):
        """
        Args:
            electrical_data: torch_geometric.data.Batch containing electrical circuit data
        Returns:
            generated_images: (batch_size, 3, 256, 256) tensor
        """
        # Process electrical data with GAT
        gat_output = self.gat(electrical_data.x, electrical_data.edge_index, electrical_data.batch)
        
        # Reshape for VQ-VAE
        vqvae_input = self.reshaper(gat_output)
        
        # Generate images
        generated_images = self.vqvae_decoder(vqvae_input)
        
        return generated_images

# Example usage and data preparation
def create_sample_electrical_data(batch_size=4, num_nodes=50, num_features=10):
    """Create sample electrical circuit data"""
    graphs = []
    
    for _ in range(batch_size):
        # Random electrical features (voltage, current, resistance, etc.)
        x = torch.randn(num_nodes, num_features)
        
        # Random graph structure (electrical connections)
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2))
        
        # Create graph data
        graph = Data(x=x, edge_index=edge_index)
        graphs.append(graph)
    
    # Batch the graphs
    batch = Batch.from_data_list(graphs)
    return batch

# Training example
def train_example():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = IntegratedGATVQVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Sample data
    electrical_data = create_sample_electrical_data(batch_size=8)
    electrical_data = electrical_data.to(device)
    
    # Forward pass
    model.train()
    optimizer.zero_grad()
    
    generated_images = model(electrical_data)
    print(f"Generated images shape: {generated_images.shape}")  # Should be (8, 3, 256, 256)
    
    # For training, you would need target images and compute loss
    # Example dummy loss computation:
    target_images = torch.randn_like(generated_images)
    loss = F.mse_loss(generated_images, target_images)
    
    loss.backward()
    optimizer.step()
    
    print(f"Training loss: {loss.item()}")
    
    return model, generated_images

if __name__ == "__main__":
    # Run example
    model, images = train_example()
    print("Model successfully trained and generated images!")
    
    # Save generated images (you would use torchvision.utils.save_image in practice)
    print(f"Final output shape: {images.shape}")  # (batch_size, 3, 256, 256)