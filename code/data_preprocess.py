import os
import glob
import random
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import shutil

# Define paths
input_folder = 'path/to/csv_folder'
train_folder = 'path/to/train_folder'
test_folder = 'path/to/test_folder'
augmented_train_folder = 'path/to/augmented_train_folder'
graph_format_folder = 'path/to/graph_format_folder'
# Create directories if they don't exist
for folder in [train_folder, test_folder, augmented_train_folder, graph_format_folder]:
    os.makedirs(folder, exist_ok=True)

# Step 1: Split your CSV files into train and test sets
def split_dataset():
    print("Splitting dataset into train and test sets...")
    
    # Get all CSV files
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
    
    # Shuffle files to ensure random distribution
    random.shuffle(csv_files)
    
    # Split into train and test
    num_files = len(csv_files)
    train_files = csv_files[:int(num_files*0.8)]
    test_files = csv_files[int(num_files*0.8):]
    
    # Copy files to respective folders
    for file in train_files:
        filename = os.path.basename(file)
        shutil.copy(file, os.path.join(train_folder, filename))
    
    for file in test_files:
        filename = os.path.basename(file)
        shutil.copy(file, os.path.join(test_folder, filename))
    
    print(f"Split complete: {len(train_files)} training files, {len(test_files)} test files")
    return train_files, test_files

# Step 2: Augment training data
# Note: This is a placeholder. You mentioned you have the code for this part.
def augment_training_data(aug_range=5):
    print("Augmenting training data...")
    
    # Get all train CSV files
    train_files = glob.glob(os.path.join(train_folder, "*.csv"))
    
    # For each original file, create 2 augmented versions (1000 original + 2000 augmented = 3000 total)
    for i, file in enumerate(train_files):
        filename = os.path.basename(file)
        base_name = os.path.splitext(filename)[0]
        
        # Read the original data
        df = pd.read_csv(file)
        
        # Create 5 augmented versions
        for aug_idx in range(aug_range):
            # Apply your augmentation techniques here
            # This is just a placeholder - replace with your actual augmentation code
            augmented_df = df.copy()
            
            # Example simple augmentation (add small random noise)
            numeric_columns = augmented_df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                noise = np.random.normal(0, 0.05 * augmented_df[col].std(), size=len(augmented_df))
                augmented_df[col] = augmented_df[col] + noise
            
            # Save the augmented file
            augmented_filename = f"{base_name}_aug_{aug_idx}.csv"
            augmented_df.to_csv(os.path.join(augmented_train_folder, augmented_filename), index=False)
        
        # Also copy the original file to the augmented folder
        shutil.copy(file, os.path.join(augmented_train_folder, filename))
        
        # Print progress every 100 files
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(train_files)} files")
    
    print("Augmentation complete")

# Step 3: Convert to graph format
# This is where you would integrate your existing code
def convert_to_graph_format():
    print("Converting to graph format...")
    
    # Get all augmented CSV files
    augmented_files = glob.glob(os.path.join(augmented_train_folder, "*.csv"))
    test_files = glob.glob(os.path.join(test_folder, "*.csv"))
    
    # Process each file - this is just a placeholder
    # Replace with your actual graph conversion code
    def csv_to_graph(file_path, output_folder):
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]
        
        # Read the CSV
        df = pd.read_csv(file_path)
        
        # Here you would implement your graph conversion logic
        # For example, creating nodes and edges from your data
        
        # Placeholder: Create a simple random graph
        num_nodes = 10  # Replace with your actual node count
        
        # Create random node features
        x = torch.randn((num_nodes, 5))  # 5 features per node
        
        # Create random edge connections
        edge_index = torch.randint(0, num_nodes, (2, 30))  # 30 edges
        
        # Create label (assuming binary classification)
        y = torch.tensor([1])  # Replace with your actual label
        
        # Create PyG Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        
        # Save the graph
        torch.save(data, os.path.join(output_folder, f"{base_name}.pt"))
    
    # Process training data
    for i, file in enumerate(augmented_files):
        csv_to_graph(file, graph_format_folder)
        
        # Print progress every 100 files
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(augmented_files)} training files")
    
    # Also convert test files
    test_output_folder = os.path.join(graph_format_folder, 'test')
    os.makedirs(test_output_folder, exist_ok=True)
    
    for i, file in enumerate(test_files):
        csv_to_graph(file, test_output_folder)
        
        # Print progress every 100 files
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(test_files)} test files")
    
    print("Conversion to graph format complete")

# Step 4: Create a custom PyG Dataset
class GraphDataset(Dataset):
    def __init__(self, root, transform=None, pre_transform=None, pre_filter=None):
        super().__init__(root, transform, pre_transform, pre_filter)
        
        # Get all .pt files
        self.file_paths = glob.glob(os.path.join(self.root, "*.pt"))
    
    def len(self):
        return len(self.file_paths)
    
    def get(self, idx):
        data = torch.load(self.file_paths[idx])
        return data

# Step 5: Define a simple GNN model
class GNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # Apply GCN layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Global pooling
        x = torch.mean(x, dim=0)
        
        # Apply final linear layer
        x = self.lin(x)
        
        return x

# Step 6: Training and evaluation functions
def train_model():
    print("Training GNN model...")
    
    # Create datasets
    train_dataset = GraphDataset(root=graph_format_folder)
    test_dataset = GraphDataset(root=os.path.join(graph_format_folder, 'test'))
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GNN(in_channels=5, hidden_channels=64, out_channels=2).to(device)
    
    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    for epoch in range(100):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = F.cross_entropy(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Print training progress
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch + 1}/100, Loss: {total_loss / len(train_loader):.4f}')
        
        # Evaluate on test set
        if (epoch + 1) % 20 == 0:
            test_accuracy = evaluate_model(model, test_loader, device)
            print(f'Test Accuracy: {test_accuracy:.4f}')
    
    # Save the trained model
    torch.save(model.state_dict(), 'gnn_model.pt')
    print("Training complete")

def evaluate_model(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            pred = out.argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
    
    return correct / total

# Main execution
if __name__ == "__main__":
    # Step 1: Split dataset
    train_files, test_files = split_dataset()
    
    # Step 2: Augment training data
    augment_training_data()
    
    # Step 3: Convert to graph format
    convert_to_graph_format()
    
    # Step 4: Train the GNN model
    train_model()