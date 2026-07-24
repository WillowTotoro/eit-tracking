import torch
from torch_geometric.loader import DataLoader
from sklearn.model_selection import ParameterGrid
from tqdm import tqdm
from utils import TemporalGNN,GraphAttentionNetwork, TwoLayerGAT
from torch.optim import AdamW
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import os
import pickle
from sklearn.model_selection import train_test_split,KFold
from utils import CustomGraphDataset, normalize_features
import optuna
from sklearn.model_selection import KFold

# Set environment variables
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"
# Load dataset
graph_data_path = '/home/srl/Desktop/eit-tracking/graph_data/'

size = '6mm_model_50hz'
strategy='opposite'
edge = pickle.load(open(graph_data_path+str(size)+"_edges"+"_"+strategy+".pkl", "rb"))
node_features = pickle.load(open(graph_data_path+str(size)+"_features"+"_"+strategy+".pkl", "rb"))
target = pickle.load(open(graph_data_path+str(size)+"_labels"+"_"+strategy+".pkl", "rb"))
#Data Normalization
node_features,scaler = normalize_features(node_features,type='electrode')
target,_ = normalize_features(target,type='target')
dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)

# val_edge = pickle.load(open(graph_data_path+str('6mm_tracking_ma')+"_edges"+"_"+strategy+".pkl", "rb"))
# val_node_features = pickle.load(open(graph_data_path+str('6mm_tracking_ma')+"_features"+"_"+strategy+".pkl", "rb"))
# val_target = pickle.load(open(graph_data_path+str('6mm_tracking_ma')+"_labels"+"_"+strategy+".pkl", "rb"))
# #Data Normalization
# val_node_features,_ = normalize_features(val_node_features,type='test',scaler=scaler)
# val_target,_ = normalize_features(val_target,type='target')
# val_dataset = CustomGraphDataset(edge_index=val_edge, node_features=val_node_features, target=val_target)
# train_dataset = dataset
# val_edge = pickle.load(open("graph_data/val_edges_8mm_5fft_adj.pkl", "rb"))
# val_node_features = pickle.load(open("graph_data/val_features_8mm_5fft_adj.pkl", "rb"))
# val_node_features,_ = normalize_features(val_node_features,type='node')
# val_target = pickle.load(open("graph_data/val_labels_8mm_5fft_adj.pkl", "rb"))
# val_target,_ = normalize_features(val_target,type='target')
# train_dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)
# val_dataset = CustomGraphDataset(edge_index=val_edge, node_features=val_node_features, target=val_target)
# Split the dataset into train, validation, and test sets
# dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)
train_indices, test_indices = train_test_split(range(len(dataset)), test_size=0.2, random_state=0)
# Create subsets
# Step 2: Apply K-Fold only on the Training+Validation dataset
k_folds = 5
kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
# Convert dataset to indices for easy splitting
indices = list(range(len(dataset)))

def objective(trial):

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Perform grid search
    if '50hz' in size:
        print('50HZ data')
        num_features=16
    else:
        num_features=80
    num_classes = 2

    # Define the grid of parameters you want to search over
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [32,64,128])
    # batch_size = 128
    hidden_units = trial.suggest_categorical('hidden_units', [64, 128])
    num_heads = trial.suggest_categorical('num_heads', [8,16] )
    dropout = trial.suggest_categorical('dropout', [0.1, 0.2])
    beta2 = trial.suggest_categorical('betas', [0.999,0.98])
    # model_type = trial.suggest_categorical('model_type', ['GAT', 'LSTMGAT','GAT2LAYER'])
    model_type = trial.suggest_categorical('model_type', ['GAT','GAT2LAYER'])
    # model_type = 'GAT'
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
    # Create DataLoaders
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"Fold {fold+1}")
        # Create train and validation datasets
        train_dataset = [dataset[i] for i in train_idx]
        val_dataset = [dataset[i] for i in val_idx]
        # print(batch_size)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        # test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        # Initialize model
        if model_type == 'GAT':
            model = GraphAttentionNetwork(
                num_features=num_features, 
                hidden_channels=hidden_units, 
                num_classes=num_classes,
                num_heads=num_heads,
                dropout=dropout,
            ).to(device)
            model_name = f"GAT_{size}_{strategy}_lr{learning_rate}_bs{batch_size}_hu{hidden_units}_nh{num_heads}_wd{weight_decay}_d{dropout}"  # Name of the model
        # elif model_type == 'LSTMGAT':
        #     lstm_hidden_dim = trial.suggest_categorical('lstm_hidden_dim',[64, 128, 256])
        #     # current_params = (2,lstm_hidden_dim,hidden_units,num_heads,dropout,learning_rate,batch_size)
        #     model = TemporalGNN(
        #     input_dim=num_features, 
        #     lstm_hidden_dim=lstm_hidden_dim, 
        #     hidden_channels=hidden_units, 
        #     num_classes=2, 
        #     num_heads=num_heads,
        #     dropout=dropout
        #     ).to(device) 
        #     model_name = f"LSTM_{size}_{strategy}_{model_type}_lr{learning_rate}_bs{batch_size}_hu{hidden_units}_nh{num_heads}_wd{weight_decay}_ld{lstm_hidden_dim}_d{dropout}"  # Name of the model
        elif model_type == 'GAT2LAYER':
            model = TwoLayerGAT(
                num_features=num_features, 
                hidden_channels=hidden_units, 
                num_classes=num_classes,
                num_heads=num_heads,
                dropout=dropout,
            ).to(device)
            model_name = f"GAT2LAYER_{size}_{strategy}_{model_type}_lr{learning_rate}_bs{batch_size}_hu{hidden_units}_nh{num_heads}_wd{weight_decay}_d{dropout}"  # Name of the model
        # Create a writer for TensorBoard logs
        # Generate a unique identifier
        log_dir = f"./kfold_grid_search_{size}_{strategy}_auto_collection/{model_name}/"
        os.makedirs(log_dir, exist_ok=True)

        writer = SummaryWriter(log_dir=log_dir)  # Adjust log_dir as needed
        best_model_path = f"{model_name}.pth"  # File path to save the best model
        # Optimizer and loss
        optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,             # Lower learning rate to manage stability with a larger feature size
        betas=(0.9, beta2),   # Slightly lower beta2 to help the optimizer adapt faster to your data
        eps=1e-8,            # Default epsilon for numerical stability
        weight_decay=weight_decay,   # Moderate weight decay to prevent overfitting on 3000 graphs
        amsgrad=False        # Keep False unless stability issues arise
    )
        criterion = torch.nn.MSELoss()
  # Define loss criterion.
        # Initialize scheduler
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=5)
        min_val = torch.tensor([-40, -40]).to(device)
        max_val = torch.tensor([40, 40]).to(device)

        
        # Early stopping parameters
        patience = 20   # Number of epochs to wait for improvement
        min_delta = 0.005  # Minimum change to be considered as an improvement
        best_val_loss = float('inf')
        wait = 0
        val_loss = 100
        validation_interval = 5  # Number of epochs between validations
        epoch_since_last_val = 0  # Counter to keep track of epochs since last validation
        # Training loop
        try:
            for epoch in tqdm(range(100), desc="Epochs", leave=False):
                model.train()
                total_loss = 0
                # train_loader_tqdm = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
                for batch in train_loader:
                    batch = batch.to(device)
                    node, edge, batch_item, target,_ = batch.x, batch.edge_index, batch.batch, batch.y,batch.edge_attr
                    target = torch.as_tensor(np.array(target)).to(device)          
                    out = model(node, edge, batch_item)
                    # denorm_out = (out+1) / 2 * (max_val - min_val) + min_val
                    # denorm_target = (target +1) / 2 * (max_val - min_val) + min_val

                    # loss = criterion(denorm_out, denorm_target.float())

                    loss = criterion(out, target.float())
                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    # Update the scheduler with the latest loss value
                    
                    total_loss += loss.item()
                # Log training loss to TensorBoard
                avg_loss = total_loss / len(train_loader)
                writer.add_scalar("Loss/Train", avg_loss, epoch)

            # Validation step: Perform validation every 'validation_interval' epochs
                if epoch_since_last_val >= validation_interval:
                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for batch in val_loader:
                            batch = batch.to(device)
                            node, edge, batch_item, target, _ = batch.x, batch.edge_index, batch.batch, batch.y, batch.edge_attr
                            target = torch.as_tensor(np.array(target)).to(device)
                            out = model(node, edge, batch_item)
                            denorm_out = (out+1) / 2 * (max_val - min_val) + min_val
                            denorm_target = (target +1) / 2 * (max_val - min_val) + min_val

                            val_loss += criterion(denorm_out, denorm_target.float()).item()
                            # val_loss += criterion(out, target.float()).item()

                    val_loss /= len(val_loader)
                    scheduler.step(val_loss)  # Update the scheduler with the latest validation loss
                    writer.add_scalar("Loss/Validation", val_loss, epoch)
                    # print(f"Validation Loss after Epoch {epoch+1}: {val_loss:.4f}")
                    epoch_since_last_val = 0  # Reset the validation counter
                else:
                    epoch_since_last_val += 1  # Increment the counter until validation is due

            # Close the TensorBoard writer
            writer.close()
        except RuntimeError as e:
                if "out of memory" in str(e):
                    print("Out of memory error encountered. Skipping this batch.")
                    torch.cuda.empty_cache()  # Clear GPU memory
                else:
                    raise  # Raise the error if it's not an out-of-memory issue
    return val_loss
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=30)
print("Best parameters:", study.best_params)
print(f'{size} with strategy {strategy} has completed training.')
