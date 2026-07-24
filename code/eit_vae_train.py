import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from sklearn.model_selection import train_test_split
# from torch.utils.data import Dataset, DataLoader, random_split
# from torch.utils.data import Dataset, random_split,Data
from torch_geometric.data import Data, Dataset,Batch
from torch.utils.data import random_split
# from csv2graph import load_data_from_folder
import pickle
from torch_geometric.loader import DataLoader  # Use PyTorch Geometric's DataLoader
# from torch_geometric.nn import global_mean_pool  # Import a pooling layer
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm 
import os
from utils import GNN2ImageVAE,normalize_features,CustomGraphDataset,GraphAttentionNetwork,denormalize_data,save_as_pickle      
from datetime import datetime
from torch.optim.lr_scheduler import ReduceLROnPlateau

   
def train_vae_image_generator(size,strategy,train_dataset_name,pretrain_model_path,load_pretrained_model=False):
    """
    Training pipeline for Graph Attention Network
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Get current time and format it as a string
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M")
    # Define the model name

    # Load hyperparameters for the model
    if size =='12mm' and strategy=='fullscan':
        hparams = {'learning_rate': 0.0009122317958671111, 'batch_size': 64, 'hidden_units': 128, 'num_heads': 16, 
    'dropout': 0, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 0.001671317750636844}
    elif size=='12mm' and strategy=='adjacent':
        hparams= {'learning_rate': 8.233442310236384e-05, 'batch_size': 32, 'hidden_units': 128, 'delta': 0.01005202210627953,
        'num_heads': 8, 'dropout': 0.1, 'betas': 0.999, 'model_type': 'GAT2LAYER', 'weight_decay': 0.0006091185635470019}
    elif size=='12mm' and strategy=='opposite':
        hparams= {'learning_rate': 7.038897315447063e-05, 'batch_size': 32, 
                  'hidden_units': 128, 'num_heads': 8, 'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.006134579451985188}
    elif size =='10mm' and strategy == 'fullscan':
        hparams= {'learning_rate': 0.00019341207785486747, 'batch_size': 8, 
                  'hidden_units': 64, 'num_heads': 8, 'dropout': 0.1, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 8.028458338102226e-05}
    elif size == '10mm' and strategy=='opposite':
        hparams = {'learning_rate': 0.00021032324521760533, 'batch_size': 32, 
                   'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.002210323961067366}
    elif size == '10mm' and strategy=='adjacent':
        hparams={'learning_rate': 0.00017790659624831027, 'batch_size': 8, 
                 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 0.00035784060397517093}
    elif size == '8mm' and strategy == 'fullscan':
        hparams ={'learning_rate': 0.0017409791341078636, 'batch_size': 8, 
                  'hidden_units': 64, 'num_heads': 16, 'dropout': 0.2, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 0.000612911376034093}
    elif size == '8mm' and strategy == 'adjacent':
        hparams = {'learning_rate': 0.0003541553747453642, 'batch_size': 16, 
                   'hidden_units': 128, 'num_heads': 16, 'dropout': 0.1, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 8.787233198524264e-05}
    elif size == '8mm' and strategy == 'opposite':
        hparams = {'learning_rate': 8.622361040548822e-05, 'batch_size': 16, 
                   'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT2LAYER', 'weight_decay': 9.929619621620494e-05}
    elif size == '6mm' and strategy=='fullscan':
        hparams={'learning_rate': 0.0010277861585158816, 'batch_size': 8, 'hidden_units': 64, 'num_heads': 8, 
                 'dropout': 0.1, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 0.004802396068188208}
    elif size == '6mm' and strategy == 'adjacent':
        hparams={'learning_rate': 0.0003999076404722597, 'batch_size': 16, 'hidden_units': 128, 'num_heads': 16, 
                 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 5.459227532497757e-05}
    elif size == '6mm' and strategy == 'opposite':
        hparams= {'learning_rate': 0.0004094983463455958, 'batch_size': 128, 'hidden_units': 64, 'num_heads': 8, 
                  'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.00356303118198306}
    elif size == '6mm_ma' and strategy == 'opposite':
        hparams = {'learning_rate': 0.00023787961115483372, 'batch_size': 32, 'hidden_units': 128, 
                   'num_heads': 16, 'dropout': 0.2, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 2.2707531588230152e-05}
    elif size=='mix' and strategy=='fullscan':
        hparams={'learning_rate': 0.0005076583439373451, 'batch_size': 32, 'model_type': 'GAT', 
 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'weight_decay': 6.09224630525624e-05}
    elif size=='mix' and strategy=='adjacent':
        hparams= {'learning_rate': 0.00018449306863621006, 'batch_size': 32, 'model_type': 'GAT',  'hidden_units': 128, 'num_heads': 8, 'dropout': 0.1, 
'betas': 0.999, 'weight_decay': 0.00018608718958383844}
    elif size=='mix' and strategy=='opposite':
        hparams={'learning_rate': 0.0003983819494768552, 'batch_size': 32,  'model_type': 'GAT', 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999,'model_type': 'GAT',
'weight_decay': 0.00012022221641237686}
    
    
    #load dataset
    graph_data_path = '/home/srl/Desktop/eit-tracking/graph_data/'
    if size == 'mix':
        train_dataset = []
        val_dataset = []
        for temp_size in ['12mm','10mm','8mm','6mm']:
            temp_edge = pickle.load(open(graph_data_path+str(temp_size)+"_edges"+"_"+strategy+".pkl", "rb"))
            temp_node_features = pickle.load(open(graph_data_path+str(temp_size)+"_features"+"_"+strategy+".pkl", "rb"))
            temp_target = pickle.load(open(graph_data_path+str(temp_size)+"_labels"+"_"+strategy+".pkl", "rb"))
            temp_node_features,_ = normalize_features(temp_node_features,type='node')
            temp_target,_ = normalize_features(temp_target,type='target')
            temp_dataset = CustomGraphDataset(edge_index=temp_edge, node_features=temp_node_features, target=temp_target)
            # Split the dataset into train, validation, and test sets
            train_indices, temp_indices = train_test_split(range(len(temp_dataset)), test_size=0.2, random_state=0)
            val_indices, test_indices = train_test_split(temp_indices, test_size=0.5, random_state=0)
            temp_train_dataset = temp_dataset[train_indices]
            temp_val_dataset = temp_dataset[val_indices]
            train_dataset.extend(temp_train_dataset)
            val_dataset.extend(temp_val_dataset)
    else:    
        edge = pickle.load(open(graph_data_path+str(train_dataset_name)+"_edges"+"_"+strategy+".pkl", "rb"))
        node_features = pickle.load(open(graph_data_path+str(train_dataset_name)+"_features"+"_"+strategy+".pkl", "rb"))
        target = pickle.load(open(graph_data_path+str(train_dataset_name)+"_labels"+"_"+strategy+".pkl", "rb"))
        #Data Normalization
        node_features,scaler = normalize_features(node_features,type='electrode')
        target,_ = normalize_features(target,type='target')
        dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)
        # # Split the dataset into train, validation, and test sets
        train_indices, temp_dataset = train_test_split(range(len(dataset)), test_size=0.3, random_state=0)
        test_indices, val_indices = train_test_split(range(len(temp_dataset)), test_size=0.5, random_state=0)
        train_dataset = dataset[train_indices]
        val_dataset = dataset[val_indices]
        test_dataseet = dataset[test_indices]
    train_loader = DataLoader(train_dataset, batch_size=hparams['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=hparams['batch_size'], shuffle=False)
    
    #Define the model
    if '50hz' in size:
        num_features=16
    else:
        num_features=80
    num_classes = 2
    model_type=hparams['model_type']
    # Create a writer for TensorBoard
    log_dir = f"/home/srl/Desktop/eit-tracking/new_dataset/{strategy}_{size}_{model_type}_{current_time}/"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)  # Adjust log_dir as needed
    best_model_path = f"/home/srl/Desktop/eit-tracking/models/{strategy}_{train_dataset_name}_{model_type}_{current_time}.pth"  # File path to save the best model
    os.makedirs('/home/srl/Desktop/eit-tracking/models', exist_ok=True)
    
   
    # Training loop
    # Early stopping parameters
    patience = 30   # Number of epochs to wait for improvement
    min_delta = 1  # Minimum change to be considered as an improvement
    best_val_loss = float('inf')
    wait = 0
    model = GNN2ImageVAE(in_channels=640, hidden_dim=128, latent_dim=256).to(device)
    optimizer = nn.optim.Adam(model.parameters(), lr=0.0001)
    loss_fn = nn.MSELoss()

    if load_pretrained_model:    
        checkpoint = torch.load(pretrain_model_path, map_location="cpu",weights_only=True)
        model.load_state_dict(checkpoint)
        print("Pretrained model loaded successfully.")
        
        for param in model.parameters():
            param.requires_grad = False  # Freeze everything
        for param in model.mlp.parameters():
            param.requires_grad = True

    # Optimizer and loss
    optimizer = torch.optim.AdamW(
    model.parameters(),
    # lr=5e-5,             # Lower learning rate to manage stability with a larger feature size
    lr=hparams['learning_rate'],             # Lower learning rate to manage stability with a larger feature size
    betas=(0.9, hparams['betas']),   # Slightly lower beta2 to help the optimizer adapt faster to your data
    eps=1e-8,            # Default epsilon for numerical stability
    weight_decay=hparams['weight_decay'],   # Moderate weight decay to prevent overfitting on 3000 graphs
    amsgrad=False        # Keep False unless stability issues arise
)
    # model.reset_parameters()
    # criterion = nn.HuberLoss(delta=0.01)  # Define loss criterion.
    criterion = nn.MSELoss()
    # Initialize scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=5)
    min_val = torch.tensor([-40, -40]).to(device)
    max_val = torch.tensor([40, 40]).to(device)

    window_size = 100  # Sliding window size for standardization
    val_loss_history = []  # To store the last N validation losses
    for epoch in tqdm(range(500), desc="Epochs", leave=False):
        model.train()
        total_loss = 0
        # train_loader_tqdm = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch in train_loader:
            batch = batch.to(device)
            node, edge, batch_size, target = batch.x, batch.edge_index, batch.batch, batch.y
            target = torch.as_tensor(np.array(target)).to(device)
            # Zero gradients
            out = model(node,edge,batch_size)
            denorm_out = (out+1) / 2 * (max_val - min_val) + min_val
            denorm_target = (target +1) / 2 * (max_val - min_val) + min_val

            loss = criterion(denorm_out, denorm_target.float())
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        # Log training loss to TensorBoard
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar("Loss/Train", avg_loss, epoch)
        # Print epoch statistics
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")
        # Early Stopping Logic

# Validation step: Perform validation every 'validation_interval' epochs 
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                node, edge, batch_size, target = batch.x, batch.edge_index, batch.batch, batch.y
                target = torch.as_tensor(np.array(target)).to(device)
                out = model(node, edge, batch_size)
                denorm_out = (out+1) / 2 * (max_val - min_val) + min_val
                denorm_target = (target +1) / 2 * (max_val - min_val) + min_val

                val_loss += criterion(denorm_out, denorm_target.float()).item()
                val_loss_history.append(loss.item())
                if len(val_loss_history) > window_size:
                    val_loss_history.pop(0)  # Maintain a sliding window
                # Standardize loss if enough history exists
                if len(val_loss_history) >= window_size:
                    val_loss_mean = torch.mean(torch.tensor(val_loss_history))
                    val_loss_std = torch.std(torch.tensor(val_loss_history))
                    val_standardized_loss = (loss.item() - val_loss_mean.item()) / (val_loss_std.item() + 1e-8)
                else:
                    val_standardized_loss = 0  # Default to 0 if not enough data
        val_loss /= len(val_loader)
        scheduler.step(val_loss)  # Update the scheduler with the latest validation loss
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        writer.add_scalar('Loss/Val_Standardized', val_standardized_loss, epoch)
        print(f"Validation Loss after Epoch {epoch+1}: {val_loss:.6f}")

        # Check if validation loss improved
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            wait = 0
            # Save the model with the best validation performance
            # print(f"Saving the best model to {best_model_path}")
            torch.save(model.state_dict(), best_model_path)
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered")
                break

    print(f"Training is complete. Best validation loss: {best_val_loss:.6f}")
    print(f"Best model saved to {best_model_path}")
    # Close the TensorBoard writer
    writer.close()



if __name__ == '__main__':
    size = '6mm'
    strategy='opposite'
    train_dataset_name='6mm_all'
    load_pretrained_model=False
    pretrain_model_path = '/home/srl/Desktop/eit-tracking/models/opposite_6mm_model_ma_GAT2LAYER_2025-03-26_16-25.pth'
    train_vae_image_generator(size=size,strategy=strategy,train_dataset_name=train_dataset_name,load_pretrained_model=load_pretrained_model,pretrain_model_path=pretrain_model_path)	
    print(f'Training {train_dataset_name} with strategy {strategy} is finished')