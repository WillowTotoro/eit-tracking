import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv,GCNConv,SAGEConv,global_mean_pool
import numpy as np
import torch.nn as nn
from sklearn.model_selection import train_test_split
# from torch.utils.data import Dataset, DataLoader, random_split
# from torch.utils.data import Dataset, random_split,Data
from torch_geometric.data import Data, Dataset
from torch.utils.data import random_split
# from csv2graph import load_data_from_folder
import pickle
import csv
from csv2graph import csv2graph,process_trajectory_folders 
import os
import pandas as pd
# from sklearn.preprocessing import Normalizer
from torch_geometric.loader import DataLoader  # Use PyTorch Geometric's DataLoader
# from torch_geometric.nn import global_mean_pool  # Import a pooling layer
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torch.nn.init as init
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from utils import TemporalGNN,TwoLayerGAT,save_as_pickle,normalize_features, CustomGraphDataset,GraphAttentionNetwork,denormalize_data
from scipy.spatial.distance import pdist

def cal_dist(size,strategy,mode,model_type,model_path,fft_selection,test_obj_size,train_obj_size,test_mode,norm=True):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if size =='12mm' and strategy=='fullscan':
            hparams = {'learning_rate': 0.0009122317958671111, 'batch_size': 64, 'hidden_units': 128, 'num_heads': 16, 
        'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.001671317750636844}
        elif size=='12mm' and strategy=='adjacent':
            hparams= {'learning_rate': 8.233442310236384e-05, 'batch_size': 32, 'hidden_units': 128, 'delta': 0.01005202210627953,
            'num_heads': 8, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 0.0006091185635470019}
        elif size=='12mm' and strategy=='opposite':
            hparams= {'learning_rate': 7.038897315447063e-05, 'batch_size': 8, 'hidden_units': 128, 'num_heads': 8, 'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.006134579451985188}
        elif size =='10mm' and strategy == 'fullscan':
            hparams= {'learning_rate': 0.00019341207785486747, 'batch_size': 8, 'hidden_units': 64, 
                      'num_heads': 8, 'dropout': 0.1, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 8.028458338102226e-05}
        elif size == '10mm' and strategy=='opposite':
            hparams = {'learning_rate': 0.00021032324521760533, 'batch_size': 32, 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.002210323961067366}
        elif size == '10mm' and strategy=='adjacent':
            hparams={'learning_rate': 0.00017790659624831027, 'batch_size': 8, 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 0.00035784060397517093}
        elif size == '8mm' and strategy == 'fullscan':
            hparams ={'learning_rate': 0.0017409791341078636, 'batch_size': 8, 'hidden_units': 64, 'num_heads': 16, 'dropout': 0.2, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 0.000612911376034093}

        elif size == '8mm' and strategy == 'adjacent':
            hparams = {'learning_rate': 0.0003541553747453642, 'batch_size': 16, 'hidden_units': 128, 'num_heads': 16, 'dropout': 0.1, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 8.787233198524264e-05}

        elif size == '8mm' and strategy == 'opposite':
            hparams = {'learning_rate': 8.622361040548822e-05, 'batch_size': 16, 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT2LAYER', 'weight_decay': 9.929619621620494e-05}
        elif size == '6mm' and strategy=='fullscan':
            hparams={'learning_rate': 0.0010277861585158816, 'batch_size': 8, 'hidden_units': 64, 'num_heads': 8, 'dropout': 0.1, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 0.004802396068188208}
        elif size == '6mm' and strategy == 'adjacent':
            hparams={'learning_rate': 0.0003999076404722597, 'batch_size': 16, 'hidden_units': 128, 
                     'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 5.459227532497757e-05}
        elif size == '6mm' and strategy == 'opposite':
            hparams= {'learning_rate': 0.0004094983463455958, 'batch_size': 32, 'hidden_units': 64, 'num_heads': 8, 'dropout': 0, 'betas': 0.98, 'model_type': 'GAT2LAYER', 'weight_decay': 0.00356303118198306}
        elif size == '6mm_50hz' and strategy == 'opposite':
            hparams =  {'learning_rate': 0.0001459342126766006, 'batch_size': 64,
                     'hidden_units': 128, 'num_heads': 8, 'dropout': 0.1, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 6.705499923099839e-05}
        elif size == '6mm_ma' and strategy == 'opposite':
            hparams = {'learning_rate': 0.00023787961115483372, 'batch_size': 32, 'hidden_units': 128, 
                   'num_heads': 16, 'dropout': 0.2, 'betas': 0.98, 'model_type': 'GAT', 'weight_decay': 2.2707531588230152e-05}
        elif size=='mix' and strategy=='fullscan':
            hparams={'learning_rate': 0.0005076583439373451, 'batch_size': 32, 'model_type': 'GAT', 
 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999, 'weight_decay': 6.09224630525624e-05}
        elif size=='mix' and strategy=='adjacent':
            hparams= {'learning_rate': 0.00018449306863621006, 'batch_size': 32, 'model_type': 'GAT',  'hidden_units': 128, 'num_heads': 8, 'dropout': 0.1, 
'betas': 0.999, 'weight_decay': 0.00018608718958383844}
        #     hparams= {'learning_rate': 0.0004961732157709904, 'batch_size':128, 
        # 'hidden_units': 64, 'num_heads': 16, 'dropout': 0.1, 'betas': 0.999, 
        # 'model_type': 'GAT', 'weight_decay': 0.00020030095932729733}#'batch_size': 64
        elif size=='mix' and strategy=='opposite':
            hparams={'learning_rate': 0.0003983819494768552, 'batch_size': 32,  'model_type': 'GAT', 'hidden_units': 128, 'num_heads': 16, 'dropout': 0, 'betas': 0.999,'model_type': 'GAT',
'weight_decay': 0.00012022221641237686}
#             hparams = {'learning_rate': 0.00013067136194197374, 'batch_size': 128, 'hidden_units': 128, 
# 'num_heads': 8, 'dropout': 0.1, 'betas': 0.999, 'model_type': 'GAT', 'weight_decay': 6.993656054041358e-05}# 'batch_size': 32
    
        #load dataset
        if model_type =='lstm':
            graph_data_path = '/home/srl/Desktop/eit-tracking/graph_data_lstm/'
        else:
            graph_data_path = '/home/srl/Desktop/eit-tracking/graph_data_apr/'
        if test_mode =='full':
            # print('testing on the full dataset')
            # train_node_features = pickle.load(open(graph_data_path+str(train_obj_size)+"_features"+"_"+strategy+".pkl", "rb"))
            # _,scaler = normalize_features(train_node_features,type='node')
            # print('train scaler:',scaler.data_min_,scaler.data_max_)
            edge = pickle.load(open(graph_data_path+str(test_obj_size)+"_edges_"+ strategy+'_' +fft_selection+ ".pkl", "rb"))
            node_features = pickle.load(open(graph_data_path+str(test_obj_size)+"_features_"+strategy +'_'+fft_selection+".pkl", "rb"))
            target = pickle.load(open(graph_data_path+str(test_obj_size)+"_labels_"+strategy+'_'+fft_selection+".pkl", "rb"))
            # data normalization
            node_features,_ = normalize_features(node_features,type='node')
            # node_features,_ = normalize_features(node_features,type='node')
            target,_ = normalize_features(target,type='target')
            full_dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)
            test_dataset = full_dataset
        elif test_mode =='single':
            print('testing on the single dataset')
            file_path_train = '/home/srl/Desktop/eit-tracking/Dataset/Converted_opposite_12mm_0314/-0.4838898652606913,10.99121265377856/inhomogeneousData0.csv'
            file_path_test = '/home/srl/Desktop/eit-tracking/Dataset/Converted_opposite_12mm_square_2_0314/-0.8300117233294255,11.47510251903925/inhomogeneousData0.csv'
            data_train = pd.read_csv(file_path_test)
            # data_test = pd.read_csv(file_path_test)
            fea_train,edge_train = csv2graph(data_train,strategy='opposite')
            # print(fea_train)
            edge_train = [edge_train]
            # fea_test,edge_test = csv2graph(data_test,strategy='adjacent')
            # train_node_features = pickle.load(open(graph_data_path+str(size)+"_features"+"_"+strategy+".pkl", "rb"))
            # _,scaler = normalize_features(train_node_features,type='node')
            fea_train,_ = normalize_features(fea_train,type='single')
            # fea_test,scaler = normalize_features(fea_test,type='single',scaler=scaler)
            # target = [[-5.401408450704225,-16.204225352112676]]
            target = [[-0.4838898652606913,10.99121265377856]]
            target,_ = normalize_features(target,type='target')

            test_dataset = CustomGraphDataset(edge_index=edge_train, node_features=fea_train, target=target)
        else:
            if test_obj_size =='mix':
                test_dataset = []
                full_dataset=[]
                for temp_size in ['12mm','10mm','8mm','6mm']:
                    temp_edge = pickle.load(open("graph_data/"+str(temp_size)+"_edges"+"_"+strategy+".pkl", "rb"))
                    temp_node_features = pickle.load(open(graph_data_path+str(temp_size)+"_features"+"_"+strategy+".pkl", "rb"))
                    temp_target = pickle.load(open(graph_data_path+str(temp_size)+"_labels"+"_"+strategy+".pkl", "rb"))
                    temp_node_features,_ = normalize_features(temp_node_features,type='node')
                    temp_target,_ = normalize_features(temp_target,type='target')
                    temp_dataset = CustomGraphDataset(edge_index=temp_edge, node_features=temp_node_features, target=temp_target)
                    # Split the dataset into train, validation, and test sets
                    train_indices, temp_indices = train_test_split(range(len(temp_dataset)), test_size=0.2, random_state=0)
                    val_indices, test_indices = train_test_split(temp_indices, test_size=0.5, random_state=0)
                    temp_test_dataset = temp_dataset[test_indices]
                    test_dataset.extend(temp_test_dataset)
                    full_dataset.extend(temp_dataset)
            else:
                edge = pickle.load(open(graph_data_path+str(test_obj_size)+"_edges_"+strategy+'_'+fft_selection+".pkl", "rb"))
                node_features = pickle.load(open(graph_data_path+str(test_obj_size)+"_features_"+strategy+'_'+fft_selection+".pkl", "rb"))
                target = pickle.load(open(graph_data_path+str(test_obj_size )+"_labels_"+strategy+'_'+fft_selection+".pkl", "rb"))
                
                # train_node_features = pickle.load(open(graph_data_path+str(train_obj_size)+"_features"+"_"+strategy+".pkl", "rb"))
                # _,scaler = normalize_features(train_node_features,type='node')
                node_features,_ = normalize_features(node_features,type='node')
                target,_ = normalize_features(target,type='target')
                full_dataset = CustomGraphDataset(edge_index=edge, node_features=node_features, target=target)
                train_indices, temp_indices = train_test_split(range(len(full_dataset)), test_size=0.2, random_state=42)
                val_indices, test_indices = train_test_split(temp_indices, test_size=0.5, random_state=42)
                # train_indices = full_dataset[train_indices]
                test_dataset = full_dataset[val_indices]

        if '50hz' in test_obj_size:
            num_features = 16
        else:
            num_features=80
        num_classes = 2
        
        if model_type == 'lstm':
            model_type = 'lstm'
        else:

            model_type=hparams['model_type']        
        
        if model_type == 'GAT2LAYER':
            model = TwoLayerGAT(
                num_features=num_features, 
            hidden_channels=hparams['hidden_units'],
            num_classes=num_classes,
            num_heads=hparams['num_heads'],
            dropout=hparams['dropout']
            ).to(device)
        elif model_type == 'lstm':
            model = TemporalGNN(
        input_dim=num_features, 
        lstm_hidden_dim=128,
        hidden_channels=128, 
        num_classes=num_classes, 
        num_heads=16
        ).to(device)

        else:
            model = GraphAttentionNetwork(
                num_features=num_features, 
                hidden_channels=hparams['hidden_units'],
                num_classes=num_classes,
                num_heads=hparams['num_heads'],
                dropout=hparams['dropout']
            ).to(device)
        
        if mode=='heatmap':
             test_loader = DataLoader(full_dataset, batch_size=1, shuffle=False)
        else:
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
                    
        # Load the best saved model and evaluate on the test set
        state_dict = torch.load(model_path, weights_only=True)  # Explicitly set weights_only=True
        model.load_state_dict(state_dict)
        # criterion = torch.nn.MSELoss()
        criterion = torch.nn.HuberLoss(delta=0.1)
        model.eval()
        min_val = torch.tensor([-40, -40]).to(device)
        max_val = torch.tensor([40, 40]).to(device)
        test_loss = 0
        dist_list = []
        edge_error = []
        center_error = []
        desired_outputs = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                node, edge, batch_size, target = batch.x, batch.edge_index, batch.batch, batch.y
                target = torch.as_tensor(np.array(target)).to(device)
                out = model(node, edge, batch_size)
                # print(out.cpu().numpy(), target.cpu().numpy())
                if norm == True:
                    denorm_out = (out+1) / 2 * (max_val - min_val) + min_val
                    denorm_target = (target +1) / 2 * (max_val - min_val) + min_val
                    dist = torch.dist(denorm_out, denorm_target, p=2)
                else:
                    dist = torch.dist(out, target, p=2)
                test_loss += criterion(out, target.float()).item()

                dist_list.append(float(dist))
                dist_from_center =torch.dist(denorm_target, torch.tensor([0,0]).to(device), p=2)
                if dist_from_center <= 20:
                    center_error.append(float(dist))
                else:
                    edge_error.append(float(dist))
                denorm_target_list = denorm_target.cpu().numpy().tolist()  # Convert to a list
                denorm_out_list = denorm_out.cpu().numpy().tolist()  # Convert to a list
                dist_value = dist.item()  # Convert single-value tensor to float
                desired_outputs.append([denorm_target_list[0][0], denorm_target_list[0][1],denorm_out_list[0][0], denorm_out_list[0][1],dist_value])
            print(f'The results for {train_obj_size} {strategy} test on {test_obj_size} are:')
            print("Test Loss: ", test_loss/len(test_loader))
            # print("Mean Distance: ", np.mean(dist_list))
            # print('Max Distance: ', np.max(dist_list))
            # print('Min Distance: ', np.min(dist_list))
            print('median Distance: ', np.median(dist_list))
            print('\n')

            # # print('correct',correct/len(test_loader))
        return dist_list,desired_outputs

# # Create the violin plot
# # Calculate the quartiles
# dist_list = cal_dist(dataset='new_edges',model_path='/home/srl/Desktop/eit-tracking/2024-12-13_12-14-41_lea=0.0_bat=128_hid=128_num=16_dro=0.3_bet=0.98_wei=0.0.pth')
model_path_mix_ful = '/home/srl/Desktop/eit-tracking/model/all_new_edges_2024-12-17_16-00-07_lea=0.0_bat=128_hid=128_num=16_dro=0.3_bet=0.98_wei=0.0.pth'
model_path_mix_full_new = '/home/srl/Desktop/eit-tracking/model/all_5fft_2025-01-13_14-25-15_lea=0.001_hid=64_num=16_dro=0.2_bet=0.999_mod=GAT_wei=0.0.pth'
model_path_mix_adj = '/home/srl/Desktop/eit-tracking/model/all-adj_gat_2024-12-20_15-16-20_lea=0.001_hid=128_num=8_dro=0.2_bet=0.98_mod=GAT_wei=0.0.pth'
model_path_8adj = '/home/srl/Desktop/eit-tracking/model/8adj_2024-12-15_21-46-26_lea=0.001_hid=64_bat=128_num=16_dro=0.1_bet=0.98_del=0.01_wei=0.001.pth'
model_path_5ful = '/home/srl/Desktop/eit-tracking/model/5mm_full_5fft_2024-12-19_13-57-15_lea=0.001_hid=64_num=16_dro=0.3_bet=0.999_mod=GAT_wei=0.0.pth'
model_path_5ful_new='/home/srl/Desktop/eit-tracking/model/5_5fft_2025-01-10_14-52-31_lea=0.002_hid=128_num=16_dro=0_bet=0.98_mod=GAT_wei=0.0.pth'
model_path_5adj = '/home/srl/Desktop/eit-tracking/model/5-adjecent_5fft-2layer_2024-12-17_14-57-03_lea=0.001_hid=128_bat=128_num=8_dro=0_bet=0.999_mod=GAT2LAYER_wei=0.0.pth'
model_path_8ful_new = '/home/srl/Desktop/eit-tracking/model/8_5fft_2025-01-10_14-51-07_lea=0.0_hid=128_num=16_dro=0.3_bet=0.98_mod=GAT_wei=0.0.pth'
model_path_8ful = '/home/srl/Desktop/eit-tracking/model/8mm_full_5fft_2024-12-19_13-55-31_lea=0.001_hid=128_num=8_dro=0.3_bet=0.98_mod=GAT_wei=0.0.pth'
model_path_1ful_new = '/home/srl/Desktop/eit-tracking/model/1_5fft-2layer_2025-01-10_14-53-35_lea=0.0_hid=128_num=8_dro=0.3_bet=0.98_mod=GAT2LAYER_wei=0.0.pth'
model_path_1ful ='/home/srl/Desktop/eit-tracking/model/1mm_full_5fft_2024-12-19_13-59-17_lea=0.001_hid=128_num=16_dro=0.3_bet=0.98_mod=GAT_wei=0.001.pth'


#############--------------------------New collected data Jan 2025--------------------------#####################
# Dictionary to store model paths
model_paths = {

    ('12mm_50hz', 'adjacent'): '/home/srl/Desktop/eit-tracking/models/adjacent_12mm_50hz_GAT2LAYER_2025-03-31_14-43.pth',
    ('12mm', 'fullscan'): '/home/srl/Desktop/eit-tracking/models/fullscan_12mm_GAT_2025-02-19_04-02.pth',
    ('12mm_50hz', 'fullscan'): '/home/srl/Desktop/eit-tracking/models/fullscan_12mm_50hz_GAT_2025-03-31_14-48.pth',
    ('12mm_new_first5', 'adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_12mm_new_first5_GAT2LAYER_2025-04-03_16-12.pth',
    ('12mm_new_first5', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_12mm_new_first5_GAT2LAYER_2025-04-03_16-08.pth',
    ('12mm_new_top5', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_12mm_new_top5_GAT2LAYER_2025-04-03_14-01.pth',
    ('10mm', 'fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_10mm_GAT_2025-02-24_11-57.pth',
    ('10mm', 'adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_10mm_GAT_2025-02-24_12-03.pth',
    ('10mm', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_10mm_GAT2LAYER_2025-02-24_12-08.pth',
    ('8mm', 'fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_8mm_GAT_2025-02-24_14-34.pth',
    ('8mm_new_top5', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_new_top5_GAT2LAYER_2025-04-03_15-15.pth',
    ('8mm_new_first5', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_new_first5_GAT2LAYER_2025-04-03_14-49.pth',
    ('8mm', 'adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_8mm_GAT_2025-02-24_14-16.pth',
    ('8mm', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_GAT2LAYER_2025-02-24_14-16.pth',
    ('8mm', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_GAT2LAYER_2025-02-24_14-16.pth',
    ('6mm', 'fullscan'): '/home/srl/Desktop/eit-tracking/models/fullscan_6mm_GAT_2025-02-24_14-33.pth',
    ('6mm', 'adjacent'): '/home/srl/Desktop/eit-tracking/models/adjacent_6mm_new_top5_GAT_2025-04-03_11-28.pth',
    ('6mm', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_GAT2LAYER_2025-04-03_16-05.pth',
    ('6mm_all_ma', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_all_ma_GAT_2025-03-27_14-49.pth',
    ('6mm_50hz', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_tracking_50hz_GAT_2025-03-28_17-21.pth',
    ('6mm_tracking_ma', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_tracking_ma_GAT2LAYER_2025-03-31_14-17.pth',
    ('6mm_new_first5', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_new_first5_GAT2LAYER_2025-04-03_14-31.pth',
    ('6mm_new_top5', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_new_top5_GAT2LAYER_2025-04-03_12-53.pth',	
    ('6mm_track', 'opposite'): '/home/srl/Desktop/eit-tracking/models/opposite_6mm_track_GAT2LAYER_2025-04-03_16-19.pth',	
    ('mix', 'fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_mix_GAT_2025-03-05_11-24.pth',
    ('mix', 'adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_mix_GAT_2025-03-05_12-10.pth',
    ('mix', 'opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_mix_50hz_GAT_2025-03-10_17-08.pth'}


model_path_apr={('6mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_6mm_GAT_first5_2025-04-07_16-20.pth',
    ('6mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_6mm_GAT2LAYER_first5_2025-04-07_16-22.pth',
    ('6mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_6mm_GAT_first5_2025-04-07_16-26.pth',
    ('8mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_8mm_GAT_first5_2025-04-07_16-29.pth',
    ('8mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_GAT2LAYER_first5_2025-04-07_16-31.pth', 
    ('8mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_8mm_GAT_first5_2025-04-07_16-35.pth',
    ('10mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_10mm_GAT_first5_2025-04-07_16-52.pth',
    ('10mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_10mm_GAT2LAYER_first5_2025-04-07_16-54.pth',
    ('10mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_10mm_GAT_first5_2025-04-07_16-59.pth',
    ('12mm','adjacent'):'/home/srl/Desktop/eit-tracking/models_apr/adjacent_12mm_GAT_first5_2025-04-24_14-15.pth',
    ('12mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_12mm_GAT2LAYER_first5_2025-04-07_17-02.pth',
    ('12mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_12mm_GAT2LAYER_first5_2025-04-07_17-07.pth'

}

model_path_lstm={('6mm','adjacent'):'/home/srl/Desktop/eit-tracking/models_lstm/adjacent_6mm_lstm_first5_2025-04-09_14-19.pth',
    ('6mm','opposite'):'/home/srl/Desktop/eit-tracking/models_lstm/opposite_6mm_lstm_first5_2025-04-09_14-21.pth',
    ('6mm','fullscan'):'/home/srl/Desktop/eit-tracking/models_lstm/fullscan_6mm_lstm_first5_2025-04-09_14-21.pth',
    ('8mm','adjacent'):'/home/srl/Desktop/eit-tracking/models_lstm/adjacent_8mm_lstm_first5_2025-04-09_14-24.pth',
    ('8mm','opposite'):'/home/srl/Desktop/eit-tracking/models_lstm/opposite_8mm_lstm_first5_2025-04-09_14-24.pth', 
    ('8mm','fullscan'):'/home/srl/Desktop/eit-tracking/models_lstm/fullscan_8mm_lstm_first5_2025-04-09_14-26.pth',
    ('10mm','adjacent'):'/home/srl/Desktop/eit-tracking/models_lstm/adjacent_10mm_lstm_first5_2025-04-09_14-30.pth',
    ('10mm','opposite'):'/home/srl/Desktop/eit-tracking/models_lstm/opposite_10mm_lstm_first5_2025-04-09_14-32.pth',
    ('10mm','fullscan'):'/home/srl/Desktop/eit-tracking/models_lstm/fullscan_10mm_lstm_first5_2025-04-09_14-33.pth',
    ('12mm','adjacent'):'/home/srl/Desktop/eit-tracking/models_lstm/adjacent_12mm_lstm_first5_2025-04-09_14-38.pth',
    ('12mm','opposite'):'/home/srl/Desktop/eit-tracking/models_lstm/opposite_12mm_lstm_first5_2025-04-09_14-38.pth',
    ('12mm','fullscan'):'/home/srl/Desktop/eit-tracking/models_lstm/fullscan_12mm_lstm_first5_2025-04-09_14-40.pth'

}


# # Define size and strategy
for size in ['6mm','8mm','10mm','12mm']:
    for strategy in ['adjacent','fullscan','opposite']:
        # for fft_selection in ['top5','first5']:
        fft_selection='first5'
        size = size
        strategy=strategy
        train_dataset_name=size
        train_obj_size=size
        test_obj_size=size

        plot_mode=''	# 'violin' or 'heatmap' or 'scatter'
        # print('plot mode:',plot_mode)

        test_mode='test'
        if test_mode=='single':
            plot_mode=None

        # Define the test object size
        # # Retrieve the correct model path
        model_path = model_path_apr.get((size, strategy), None)
        print('loading model: ', model_path)
        if model_path is None:
            raise ValueError(f"No model found for size '{size}' and strategy '{strategy}'")
        dist_list,desired_outputs = cal_dist(mode=plot_mode,fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy=strategy,model_path=model_path,test_mode=test_mode,model_type='')

        output_file=f'{test_obj_size}_{strategy}_test.csv'
#         if plot_mode=='violin':
#             directory='/home/srl/Desktop/eit-tracking/figures/violin_data/'
#             os.makedirs(directory, exist_ok=True)
#             q1 = np.percentile(dist_list, 25)  # 25th percentile
#             q2 = np.percentile(dist_list, 50)  # 50th percentile (median)
#             q3 = np.percentile(dist_list, 75)  # 75th percentile
#             plt.figure(figsize=(6, 4))
#             sns.violinplot(y=dist_list, inner="quartile", color="skyblue")  # Use `y=data` for vertical orientation
#             sns.stripplot(y=dist_list, color="black", alpha=0.5, jitter=True)
#             # Annotate the quartile values on the plot
#             plt.text(0.2, q1, f"Q1: {q1:.2f}", color="blue", fontsize=10)
#             plt.text(0.2, q2, f"Median: {q2:.2f}", color="green", fontsize=10)
#             plt.text(0.2, q3, f"Q3: {q3:.2f}", color="red", fontsize=10)

#             # Add labels and title
#             plt.ylabel('Values')
#             plt.title(f'Distance Distribution of {size} {strategy} test on {test_obj_size}')
#             plt.savefig(directory+f'violin_plot_{size}_{strategy}_test_on_{test_obj_size}.svg')
#             plt.savefig(directory+f'violin_plot_{size}_{strategy}_test_on_{test_obj_size}.png')

#         elif plot_mode=='heatmap':
#             directory='/home/srl/Desktop/eit-tracking/figures/heatmap_data_new/'
#             os.makedirs(directory, exist_ok=True)
#             # Convert list to DataFrame
#             # Convert to NumPy arrays
#             data = np.array(desired_outputs)
#             x_true,y_true,x, y, error = data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]

#             # Create heatmap using tricontourf
#             # Create figure and axes
#             fig, ax = plt.subplots(figsize=(6,4))

#             # ax = plt.figure(figsize=(6, 5))
#             cmap_type = "plasma_r"
#             # cmap_type = "viridis_r"
#             # cmap_type = "coolwarm"
#             # Create a circle with center at (0.5, 0.5) and radius 0.3
#             circle = Circle((0,0), 30, fill=False, color='grey', linewidth=4, linestyle='dashed')
#             # Add the circle to the axes
#             norm_linear = mcolors.Normalize(vmin=0, vmax=36.9)
#             # heatmap = plt.imshow(data, cmap='viridis', vmin=0, vmax=20)

#             # contour = plt.tricontourf(x_true, y_true, error,levels=100, cmap=cmap_type) 
#             contour = plt.tricontourf(x_true, y_true, error,levels=100, cmap=cmap_type, norm=norm_linear) 
#             # ax.add_patch(circle)
#             cbar = plt.colorbar(contour)
#             num_ticks = 5  # Number of ticks you want
#             ticks = np.linspace(0, 36, num_ticks)

#             cbar.set_ticks(ticks)

#             # plt.colorbar(contour, label="Error Value")
#             # plt.scatter(x, y, alpha=0.1,color='black', marker="o", label="Data Points")  # Mark data points
#             plt.xlabel("X Position")
#             plt.ylabel("Y Position")
#             plt.xlim(-33, 33)
#             plt.ylim(-33, 33)
#             plt.title(f"Heatmap of Distances Error for {test_obj_size} {strategy}")
#             plt.legend()
#             plt.grid(True)
#             ax.set_aspect('equal')
#             plt.savefig(directory+f'heatmap_{cmap_type}_{test_obj_size}_{strategy}_alldata.png')
#             plt.savefig(directory+f'heatmap_{cmap_type}_{test_obj_size}_{strategy}_alldata.svg')
#         elif plot_mode=='scatter':
#             directory='/home/srl/Desktop/eit-tracking/figures/scatter_data/'
#             os.makedirs(directory, exist_ok=True)
#             # Convert list to DataFrame
#             # Convert to NumPy arrays
#             data = np.array(desired_outputs)
#             x_true,y_true,x, y, error = data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]
#             # Compute pairwise Euclidean distances
#             distances = pdist(np.array([x_true,y_true]), metric='euclidean')
#             # Compute the average distance
#             min_distance = np.min(distances)
#             # print('min distance:',min_distance)

#             # distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
#             # # Compute the average distance
#             # avg_distance = np.mean(distances)
#             # print('average distance of predicted points:',avg_distance)
#             # Create scatter plot
#             # Create figure and axes
#             fig, ax = plt.subplots(figsize=(8,4))
#             plt.scatter(x_true,y_true, alpha=0.8,marker="o",color='red', label='True Position')

#             plt.scatter(x, y, alpha=0.5,color='black', marker="o", label="Predicted Value")  # Mark data points
#             # # Draw error vectors
#             for i in range(len(x_true)):
#                 plt.arrow(x_true[i], y_true[i], x[i] - x_true[i], y[i] - y_true[i], color='grey', alpha=0.5, head_width=0.5)

#             plt.xlabel("X Position")    
#             plt.ylabel("Y Position")
#             plt.xlim(-40, 40)
#             plt.ylim(-40, 40)
#             plt.title(f"Scatter Plot of Predicted Points for {train_obj_size} {strategy}")
#             plt.legend()
#             plt.grid(True)
#             ax.set_aspect('equal')
#             plt.savefig(directory+f'scatter_new_{train_obj_size}_{strategy}_{test_obj_size}.png')
#             plt.savefig(directory+f'scatter_new_{train_obj_size}_{strategy}_{test_obj_size}.svg')


        # with open("/home/srl/Desktop/eit-tracking/outputs_csv_final/"+output_file, "w", newline="") as file:
        #     header=['gt_x','gt_y','pred_x','pred_y','Distance']
        #     writer = csv.writer(file)
        #     writer.writerow(header)
        #     writer.writerows(desired_outputs)  # Writes each sub-list as a row


