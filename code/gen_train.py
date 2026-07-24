import torch
from datetime import datetime
import pickle
from utils import normalize_features
import torch.nn as nn
from sklearn.model_selection import train_test_split,KFold
from csv2graph import load_data_from_folder
from torch_geometric.loader import DataLoader  # Use PyTorch Geometric's DataLoader
from torchvision.utils import save_image
import os
from utils_gen import GNNToImage,Generator, Discriminator,CustomGraphImageDataset,TwoLayerGAT,MultiTaskDiscriminator,VQVAE2Model
from pytorch_msssim import ssim
import numpy as np

def train_gan(size,strategy,train_dataset_name,fft_selection,
                                   epochs=100):
    img_saving_path ="/home/srl/Desktop/eit-tracking/gen_image_results"
    os.makedirs(img_saving_path, exist_ok=True)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    # Get current time and format it as a string
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M")
    

    
    num_features = 80
    num_classes = 2
    hidden_channels = 128
    image_size = 256
    ###load GNN model
    gnn_model = TwoLayerGAT(hidden_channels=hidden_channels,num_classes=num_classes,num_features=num_features).to(device)
    generator = VQVAE2Model(embedding_dim=hidden_channels).to(device)
    # generator = GNNToImage(node_dim=num_features, 
    #                    hidden_dim=hidden_channels, image_size=image_size).to(device)
    # discriminator  = Discriminator(image_size=image_size).to(device)
    bce = nn.BCELoss()
    opt_G = torch.optim.Adam(generator.parameters(), lr=1e-4)
    # opt_D = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    pixelwise_loss_fn = nn.MSELoss()  # or nn.MSELoss()
    location_loss_fn = nn.MSELoss()
    #Load data from folder
    # Define the model name
    graph_data_path = '/home/srl/Desktop/eit-tracking/gen_graph_data/'
    
    edge = pickle.load(open(graph_data_path+str(train_dataset_name)+"_edges_"+ strategy+'_' +fft_selection+ ".pkl", "rb"))
    node_features = pickle.load(open(graph_data_path+str(train_dataset_name)+"_features_"+strategy+'_' +fft_selection+".pkl", "rb"))
    target = pickle.load(open(graph_data_path+str(train_dataset_name)+"_labels_"+strategy+'_' +fft_selection+".pkl", "rb"))
    #Data Normalization
    node_features,_ = normalize_features(node_features,type='node')
    target,_ = normalize_features(target,type='target')
        
    image_data_path = '/home/srl/Desktop/eit-tracking/gen_image_data/'

    images_list = torch.load(image_data_path+str(train_dataset_name)+'_'+strategy+'_images_256_masked.pt')
    dataset = CustomGraphImageDataset(image_list=images_list,edge_index=edge, node_features=node_features, target=target)
    # # Split the dataset into train, validation, and test sets
    train_indices, temp_dataset = train_test_split(range(len(dataset)), test_size=0.1, random_state=0)
    val_indices, test_indices = train_test_split(temp_dataset, test_size=0.5, random_state=0)
    train_dataset = dataset[train_indices]
    val_dataset = dataset[val_indices]
    test_dataset = dataset[test_indices]
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)


    for epoch in range(epochs):
        for batch in train_loader:
            graphs = batch.to(device)
            node, edge, batch_item, target = graphs.x, graphs.edge_index, graphs.batch, graphs.y
            real_images = batch.image.unsqueeze(1).to(device)  # shape: [B, 1, 64, 64]
            target = torch.as_tensor(np.array(target)).to(device)
            
            # # =========================
            # # === Train VQ VAE ========
            # # =========================

            
            cond_vec = gnn_model(node, edge,batch_item)  # [B, 128]
            print(cond_vec.shape)
            # Forward pass with conditioning
            recon, vq_loss = generator(cond_vec)
            recon_loss = pixelwise_loss_fn(recon, real_images)
            loss = recon_loss + vq_loss

            opt_G.zero_grad()
            loss.backward()
            opt_G.step()


            # # =========================
            # # === Train Discriminator
            # # =========================
            # opt_D.zero_grad()

            # # Fake images (detach so D doesn't update G)
            # with torch.no_grad():
            #     fake_images,pred_locations = generator(node, edge, batch_item)
            # # print(real_images.shape)
            # pred_real = discriminator(real_images)  # shape [B, 1]
            # pred_fake = discriminator(fake_images.detach())

            # real_labels = torch.ones_like(pred_real)
            # fake_labels = torch.zeros_like(pred_fake)

            # loss_D_real = bce(pred_real, real_labels)
            # loss_D_fake = bce(pred_fake, fake_labels)
            # loss_D = 0.5 * (loss_D_real + loss_D_fake)
            # loss_D.backward()
            # opt_D.step()

            # # =========================
            # # === Train Generator
            # # =========================
            # opt_G.zero_grad()

            # # Forward again to generate new fake images for G
            # fake_images,pred_locations = generator(node, edge, batch_item)
            # pred_fake = discriminator(fake_images)

            # # Generator wants D to think fake is real
            
            # # Pixel-wise loss
            # # Rescale images from [-1, 1] to [0, 1]
            # real_images_01 = (real_images + 1) / 2
            # fake_images_01 = (fake_images + 1) / 2  
            # # Compute SSIM loss
            # ssim_loss = 1 - ssim(fake_images_01, real_images_01, data_range=1.0, size_average=True)
            # coordinate_loss = location_loss_fn(pred_locations, target.float())
            # loss_pixel = pixelwise_loss_fn(fake_images, real_images)

            # lambda_pixel = 100
            # lambda_loc = 10
            # loss_adv = bce(pred_fake, torch.ones_like(pred_fake))
            
            # loss_G = loss_adv + lambda_pixel * loss_pixel + lambda_loc*coordinate_loss

            # loss_G.backward()
            # opt_G.step()
            
        # ✅ Save fake images at the end of each epoch
        with torch.no_grad():
            if epoch % 10 == 0:
                print(epoch)
                fake_images, vq_loss = Generator(real_images, cond_vec)
                real_images = real_images[:16]
                fake_images = fake_images[:16]  # Select first 16 images for grid
                # save_image(fake_images, img_saving_path+f"/epoch_{epoch:03d}_masked.png", nrow=4, normalize=True)
        
                # Interleave real and fake images to get [real1, fake1, real2, fake2, ..., real16, fake16]
                combined = torch.stack([real_images, fake_images], dim=1).view(-1, *real_images.shape[1:])
    
                # Save grid: 16 pairs means 32 images, save in rows of 8 (so 4 rows)
                save_image(combined, img_saving_path + f"/epoch_{epoch:03d}_real_vs_fake_16.png", nrow=8, normalize=True)

        print(f"[{epoch+1}/{epochs}] Loss_G: {loss.item():.4f}")

if __name__ == '__main__':

    size = '6mm'
    strategy='opposite'
    train_dataset_name=size
    fft_selection='first5'
    # csv_output_folder = '/home/srl/Desktop/eit-tracking/Dataset/Converted_AutoDataset_12mm_adjacent'
    # # csv_output_folder = r'/home/srl/Desktop/eit-tracking/Dataset/Converted_AutoDataset_'+str(size)+'_'+str(strategy)
    # load_pretrained_model=False
    # load_data_from_folder(csv_output_folder,strategy=strategy,obj_size=train_dataset_name,fft_selection=fft_selection)
    # pretrain_model_path = '/home/srl/Desktop/eit-tracking/models/opposite_6mm_model_GAT2LAYER_2025-03-28_17-35.pth'
    train_gan(size=size,strategy=strategy,fft_selection=fft_selection,train_dataset_name=train_dataset_name)	
    print(f'Training {train_dataset_name} with strategy {strategy} is finished')