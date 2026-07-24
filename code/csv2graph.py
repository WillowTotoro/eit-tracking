from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os
import torch
from tqdm import tqdm
from collections import defaultdict
import pickle
from torch_geometric.data import Data
import warnings
from convert_tdms import convert_tdms_files_in_folder
# Suppress FutureWarning messages
warnings.simplefilter(action='ignore', category=FutureWarning)

# Function to extract the leading number from the file/folder name
def extract_leading_number(name):
    try:
        return int(name.split('_')[0])  # Extract the first number and convert to int
    except ValueError:
        return float('inf')  # Push invalid names to the end


def fft_features(data,fft_selection,target_freq=50):
    sampling_rate = 500  # Samples per second
    n_points = data.shape[0]
    freq_list = []
    for col in range(data.shape[1]):
        # Perform FFT on the column
        signal = data.iloc[:, col]
        frequencies = np.fft.fftfreq(len(signal), d=1/sampling_rate)
        fft_result = np.fft.fft(signal)
        amplitudes = np.abs(fft_result)  # Get amplitude
        half_idx = len(signal) // 2
        amplitudes = amplitudes[:half_idx]
        # print(len(amplitudes))
        frequencies = frequencies[:half_idx]
        # Get the indices of the first 5 amplitudes
        idx = np.argmin(np.abs(frequencies - target_freq))
        first_five_amp=amplitudes[:5]
        # amplitude_at_50 = np.abs(amplitudes[idx])
        # first_indices = fft_result[::5]
                # Sort the amplitudes in descending order and get the top five
        top_five_indices = np.argsort(amplitudes)[-5:][::-1]  # Get indices of the top 5 amplitudes
        top_five_amp = amplitudes[top_five_indices]  # Get the top 5 amplitudes
        if fft_selection == 'first5':
            freq_list.append(first_five_amp)
        if fft_selection == 'top5':
            freq_list.append(top_five_amp)
    return freq_list

def save_as_pickle(my_list, filename='list.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(my_list, f)

def moving_average(data, window=3):
    """
    Compute element-wise moving average across the first dimension (53 elements) of a 4D list.

    Args:
        data (list of list of lists): Input data of shape (53, 8, 16, 5).
        window (int): Window size for the moving average.

    Returns:
        list of list of lists: Smoothed data with shape (53, 8, 16, 5).
    """
    data_array = np.array(data)  # Convert to NumPy array of shape (53, 8, 16, 5)
    # print('cal_moving',data_array.shape)
    smoothed_data = []
    for i in range(len(data_array)):  # Iterate over 53 time steps
        start_idx = max(0, i - window + 1)  # Define moving window range
        smoothed_step = np.mean(data_array[start_idx:i+1], axis=0)  # Compute mean over window
        smoothed_data.append(smoothed_step.tolist())  # Convert to list
    # print('moving average',np.array(smoothed_data).shape)
    return smoothed_data

def load_data_from_folder(folder_path, strategy,obj_size,fft_selection):
    feature_list, edges_list, labels_list = [], [], []
    # Get a count of all CSV files in all subfolders for the progress bar
    total_files = sum([len([f for f in os.listdir(os.path.join(folder_path, folder)) if f.endswith(".csv")])
                       for folder in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, folder))])
    
    # Use tqdm to create a progress bar
    with tqdm(total=total_files, desc="Processing Files") as pbar:
        for folder in os.listdir(folder_path):
            # print(folder)
            # sequence_number = folder.split('_')[0]
            x, y = folder.split('_')[1].split(",")
            # x, y = folder.split(",")
            label = (round(float(x), 4), round(float(y), 4))
            label_dir = os.path.join(folder_path, folder)
            measurements = []
            if os.path.isdir(label_dir):
                for file_name in os.listdir(label_dir):
                    if file_name.endswith(".csv"):
                        file_path = os.path.join(label_dir, file_name)
                        # Read the measurement file
                        df = pd.read_csv(file_path)
                        # Append the data to the list
                        measurements.append(df)
                    # Combine all measurements under the same data point
                if measurements:
                    mean_df = pd.concat(measurements).groupby(level=0).mean()
                    feature, edge = csv2graph(mean_df,strategy,fft_selection)
                    feature_list.append(feature)
                    edges_list.append(edge)
                    labels_list.append(label)
                # Update progress bar for each file processed
                pbar.update(1)
    output_folder_path = '/home/srl/Desktop/eit-tracking/gen_graph_data/'
    os.makedirs(output_folder_path, exist_ok=True)
    save_as_pickle(feature_list, output_folder_path + obj_size + '_features_' + strategy+'_' +fft_selection+ '.pkl')
    save_as_pickle(edges_list, output_folder_path + obj_size + '_edges_' + strategy +'_'+fft_selection  + '.pkl')
    save_as_pickle(labels_list, output_folder_path + obj_size + '_labels_' + strategy+'_' +fft_selection + '.pkl')
    print(f'saving file to {output_folder_path} {obj_size}_features_{strategy}.pkl')
    # torch.save(graph_list, "graph_list.pt")
    return feature_list, edges_list, labels_list

def load_data_from_folder_moving_average(folder_path, strategy,obj_size):
    feature_list, edges_list, labels_list = [], [], []
    # Get a count of all CSV files in all subfolders for the progress bar
    total_files = sum([len([f for f in os.listdir(os.path.join(folder_path, folder)) if f.endswith(".csv")])
                       for folder in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, folder))])
    all_folders = os.listdir(folder_path)
    # Use tqdm to create a progress bar
    with tqdm(total=total_files, desc="Processing Files") as pbar:
        # Sort folders numerically based on the leading number
        sorted_folders = sorted(all_folders, key=extract_leading_number)
        for folder in sorted_folders:
            sequence_number = folder.split('_')[0]
            x, y = folder.split('_')[1].split(",")
            label = (round(float(x), 4), round(float(y), 4))
            label_dir = os.path.join(folder_path, folder)
            measurements = []
            if os.path.isdir(label_dir):
                for file_name in os.listdir(label_dir):
                    if file_name.endswith(".csv"):
                        file_path = os.path.join(label_dir, file_name)
                        # Read the measurement file
                        df = pd.read_csv(file_path)
                        # Append the data to the list
                        measurements.append(df)
                        # Combine all measurements under the same data point
                        measurements=pd.concat(measurements)
                        feature, edge = csv2graph(measurements,strategy)
                        feature_list.append(feature)
                        edges_list.append(edge)
                        labels_list.append(label)
                    # Update progress bar for each file processed
                pbar.update(1)
    feature_list = moving_average(feature_list)
    print("Saving data as pickle files...")
    output_folder_path = '/home/srl/Desktop/eit-tracking/graph_data/'
    save_as_pickle(feature_list, output_folder_path + obj_size + '_features_' + strategy  + '.pkl')
    save_as_pickle(edges_list, output_folder_path + obj_size + '_edges_' + strategy  + '.pkl')
    save_as_pickle(labels_list, output_folder_path + obj_size + '_labels_' + strategy  + '.pkl')
    # torch.save(graph_list, "graph_list.pt")
    return feature_list, edges_list, labels_list


def process_trajectory_folders(base_path, strategy,obj_size,window=5):
    """Process each trajectory folder and compute moving averages."""
    all_trajectories, edges_list, labels_list = [], [], []
    total_files = sum([len([f for f in os.listdir(os.path.join(base_path, folder)) if f.endswith(".csv")])
                       for folder in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, folder))])

    # Iterate over each folder in the directory
    for folder_name in tqdm(os.listdir(base_path), desc="Processing Trajectories"):
        folder_path = os.path.join(base_path, folder_name)
        feature_list = []
        for folder in sorted(os.listdir(folder_path),key=extract_leading_number):
            sequence_number = folder.split('_')[0]
            x, y = folder.split('_')[1].split(",")
            label = (round(float(x), 4), round(float(y), 4))
            label_dir = os.path.join(folder_path, folder)
            measurements = []
            if os.path.isdir(label_dir):
                for file_name in os.listdir(label_dir):
                    if file_name.endswith(".csv"):
                        file_path = os.path.join(label_dir, file_name)
                        # Read the measurement file
                        df = pd.read_csv(file_path)
                        # Append the data to the list
                        measurements.append(df)
                        # Combine all measurements under the same data point
                        measurements=pd.concat(measurements)
                        feature, edge = csv2graph(measurements,strategy)
                        feature_list.append(feature)
                        edges_list.append(edge)
                        labels_list.append(label)
                    # Update progress bar for each file processed
        # feature_list = moving_average(feature_list)
        all_trajectories.extend(feature_list)
    # print(len(all_trajectories))
    print("Saving data as pickle files...")
    output_folder_path = '/home/srl/Desktop/eit-tracking/graph_data_apr/'
    save_as_pickle(all_trajectories, output_folder_path + obj_size + '_features_' + strategy  + '.pkl')
    save_as_pickle(edges_list, output_folder_path + obj_size + '_edges_' + strategy  + '.pkl')
    save_as_pickle(labels_list, output_folder_path + obj_size + '_labels_' + strategy  + '.pkl')

    return all_trajectories, edges_list, labels_list


def csv2graph(data,strategy,fft_selection):
    pattern_size = 40
    # Step 1: Trim the dataset to the first 4800 rows
    if strategy == 'fullscan':
        num_patterns = 120
        first_column = data.iloc[:, 0]  # Access the first column
        rounded_column = first_column.round(decimals=2)  # Round the values to 2 decimal places
        starting_point = rounded_column[rounded_column == 0].index[0]  # Find first zero value
        data_trimmed = data.iloc[starting_point:num_patterns*40+starting_point, :]
        data_trimmed = data_trimmed.iloc[:, :16]
    elif strategy == 'adjacent':
        num_patterns = 16
        first_column = data.iloc[:, 0]  # Access the first column
        rounded_column = first_column.round(decimals=2)  # Round the values to 2 decimal places
        starting_point = rounded_column[rounded_column == 0].index[0]  # Find first zero value
        data_trimmed = data.iloc[starting_point:num_patterns*40+starting_point, :]
        data_trimmed = data_trimmed.iloc[:, :16]
    elif strategy == 'opposite':
        num_patterns = 8
        first_column = data.iloc[:, 0]  # Access the first column
        rounded_column = first_column.round(decimals=2)  # Round the values to 2 decimal places
        starting_point = rounded_column[rounded_column == 0].index[0]  # Find first zero value
        data_trimmed = data.iloc[starting_point:num_patterns*40+starting_point, :]
        data_trimmed = data_trimmed.iloc[:, :16]
    
    # Step 2: Split the data into number of patterns, each with 40 rows
    patterns = np.array_split(data_trimmed, num_patterns)
    features = patterns
    features = []
    for pattern in patterns:
        pattern = fft_features(pattern,fft_selection)
        features.append(pattern)
    
    if strategy == 'fullscan':
        nodes = [[i, j] for i in range(16) for j in range(i + 1, 16) if i !=j ]
    elif strategy == 'adjacent':
        nodes = [[i, i+1] for i in range(15)]
        nodes.append([15,0])
    elif strategy == 'opposite':
        nodes = [[i, i+8] for i in range(8)]
    # Step 3: Create a graph with nodes and edges

    # Check if the number of features matches the number of nodes
    if len(features) != len(nodes):
        raise ValueError("The number of features does not match the number of nodes.")
    edge_set = set()
    related_pairs = []
    for i in range(len(nodes)):
        pair = nodes[i]
        electro_one = pair[0]
        electro_two = pair[1]
        temp_edge = []
        for j in [electro_one+1,electro_one,electro_one-1]:
            j = j % 16
            for k in [electro_two+1,electro_two,electro_two-1]:
                k = k % 16
                if [j,k] != pair and [k,j] != pair and j!= k:
                     temp_edge.append([j,k])
        related_pairs_loc = [nodes.index(related) if related in nodes 
                             else None for related in temp_edge]
        related_nodes_loc = {tuple(sorted((i,loc))) for loc in related_pairs_loc if loc is not None}
        edge_set.update(related_nodes_loc)
    edges = list(edge_set)
    return features,edges

if __name__ == '__main__':

    # Path of the folder containing all the subfolders
    tdms_folder = r"/home/srl/Desktop/eit-tracking/Dataset/20250321_data/Opposite_6mm_model"
    csv_output_folder = r'/home/srl/Desktop/eit-tracking/Dataset/Converted_AutoDataset_6mm_opposite_gen'
    os.makedirs(csv_output_folder, exist_ok=True)
    # # Convert .tdms files to .csv while maintaining the folder structure
    convert_tdms_files_in_folder(tdms_folder, csv_output_folder)
    print("TDMS to CSV Conversion completed.")

    # path='/home/srl/Desktop/eit-tracking/Dataset/Opposite_circle_6mm_march'
    # path_square = '/home/srl/Desktop/eit-tracking/Dataset/Converted_Trajectory_adjacent_square_45'
    # path_adjacent='/home/srl/Desktop/eit-tracking/Dataset/Converted_AutoDataset_6mm_adjacent'
    # path_fullscan='/home/srl/Desktop/eit-tracking/Dataset/Converted_AutoDataset_6mm_fullscan'
    # csv_output_folder = r"/home/srl/Desktop/eit-tracking/Dataset/Converted_adjacent_6mm_036"
    load_data_from_folder(csv_output_folder,strategy='opposite',obj_size='6mm',fft_selection='first5')
