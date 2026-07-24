import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eit_test import cal_dist
import os
from matplotlib.lines import Line2D

# Load the data
# Dictionary to store model paths
# model_paths = {
#     ('12mm', 'fullscan'): '/home/srl/Desktop/eit-tracking/model/fullscan_12mm_GAT_2025-02-19_04-02.pth',
#     ('12mm', 'adjacent'): '/home/srl/Desktop/eit-tracking/model/adjacent_12mm_GAT2LAYER_2025-02-14_03-20.pth',
#     ('12mm', 'opposite'): '/home/srl/Desktop/eit-tracking/model/opposite_12mm_GAT2LAYER_2025-02-24_11-53.pth',
#     ('10mm', 'fullscan'):'/home/srl/Desktop/eit-tracking/model/fullscan_10mm_GAT_2025-02-24_11-57.pth',
#     ('10mm', 'adjacent'):'/home/srl/Desktop/eit-tracking/model/adjacent_10mm_GAT_2025-02-24_12-03.pth',
#     ('10mm', 'opposite'):'/home/srl/Desktop/eit-tracking/model/opposite_10mm_GAT2LAYER_2025-02-24_12-08.pth',
#     ('8mm', 'fullscan'):'/home/srl/Desktop/eit-tracking/model/fullscan_8mm_GAT_2025-02-24_14-34.pth',
#     ('8mm', 'adjacent'):'/home/srl/Desktop/eit-tracking/model/adjacent_8mm_GAT_2025-02-24_14-16.pth',
#     ('8mm', 'opposite'):'/home/srl/Desktop/eit-tracking/model/opposite_8mm_GAT2LAYER_2025-02-24_14-16.pth',
#     ('6mm', 'fullscan'): '/home/srl/Desktop/eit-tracking/model/fullscan_6mm_GAT_2025-02-24_14-33.pth',
#     ('6mm', 'adjacent'): '/home/srl/Desktop/eit-tracking/model/adjacent_6mm_GAT_2025-02-20_03-16.pth',
#     ('6mm', 'opposite'): '/home/srl/Desktop/eit-tracking/model/opposite_6mm_GAT2LAYER_2025-02-24_14-17.pth',	
# }
model_path_apr={('6mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_6mm_GAT_first5_2025-04-07_16-20.pth',
    ('6mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_6mm_GAT2LAYER_first5_2025-04-07_16-22.pth',
    ('6mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_6mm_GAT_first5_2025-04-07_16-26.pth',
    ('8mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_8mm_GAT_first5_2025-04-07_16-29.pth',
    ('8mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_8mm_GAT2LAYER_first5_2025-04-07_16-31.pth', 
    ('8mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_8mm_GAT_first5_2025-04-07_16-35.pth',
    ('10mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_10mm_GAT_first5_2025-04-07_16-52.pth',
    ('10mm','opposite'):'/home/srl/Desktop/eit-tracking/models/opposite_10mm_GAT2LAYER_first5_2025-04-07_16-54.pth',
    ('10mm','fullscan'):'/home/srl/Desktop/eit-tracking/models/fullscan_10mm_GAT_first5_2025-04-07_16-59.pth',
    ('12mm','adjacent'):'/home/srl/Desktop/eit-tracking/models/adjacent_12mm_GAT2LAYER_first5_2025-04-07_17-01.pth',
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

# Define size and strategy
fft_selection='first5'
size = '12mm'
# strategy=strategy
train_dataset_name=size
train_obj_size=size
test_obj_size=size
plot='box'
# print('plot mode:',plot_mode)
test_mode='test'
# Define the test object size
# # Retrieve the correct model path
# dist_list,desired_outputs = cal_dist(mode=plot_mode,fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy=strategy,model_path=model_path,test_mode=test_mode)


# Define the plot type
if plot=='volin':
    directory='/home/srl/Desktop/eit-tracking/figures/violin_apr/'
    os.makedirs(directory, exist_ok=True)

# Retrieve the correct model path
    model_path_fullscan = model_path_apr.get((size, 'fullscan'), None)
    model_path_adjacent = model_path_apr.get((size, 'adjacent'), None)
    model_path_opposite = model_path_apr.get((size, 'opposite'), None)

    # Plot the data
    dist_fullscan,_ = cal_dist(mode='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy=strategy,model_path=model_path,test_mode=test_mode)
    dist_adjacent,_ = cal_dist(mode='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy=strategy,model_path=model_path,test_mode=test_mode)
    dist_opposite,_ = cal_dist(mode='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy=strategy,model_path=model_path,test_mode=test_mode)

    dist_fullscan,_ = cal_dist(mode='',test_obj_size=test_obj_size,train_obj_size=size,size=size,strategy='fullscan',model_path=model_path_fullscan,test_mode=test_mode)
    dist_adjacent,_ = cal_dist(mode='',test_obj_size=test_obj_size,train_obj_size=size,size=size,strategy='adjacent',model_path=model_path_adjacent,test_mode=test_mode)
    dist_opposite,_ = cal_dist(mode='',test_obj_size=test_obj_size,train_obj_size=size,size=size,strategy='opposite',model_path=model_path_opposite,test_mode=test_mode)
    # Find the minimum length
    dataset_len = min(len(dist_fullscan), len(dist_adjacent), len(dist_opposite))

    # Truncate all datasets to the same length
    dist_fullscan = dist_fullscan[:dataset_len]
    dist_adjacent = dist_adjacent[:dataset_len]
    dist_opposite = dist_opposite[:dataset_len]

    # Combine the data into a single dataset
    data = np.concatenate([dist_fullscan, dist_adjacent, dist_opposite])

    # Define the group labels
    groups = ['fullscan'] * dataset_len + ['adjacent'] * dataset_len + ['opposite'] * dataset_len
    hue = ['fullscan'] * dataset_len + ['adjacent'] * dataset_len + ['opposite'] * dataset_len	
    # Create the plot
    plt.figure(figsize=(7,5))

    # Define custom colors for the violins
    violin_palette = {"fullscan": "#1f77b4", "adjacent": "#ff7f0e", "opposite": "#2ca02c"}
    # Define contrasting colors for the stripplot points
    strip_palette = {"fullscan": "darkblue", "adjacent": "darkred", "opposite": "darkgreen"}

    sns.boxplot(x=data, y=groups, palette=violin_palette, fill=False,saturation=0.5, width=0.6, fliersize=3)

    # Remove the violin plot specific legend creation and adjust the title
    plt.title(f'Box plot with Points {size}')

elif plot=='line':
    # Sample data (you can replace these with your actual data points)
    median_distance = [
        [9.32,9.09, 8.84, 8.59,6.4],   # fullscan set 6mm,8mm,10mm,12mm,mix
        [5.32, 5.42, 4.28,3.74,3.81],   # adjacent set
        [3.29, 5.93,4.34,4.86,4.59],   # opposite set
    ]

    # X-axis labels for sizes
    x_labels = ['6mm', '8mm', '10mm', '12mm', 'Mix']

    # Create the plot
    plt.figure(figsize=(10, 6))

    # Plot each data set with a different color and style
    colors = ['blue', 'red', 'green']
    labels = ['Fullscan Set', 'Adjacent Set', 'Opposite Set']
    markers = ['o', 's', '^']

    for i, dataset in enumerate(median_distance):
        plt.plot(x_labels, dataset, 
                color=colors[i], 
                marker=markers[i], 
                label=labels[i],
                linewidth=2,
                markersize=8)

    plt.title('Median Distance Across Different Sizes', fontsize=14)
    plt.xlabel('Size', fontsize=12)
    plt.ylabel('Median Distance', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    # Adjust layout and display
    plt.tight_layout()
    plt.savefig(f'figures/line_chart_{size}.png', dpi=300)

elif plot =='radar':
        # Sample data (you can replace these with your actual data points)
    # median_distance = [
    #     [9.32,9.09, 8.84, 8.59,6.4],   # fullscan set: 6mm,8mm,10mm,12mm,mix
    #     [5.32, 5.09, 3.91,3.41,4.26],   # adjacent set: 6mm,8mm,10mm,12mm,mix
    #     [2.61, 4.10,3.74,3.33,3.44],   # opposite set: 6mm,8mm,10mm,12mm,mix
    # ]#200 data points

    median_distance = [
        [9.32,9.09, 8.84, 8.59,6.4],   # fullscan set: 6mm,8mm,10mm,12mm,mix
        [5.32, 5.09, 3.91,3.41,4.26],   # adjacent set: 6mm,8mm,10mm,12mm,mix
        [2.20, 4.71,3.74,3.33,3.44],   # opposite set: 6mm,8mm,10mm,12mm,mix
    ]#100 data points


    # def normalize_error(data):
    #     # Find the maximum value in the entire dataset
    #     max_val = max(max(row) for row in data)
        
    #     # Invert and scale
    #     normalized = []
    #     for row in data:
    #         normalized_row = [max_val - val + 1 for val in row]
    #         normalized.append(normalized_row)
    
    #     return normalized

    # # Normalize the data
    # median_distance  = normalize_error(median_distance)

    # X-axis labels for sizes
    x_labels = ['6mm', '8mm', '10mm', '12mm', 'Mix']

    # Create the radar chart
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

    # Angles for each size
    angles = np.linspace(0, 2*np.pi, len(x_labels), endpoint=False)

    # Close the plot by appending the first value to the end of each dataset
    colors = ['#1565c0', '#2e7d32', '#d32f2f']
    labels = ['Fullscan', 'Adjacent', 'Opposite']

    for i, dataset in enumerate(median_distance):
        values = dataset + [dataset[0]]
        angles_plot = np.concatenate((angles, [angles[0]]))
        
        ax.plot(angles_plot, values, 'o-', linewidth=2, label=labels[i], color=colors[i])
        ax.fill(angles_plot, values, alpha=0.25, color=colors[i])

    ax.set_thetagrids(angles * 180/np.pi, x_labels)
    ax.set_title('Median Distance - Radar Chart', fontsize=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(f'figures/radar_chart_{size}.png', dpi=300)

elif plot == 'box':
    directory='/home/srl/Desktop/eit-tracking/figures/box_plot/'
    os.makedirs(directory, exist_ok=True)

# Retrieve the correct model path
    model_path_fullscan = model_path_apr.get((size, 'fullscan'), None)
    model_path_adjacent = model_path_apr.get((size, 'adjacent'), None)
    model_path_opposite = model_path_apr.get((size, 'opposite'), None)
    
    model_path_fullscan_lstm = model_path_lstm.get((size, 'fullscan'), None)
    model_path_adjacent_lstm = model_path_lstm.get((size, 'adjacent'), None)
    model_path_opposite_lstm = model_path_lstm.get((size, 'opposite'), None)


    # Plot the data
    dist_fullscan,_ = cal_dist(mode='',model_type='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy='fullscan',model_path=model_path_fullscan,test_mode=test_mode)
    dist_adjacent,_ = cal_dist(mode='',model_type='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy='adjacent',model_path=model_path_adjacent,test_mode=test_mode)
    dist_opposite,_ = cal_dist(mode='',model_type='',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,size=size,strategy='opposite',model_path=model_path_opposite,test_mode=test_mode)
    
    dist_fullscan_lstm,_ = cal_dist(mode='',model_type='lstm',fft_selection=fft_selection,test_obj_size=test_obj_size,
                                    train_obj_size=train_obj_size,size=size,strategy='fullscan',model_path=model_path_fullscan_lstm,test_mode=test_mode)
    dist_adjacent_lstm,_ = cal_dist(mode='',model_type='lstm',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,
                                    size=size,strategy='adjacent',model_path=model_path_adjacent_lstm,test_mode=test_mode)
    dist_opposite_lstm,_ = cal_dist(mode='',model_type='lstm',fft_selection=fft_selection,test_obj_size=test_obj_size,train_obj_size=train_obj_size,
                                    size=size,strategy='opposite',model_path=model_path_opposite_lstm,test_mode=test_mode)

    # Find the minimum length
    dataset_len = min(len(dist_fullscan), len(dist_adjacent), len(dist_opposite))

    # Truncate all datasets to the same length
    dist_fullscan = dist_fullscan[:dataset_len]
    dist_adjacent = dist_adjacent[:dataset_len]
    dist_opposite = dist_opposite[:dataset_len]
    dist_fullscan_lstm = dist_fullscan_lstm[:dataset_len]
    dist_adjacent_lstm = dist_adjacent_lstm[:dataset_len]
    dist_opposite_lstm = dist_opposite_lstm[:dataset_len]


    # Convert data to a format suitable for seaborn
    # Combine the data into a single dataset
    data = np.concatenate([dist_fullscan, dist_adjacent, dist_opposite, dist_fullscan_lstm, dist_adjacent_lstm, dist_opposite_lstm])

    # Define the group labels
    groups = ['fullscan'] * dataset_len + ['adjacent'] * dataset_len + ['opposite'] * dataset_len + ['fullscan_lstm'] * dataset_len + ['adjacent_lstm'] * dataset_len + ['opposite_lstm'] * dataset_len

    # Create the plot
    plt.figure(figsize=(10,7))

    # Update the title to reflect the inclusion of LSTM datasets
    plt.title(f'Box plot with Points {size} including LSTM datasets')

    # Define custom colors for all six datasets
    violin_palette = {
        "fullscan": "#1f77b4", 
        "adjacent": "#ff7f0e", 
        "opposite": "#2ca02c",
        "fullscan_lstm": "#9467bd",
        "adjacent_lstm": "#e377c2",
        "opposite_lstm": "#bcbd22"
    }
    # Define contrasting colors for the stripplot points
    strip_palette = {
    "fullscan": "#0072B2",  # Blue
    "adjacent": "#E69F00",  # Orange
    "opposite": "#009E73",  # Green
    "fullscan_lstm": "#D55E00",  # Red
    "adjacent_lstm": "#CC79A7",  # Purple
    "opposite_lstm": "#56B4E9"   # Sky Blue
}

    sns.boxplot(x=data, y=groups, palette=strip_palette, saturation=0.5, width=0.6, fliersize=5)
    
    # Create custom legend handles
    legend_handles = [Line2D([0], [0], marker='o', color='w', label=key, markerfacecolor=color, markersize=10) 
                    for key, color in strip_palette.items()]

    # Add the legend to the plot
    plt.legend(handles=legend_handles, title='Different Scanning Strategies w/wo LSTM', loc='best')# Manually create a legend    # Add labels and title
    plt.xlabel('Values')
    plt.ylabel('Groups')
    plt.title(f'Distance Distribution of {size} test on {test_obj_size}')
    plt.xlim(0,40)
    # plt.ylim(-33, 33)

    plt.tight_layout()
    plt.savefig(directory+f'boxplot_{size}_test_on_{test_obj_size}.svg')
    plt.savefig(directory+f'boxplot_{size}_test_on_{test_obj_size}.png')


