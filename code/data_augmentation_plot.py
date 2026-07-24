import pandas as pd
import numpy as np
from numpy.fft import fft
import matplotlib.pyplot as plt
def extract_fft_features(cycle_data, n_features=5):
    """
    Computes FFT for each electrode in the cycle and extracts the first n_features amplitudes.
    
    Parameters:
    - cycle_data: DataFrame containing one cycle of data.
    - n_features: Number of FFT amplitude features to extract per electrode.
    
    Returns:
    - A 1D numpy array of concatenated FFT amplitude features from all electrodes.
    """
    features = []
    for col in cycle_data.columns:
        signal = cycle_data[col].values
        fft_vals = fft(signal)
        # Take the absolute values of the first n_features FFT components
        amplitudes = np.abs(fft_vals)[:n_features]
        features.extend(amplitudes)
    print(features)
    return np.array(features)

def augment_cycle(cycle_data, noise_std=0.03, scale_range=(1.0, 1.2), drift_std=0.05, drift_offset=0.05):
    """
    Augments one cycle of data with noise injection, scaling, and synthetic drift.
    
    Parameters:
    - cycle_data: DataFrame containing one cycle of data.
    - noise_std: Standard deviation for Gaussian noise.
    - scale_range: Tuple for random scaling. Both values ≥1 to amplify the signal.
    - drift_std: Standard deviation for the additive drift.
    - drift_offset: Constant value added to the drift to shift the signal upward.
    
    Returns:
    - A new DataFrame with augmented data for the cycle.
    """
    # 1. Noise Injection: Add random noise (this might not always increase the average amplitude)
    noise = np.random.normal(0, noise_std, cycle_data.shape)
    data_noisy = cycle_data + noise

    # 2. Scaling: Multiply the entire cycle by a factor always above 1
    scale = np.random.uniform(scale_range[0], scale_range[1])
    data_scaled = data_noisy * scale

    # 3. Synthetic Drift: Add a random drift plus a constant offset to shift the signal upward
    drift = np.random.normal(0, drift_std, cycle_data.shape) 
    data_augmented = data_scaled + drift

    return data_augmented

def augment_data(df, samples_per_cycle=40, n_fft_features=5, augment_times=3,
                 noise_std=0.01, scale_range=(0.95, 1.05), drift_std=0.005):
    """
    Splits the DataFrame into cycles, applies augmentation, and extracts FFT features.
    
    Parameters:
    - df: Original DataFrame with raw data.
    - samples_per_cycle: Number of rows per cycle.
    - n_fft_features: Number of FFT amplitude features to extract per electrode.
    - augment_times: Number of augmented copies to generate per cycle.
    - noise_std: Standard deviation for Gaussian noise.
    - scale_range: Tuple for random scaling.
    - drift_std: Standard deviation for additive drift.
    
    Returns:
   - A numpy array where each row is the FFT feature vector of an augmented cycle.
    """
    # data = pd.read_csv(file_path_test)
    # Step 1: Trim the data to 324 rows (10 cycles)
    num_patterns = 8
    data_trimmed = df.iloc[4:324, :]
    data_trimmed = data_trimmed.iloc[:, :16]
    
    # Step 2: Split the data into number of patterns, each with 40 rows
    patterns = np.array_split(data_trimmed, num_patterns)
    patterns_list = []
    for pattern in patterns:
        augmented_cycle = augment_cycle(pattern, noise_std, scale_range, drift_std)
        fft_features = extract_fft_features(augmented_cycle, n_features=n_fft_features)
        patterns_list.append(fft_features)
    print(patterns_list)         
    return np.array(patterns_list)

# Example usage:
if __name__ == '__main__':
    # Load your data into a pandas DataFrame (for example, from a CSV file)
    # df = pd.read_csv('your_data.csv')
    
    # For demonstration, let's create a dummy DataFrame with 16 electrodes and 400 rows (10 cycles)
    np.random.seed(42)
    file_path_train = '/home/srl/Desktop/eit-tracking/Dataset/Converted_opposite_6mm_square_4_40mm/0_6.294255568581478,22.064478311840563/inhomogeneousData0.csv'
    file_path_test = '/home/srl/Desktop/eit-tracking/Dataset/Converted_opposite_6mm_square_5_40mm/1_6.159530791788857,22.202813599062136/inhomogeneousData0.csv'
    file_path_ori='/home/srl/Desktop/eit-tracking/Dataset/Converted_opposite_6mm_model/1025_6.152314001171646,23.184750733137832/inhomogeneousData0.csv'
    data = pd.read_csv(file_path_test)
    data_ori = pd.read_csv(file_path_train)
    data_test2 = pd.read_csv(file_path_ori)
    print(file_path_test)
    num_patterns = 8
    first_column = data.iloc[:, 0]  # Access the first column
    rounded_column = first_column.round(decimals=2)  # Round the values to 2 decimal places

    # Find the index of the first occurrence of a value that rounds to zero
    starting_point = rounded_column[rounded_column == 0].index[0]
    print(starting_point)
    # Now you can use 'starting_point' as the starting index
    data_trimmed = data.iloc[starting_point:320+starting_point, :].iloc[:, :16]
    patterns_test = np.array_split(data_trimmed, num_patterns)
    
    first_column2 = data_ori.iloc[:, 0]  # Access the first column
    rounded_column2 = first_column2.round(decimals=2)  # Round the values to 2 decimal places
    # Find the index of the first occurrence of a value that rounds to zero
    starting_point2 = rounded_column2[rounded_column2 == 0].index[0]
    print(starting_point2)
    data_ori_trimmed = data_ori.iloc[starting_point2:320+starting_point2, :].iloc[:, :16]
    patterns_train = np.array_split(data_ori_trimmed, num_patterns)
    
    first_column3 = data_ori.iloc[:, 0]  # Access the first column
    rounded_column3 = first_column3.round(decimals=2)  # Round the values to 2 decimal places
    starting_point3 = rounded_column2[rounded_column3 == 0].index[0]

    data_trimmed2 = data_test2.iloc[starting_point3:320+starting_point3, :]
    data_trimmed2 = data_trimmed2.iloc[:, :16]
    patterns_test2 = np.array_split(data_trimmed2, num_patterns)

    # Choose a cycle index to compare (for example, the third cycle, index 2)
    for cycle_index in range(num_patterns):
        # cycle_index = 7
        
        # Extract the original and augmented versions of the selected cycle
        original_cycle_today = patterns_test[cycle_index]
        original_cycle_yesterday = patterns_train[cycle_index]
        original_cycle_today2 = patterns_test2[cycle_index]

        # Choose an electrode to visualize (e.g., Electrode_1)
        electrode_to_plot = 'Dev1/ai5'
        
        # Generate several augmented versions of today's selected cycle
        num_augmentations = 5
        augmented_cycles = []
        for _ in range(num_augmentations):
            augmented_cycle = augment_cycle(original_cycle_today, noise_std=0.03, scale_range=(0.8, 1.1), drift_std=0.05)
            augmented_cycles.append(augmented_cycle)
        
        # -----------------------------
        # Visualization: Time Series Comparison
        # -----------------------------
        plt.figure(figsize=(12, 6))
        # Plot yesterday's cycle
        plt.plot(original_cycle_yesterday[electrode_to_plot].values, label="Test Data", linewidth=3, color='blue')
        # Plot today's original cycle
        plt.plot(original_cycle_today[electrode_to_plot].values, label="Test Data 2", linewidth=3, color='black')
        plt.plot(original_cycle_today2[electrode_to_plot].values, label="Training data", linewidth=3, color='red')

        # Plot augmented versions of today's cycle
        # for i, aug in enumerate(augmented_cycles):
        #     plt.plot(aug[electrode_to_plot].values, linestyle='--', label=f"Today's Augmented {i+1}")
        plt.title(f"Time Series Comparison for {electrode_to_plot} (Cycle {cycle_index+1})")
        plt.xlabel('Time (sample index)')
        plt.ylabel('Signal amplitude')
        plt.legend()
        plt.savefig(f"/home/srl/Desktop/eit-tracking/figures/augmentation/Time_Series_Comparison_(Cycle_{cycle_index+1}).png")
        
        # -----------------------------
        # Visualization: FFT Feature Comparison
        # -----------------------------
        n_fft_features = 5
        # Compute FFT for yesterday's cycle for the chosen electrode
        # fft_today_original2 = np.abs(fft(original_cycle_today2[electrode_to_plot].values))[:n_fft_features]
        # Compute FFT for today's original cycle
        fft_today_original = np.abs(fft(original_cycle_today[electrode_to_plot].values))[:n_fft_features]
        fft_yesterday_original = np.abs(fft(original_cycle_yesterday[electrode_to_plot].values))[:n_fft_features]

        
        # Compute FFT for one augmented version (using the first augmented cycle)
        fft_today_augmented = np.abs(fft(original_cycle_today2[electrode_to_plot].values))[:n_fft_features]
        # print('fft 2',fft_today_original2)
        # print('fft 1',fft_today_original)
        # print('fft 0',fft_today_augmented)
        x = np.arange(n_fft_features)  # Frequency bin indices
        width = 0.25  # Bar width for grouped bar plot
        
        plt.figure(figsize=(10, 5))
        # plt.bar(x - width, fft_today_original2, width, label="Today's Data2")
        plt.bar(x, fft_today_original, width, label="Test Data")
        plt.bar(x + width, fft_yesterday_original, width, label="Test Data 2")
        plt.bar(x + 2*width, fft_today_augmented, width, label="Training Data")

        plt.title(f'FFT Feature Comparison for {electrode_to_plot} (Cycle {cycle_index+1})')
        plt.xlabel('FFT Component')
        plt.ylabel('Amplitude')
        plt.xticks(x, [f'Comp {i+1}' for i in range(n_fft_features)])
        plt.legend()
        plt.savefig(f"/home/srl/Desktop/eit-tracking/figures/augmentation/FFT_Feature_Comparison_(Cycle {cycle_index+1}).png")
