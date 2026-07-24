import os
from nptdms import TdmsFile
import shutil

def convert_tdms_to_csv(tdms_file_path, output_csv_path):
    # Upload and Read the .tdms files
    tdms_file = TdmsFile.read(tdms_file_path)

    # Identify and choose the groups of .tdms files
    group_name = tdms_file.groups()[0].name

    # Extract the channel of the data
    channels = tdms_file[group_name].channels()
    
    # Build the .csv file
    with open(output_csv_path, 'w') as csv_file:
        # Add additional columns to the header
        header = ",".join(channel.name for channel in channels)
        header += "\n"
        # header += ",x,y\n"  # Add two additional columns to the header
        csv_file.write(header)

        # Obtain the number of samples
        num_samples = len(channels[0].time_track())

        # Write data in .csv file
        for i in range(num_samples):
            row_data = ",".join(str(channel[i]) for channel in channels)
            # Add folder name as additional columns
            csv_file.write(row_data + "\n")

def convert_tdms_files_in_folder(root_folder, output_folder):
    # Loop through all subfolders in the main folder
    for sub_folder, _, files in os.walk(root_folder):
        # Create corresponding subfolder in the output folder
        output_sub_folder = os.path.join(output_folder, os.path.relpath(sub_folder, root_folder))
        os.makedirs(output_sub_folder, exist_ok=True)
        
        # Loop through all files in the subfolder
        for file_name in files:
            if file_name.endswith(".tdms"):
                tdms_file_path = os.path.join(sub_folder, file_name)

                # Build the output path for the .csv file
                output_csv_path = os.path.join(output_sub_folder, file_name.replace(".tdms", ".csv"))

                # Convert the .tdms file to .csv
                convert_tdms_to_csv(tdms_file_path, output_csv_path)

# # Path of the folder containing all the subfolders
# root_folder = r"/home/srl/Desktop/eit-tracking/Dataset/20250311_data/Opposite_circle"
# output_folder = r"/home/srl/Desktop/eit-tracking/Dataset/Opposite_circle_12mm_march"

# os.makedirs(output_folder, exist_ok=True)
# # Path of the folder where the converted .csv files will be saved

# # Convert .tdms files to .csv while maintaining the folder structure
# convert_tdms_files_in_folder(root_folder, output_folder)

# print("Conversion completed.")


