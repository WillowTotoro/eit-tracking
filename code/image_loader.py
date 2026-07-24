from torchvision import transforms
from PIL import Image
import os
import torch

# # Define your image folder
# image_folder = "/home/srl/Desktop/eit-tracking/Dataset/20250321_data/Opposite_6mm_model_image/"
# image_size = 256
# # Define transform: convert to grayscale, resize, tensor, normalize to [-1, 1]
# transform = transforms.Compose([
#     transforms.Grayscale(num_output_channels=1),  # convert to B&W
#     transforms.Resize((image_size, image_size)),                  # resize to fixed size
#     transforms.ToTensor(),                        # [0, 1]
#     transforms.Normalize((0.5,), (0.5,))          # => [-1, 1]
# ])

# # Load all images into a tensor list
# image_list = []
# # Get all image filenames ending in .jpg
# image_filenames = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]

# # Sort numerically by extracting the number from the filename (e.g., "15" from "15.jpg")
# image_filenames.sort(key=lambda x: int(os.path.splitext(x)[0]))

# for filename in image_filenames:
#     if filename.endswith(".png") or filename.endswith(".jpg"):
#         path = os.path.join(image_folder, filename)
#         print(path)
#         img = Image.open(path).convert("RGB")
#         img_tensor = transform(img)  # shape: [1, 64, 64]
#         image_list.append(img_tensor)

# # Optionally, convert to a single tensor [N, 1, 64, 64]
# all_images = torch.stack(image_list)
# torch.save(all_images, "/home/srl/Desktop/eit-tracking/gen_image_data/6mm_opposite_images_256.pt")


import os
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Create circular mask function
def create_circular_mask(h, w,device, center=None, radius=None):
    if center is None:
        center = (int(w/2), int(h/2))
    if radius is None:
        radius = min(center[0], center[1], w - center[0], h - center[1])
    
    Y, X = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device))
    dist_from_center = ((X - center[0])**2 + (Y - center[1])**2).float().sqrt()
    mask = dist_from_center <= radius
    return mask  # boolean mask of shape [h, w]


def center_crop_to_square(img: Image.Image) -> Image.Image:
    width, height = img.size
    edge_length = 1500
    left = (width - edge_length) // 2
    top = (height - edge_length) // 2
    right = left + edge_length
    bottom = top + edge_length
    return img.crop((left, top, right, bottom))

# Image folder and size
image_folder = "/home/srl/Desktop/eit-tracking/Dataset/20250321_data/Opposite_6mm_model_image/"
image_size = 256

# Transform: grayscale, resize, tensor, normalize to [-1, 1]
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Prepare device for mask
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create circular mask once
mask = create_circular_mask(image_size, image_size, device=device)  # [H, W], bool tensor

# Load images, apply transform and mask
image_list = []
image_filenames = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]
image_filenames.sort(key=lambda x: int(os.path.splitext(x)[0]))
mask = create_circular_mask(image_size, image_size,center=(118,120),radius=110,device=device)

for filename in image_filenames:
    path = os.path.join(image_folder, filename)
    img = Image.open(path).convert("RGB")
    square_img = center_crop_to_square(img)

    img_tensor = transform(square_img).to(device)  # [1, H, W], normalized
    masked_img = img_tensor * mask.float()

    # Apply mask: multiply by mask (broadcast mask: [H,W] -> [1,H,W])
    image_list.append(img_tensor.cpu())  # keep on CPU for stacking and saving

# Stack all masked images
all_images = torch.stack(image_list)  # [N, 1, H, W]

# Save masked images tensor
torch.save(all_images, "/home/srl/Desktop/eit-tracking/gen_image_data/6mm_opposite_images_256_masked.pt")

print(f"Saved {len(all_images)} masked images.")
