import os
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch

# Load your image
image_path = "/home/srl/Desktop/eit-tracking/Dataset/20250321_data/Opposite_6mm_model_image/1.jpg"
img = Image.open(image_path).convert("RGB")

# 1. Crop image to square (center crop)
width, height = img.size
new_edge = 1500
left = (width - new_edge) // 2
top = (height - new_edge) // 2
right = left + new_edge
bottom = top + new_edge
img_square = img.crop((left, top, right, bottom))

# 2. Create a circle mask
mask = Image.new("L", (new_edge, new_edge), 0)
draw = ImageDraw.Draw(mask)
draw.ellipse((0, 0, new_edge, new_edge), fill=255)  # white circle on black background

# 3. Apply mask as alpha channel
img_square.putalpha(mask)

# 4. Visualize the circle-cropped image with transparency (RGBA)
plt.figure(figsize=(5,5))
plt.imshow(img_square)
plt.axis('off')
plt.title("Circle Cropped Image with Transparency")
plt.show()

# 5. Now, convert to grayscale, resize, tensor, normalize (without losing alpha)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
def create_circular_mask(h, w, center=None, radius=None, device='cpu'):
    if center is None:
        center = (int(w/2), int(h/2))
    if radius is None:
        radius = min(center[0], center[1], w - center[0], h - center[1])
        print(radius)
    Y, X = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device))
    dist_from_center = ((X - center[0])**2 + (Y - center[1])**2).float().sqrt()
    mask = dist_from_center <= radius
    return mask  # boolean mask of shape [h, w]

# Example usage:
h, w = 256, 256
mask = create_circular_mask(h, w,center=(118,120),radius=110)
# Convert boolean mask to float for visualization (1.0 for True, 0.0 for False)
mask_vis = mask.float()


# Apply transform
img_tensor = transform(img_square)

# Apply mask to each channel (assuming 1 channel here)
masked_img = img_tensor * mask.float()

# Visualize masked image
plt.imshow(masked_img.squeeze().cpu(), cmap='gray')
plt.title("Image After Circular Mask Applied (Outside Zeroed)")
plt.axis('off')
plt.show()
