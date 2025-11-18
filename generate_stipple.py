"""
Script to generate stippled image from Part 1 and save as stippleImage.npy
This script implements the blue noise stippling algorithm from Part 1 in Python.
"""

import numpy as np
from PIL import Image
import os

def compute_importance(gray_img, 
                       extreme_downweight=0.5,
                       extreme_threshold_low=0.4,
                       extreme_threshold_high=0.8,
                       extreme_sigma=0.1,
                       mid_tone_boost=0.4,
                       mid_tone_sigma=0.2):
    """Compute importance map for stippling."""
    # Clip image to [0, 1]
    I = np.clip(gray_img, 0.0, 1.0)
    
    # Invert brightness
    I_inverted = 1.0 - I
    
    # Dark mask
    dark_mask = np.exp(-((I - 0.0)**2) / (2.0 * (extreme_sigma**2)))
    dark_mask[I >= extreme_threshold_low] = 0.0
    if dark_mask.max() > 0:
        dark_mask = dark_mask / dark_mask.max()
    
    # Light mask
    light_mask = np.exp(-((I - 1.0)**2) / (2.0 * (extreme_sigma**2)))
    light_mask[I <= extreme_threshold_high] = 0.0
    if light_mask.max() > 0:
        light_mask = light_mask / light_mask.max()
    
    # Combine masks
    extreme_mask = np.maximum(dark_mask, light_mask)
    
    # Apply downweighting
    importance = I_inverted * (1.0 - extreme_downweight * extreme_mask)
    
    # Mid-tone boost
    mid_tone_center = 0.65
    mid_tone_gaussian = np.exp(-((I - mid_tone_center)**2) / (2.0 * (mid_tone_sigma**2)))
    if mid_tone_gaussian.max() > 0:
        mid_tone_gaussian = mid_tone_gaussian / mid_tone_gaussian.max()
    
    importance = importance * (1.0 + mid_tone_boost * mid_tone_gaussian)
    
    # Normalize
    m = importance.min()
    M = importance.max()
    if M > m:
        importance = (importance - m) / (M - m)
    
    return importance

def toroidal_gaussian_kernel(h, w, sigma):
    """Create toroidal Gaussian kernel for repulsion."""
    y = np.arange(h)
    x = np.arange(w)
    
    # Compute toroidal distances
    dy = np.minimum(y, h - y)
    dx = np.minimum(x, w - x)
    
    # Create distance matrices
    dy_mat = np.tile(dy[:, np.newaxis], (1, w))
    dx_mat = np.tile(dx[np.newaxis, :], (h, 1))
    
    # Compute Gaussian
    kern = np.exp(-(dx_mat**2 + dy_mat**2) / (2.0 * sigma**2))
    kern = kern / kern.sum()  # Normalize
    
    return kern

def void_and_cluster(input_img,
                     percentage=0.08,
                     sigma=0.9,
                     content_bias=0.9,
                     importance_img=None,
                     noise_scale_factor=0.1):
    """Blue noise stippling using void-and-cluster algorithm."""
    # Clip image to [0, 1]
    I = np.clip(input_img, 0.0, 1.0)
    h, w = I.shape
    
    # Compute or use provided importance map
    if importance_img is None:
        importance = compute_importance(I)
    else:
        importance = np.clip(importance_img, 0.0, 1.0)
    
    # Create toroidal Gaussian kernel for repulsion
    kernel = toroidal_gaussian_kernel(h, w, sigma)
    
    # Initialize energy field: lower energy → more likely to be picked
    energy_current = -importance * content_bias
    
    # Stipple buffer: start with white background; selected points become black dots
    final_stipple = np.ones((h, w), dtype=np.float32)
    num_points = int(h * w * percentage)
    samples = []
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    # First point: pick min in a center window
    cy = h // 2
    cx = w // 2
    r = min(20, h // 10, w // 10)
    y_start = max(0, cy - r)
    y_end = min(h, cy + r)
    x_start = max(0, cx - r)
    x_end = min(w, cx + r)
    
    region = energy_current[y_start:y_end, x_start:x_end]
    flat_idx = np.argmin(region)
    ry = flat_idx // (x_end - x_start)
    rx = flat_idx % (x_end - x_start)
    y0 = y_start + ry
    x0 = x_start + rx
    
    # Place first point
    energy_current = energy_current + np.roll(np.roll(kernel, y0, axis=0), x0, axis=1)
    energy_current[y0, x0] = np.inf  # Prevent reselection
    samples.append([y0, x0, I[y0, x0]])
    final_stipple[y0, x0] = 0.0  # Black dot
    
    # Iterate
    for i in range(1, num_points):
        # Add exploration noise that decreases over time
        exploration = 1.0 - (i / num_points) * 0.5  # Decrease from 1.0 to 0.5
        noise = np.random.normal(0, noise_scale_factor * content_bias * exploration, (h, w))
        energy_with_noise = energy_current + noise
        
        # Find position with minimum energy (with noise for exploration)
        pos_flat = np.argmin(energy_with_noise)
        y = pos_flat // w
        x = pos_flat % w
        
        # Add Gaussian splat to prevent nearby points from being selected
        energy_current = energy_current + np.roll(np.roll(kernel, y, axis=0), x, axis=1)
        energy_current[y, x] = np.inf  # Prevent reselection
        
        # Record the sample
        samples.append([y, x, I[y, x]])
        final_stipple[y, x] = 0.0  # Black dot
    
    return final_stipple, np.array(samples)

def main():
    """Generate stippled image and save as stippleImage.npy"""
    # Load original image
    img_path = 'IMG_6658.jpg'
    if not os.path.exists(img_path):
        print(f"Error: Image file '{img_path}' not found!")
        return
    
    print(f"Loading image: {img_path}")
    original_img = Image.open(img_path)
    if original_img.mode != 'L':
        original_img = original_img.convert('L')
    original_array = np.array(original_img, dtype=np.float32) / 255.0
    
    # Resize if needed (optional, for faster processing)
    max_size = 512
    h, w = original_array.shape
    if h > max_size or w > max_size:
        scale = max_size / max(h, w)
        new_size = (int(w * scale), int(h * scale))
        original_img = original_img.resize(new_size, Image.Resampling.LANCZOS)
        original_array = np.array(original_img, dtype=np.float32) / 255.0
        print(f"Resized image to {original_array.shape[1]}x{original_array.shape[0]} for processing")
    
    h, w = original_array.shape
    print(f"Image dimensions: {h} x {w}")
    
    # Compute importance map
    print("Computing importance map...")
    importance_map = compute_importance(original_array)
    
    # Generate stippling pattern
    print("Generating blue noise stippling pattern...")
    stipple_array, samples = void_and_cluster(
        original_array,
        percentage=0.08,
        sigma=0.9,
        content_bias=0.9,
        importance_img=importance_map,
        noise_scale_factor=0.1
    )
    
    print(f"Generated {len(samples)} stipple points")
    print(f"Stipple pattern shape: {stipple_array.shape}")
    
    # Save as numpy array
    output_path = 'stippleImage.npy'
    np.save(output_path, stipple_array)
    print(f"Stippled image saved to: {output_path}")
    print(f"To use in Part 2, make sure '{output_path}' is in the statsMemeChallenge directory")

if __name__ == '__main__':
    main()

