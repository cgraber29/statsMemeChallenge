# Script to generate and save stippled image from Part 1
# Run this script from the stippleChallenge directory
# It will create stippleImage.rds that you can copy to statsMemeChallenge

# Load required libraries
library(imager)

# Load the image (same as Part 1)
img_path <- 'IMG_6658.jpg'
original_img <- load.image(img_path)

# Convert to grayscale if needed
if(dim(original_img)[3] == 3) {
  original_img <- grayscale(original_img)
}

# Rotate 90 degrees counter-clockwise (as in Part 1)
original_img <- imrotate(original_img, 90)

# Resize if needed
max_size <- 512
img_dims <- dim(original_img)
if(img_dims[1] > max_size || img_dims[2] > max_size) {
  scale <- max_size / max(img_dims[1], img_dims[2])
  new_size <- c(round(img_dims[1] * scale), round(img_dims[2] * scale))
  img_resized <- resize(original_img, new_size[1], new_size[2])
  cat("Resized image to", new_size[1], "x", new_size[2], "for processing\n")
} else {
  img_resized <- original_img
}

# Convert to matrix and normalize
arr <- as.array(img_resized)
img_matrix <- t(arr[,,1,1])
img_matrix <- img_matrix / max(img_matrix)

cat("Final image shape:", nrow(img_matrix), "x", ncol(img_matrix), "\n")

# Source the stippling functions from Part 1
# You'll need to copy the compute_importance, toroidal_gaussian_kernel, 
# roll2d, and void_and_cluster functions from Part 1, or source them

# For now, let's assume you have these functions available
# If not, you'll need to add them here or source from Part 1

# Compute importance map
compute_importance <- function(gray_img, 
                                extreme_downweight = 0.5,
                                extreme_threshold_low = 0.4,
                                extreme_threshold_high = 0.8,
                                extreme_sigma = 0.1,
                                mid_tone_boost = 0.4,
                                mid_tone_sigma = 0.2) {
  I <- pmax(pmin(gray_img, 1.0), 0.0)
  I_inverted <- 1.0 - I
  
  dark_mask <- exp(-((I - 0.0)^2) / (2.0 * (extreme_sigma^2)))
  dark_mask[I >= extreme_threshold_low] <- 0.0
  if(max(dark_mask) > 0) {
    dark_mask <- dark_mask / max(dark_mask)
  }
  
  light_mask <- exp(-((I - 1.0)^2) / (2.0 * (extreme_sigma^2)))
  light_mask[I <= extreme_threshold_high] <- 0.0
  if(max(light_mask) > 0) {
    light_mask <- light_mask / max(light_mask)
  }
  
  extreme_mask <- pmax(dark_mask, light_mask)
  importance <- I_inverted * (1.0 - extreme_downweight * extreme_mask)
  
  mid_tone_center <- 0.65
  mid_tone_gaussian <- exp(-((I - mid_tone_center)^2) / (2.0 * (mid_tone_sigma^2)))
  if(max(mid_tone_gaussian) > 0) {
    mid_tone_gaussian <- mid_tone_gaussian / max(mid_tone_gaussian)
  }
  
  importance <- importance * (1.0 + mid_tone_boost * mid_tone_gaussian)
  
  m <- min(importance)
  M <- max(importance)
  if(M > m) {
    importance <- (importance - m) / (M - m)
  }
  
  return(importance)
}

toroidal_gaussian_kernel <- function(h, w, sigma) {
  y <- 0:(h-1)
  x <- 0:(w-1)
  dy <- pmin(y, h - y)
  dx <- pmin(x, w - x)
  dy_mat <- matrix(rep(dy, each = w), nrow = h, ncol = w)
  dx_mat <- matrix(rep(dx, times = h), nrow = h, ncol = w)
  kern <- exp(-(dx_mat^2 + dy_mat^2) / (2.0 * sigma^2))
  kern <- kern / sum(kern)
  return(kern)
}

roll2d <- function(mat, shift_y = 0, shift_x = 0) {
  h <- nrow(mat)
  w <- ncol(mat)
  sy <- ((shift_y %% h) + h) %% h
  sx <- ((shift_x %% w) + w) %% w
  rows <- if (sy == 0) 1:h else c((h - sy + 1):h, 1:(h - sy))
  cols <- if (sx == 0) 1:w else c((w - sx + 1):w, 1:(w - sx))
  mat[rows, cols, drop = FALSE]
}

void_and_cluster <- function(input_img, 
                             percentage = 0.08,
                             sigma = 0.9,
                             content_bias = 0.9,
                             importance_img = NULL,
                             noise_scale_factor = 0.1) {
  I <- pmax(pmin(input_img, 1.0), 0.0)
  h <- nrow(I)
  w <- ncol(I)
  
  if(is.null(importance_img)) {
    importance <- compute_importance(I)
  } else {
    importance <- pmax(pmin(importance_img, 1.0), 0.0)
  }
  
  kernel <- toroidal_gaussian_kernel(h, w, sigma)
  energy_current <- -importance * content_bias
  final_stipple <- matrix(1.0, nrow = h, ncol = w)
  samples <- vector("list", as.integer(h * w * percentage))
  
  energy_splat <- function(y, x) {
    roll2d(kernel, shift_y = y - 1, shift_x = x - 1)
  }
  
  num_points <- as.integer(h * w * percentage)
  set.seed(42)
  
  cy <- as.integer(h / 2)
  cx <- as.integer(w / 2)
  r <- min(20L, as.integer(h / 10), as.integer(w / 10))
  y_start <- max(1L, cy - r)
  y_end <- min(h, cy + r)
  x_start <- max(1L, cx - r)
  x_end <- min(w, cx + r)
  
  region <- energy_current[y_start:y_end, x_start:x_end]
  flat_idx <- which.min(region)
  ry <- ((flat_idx - 1) %% nrow(region)) + 1
  rx <- ((flat_idx - 1) %/% nrow(region)) + 1
  y0 <- y_start + ry - 1
  x0 <- x_start + rx - 1
  
  energy_current <- energy_current + energy_splat(y0, x0)
  energy_current[y0, x0] <- Inf
  samples[[1]] <- c(y0, x0, I[y0, x0])
  final_stipple[y0, x0] <- 0.0
  
  for(i in 2:num_points) {
    exploration <- 1.0 - ((i - 1) / num_points) * 0.5
    noise <- matrix(rnorm(h * w, 0, noise_scale_factor * content_bias * exploration), 
                    nrow = h, ncol = w)
    energy_with_noise <- energy_current + noise
    
    pos_flat <- which.min(energy_with_noise)
    y <- ((pos_flat - 1) %% h) + 1
    x <- ((pos_flat - 1) %/% h) + 1
    
    energy_current <- energy_current + energy_splat(y, x)
    energy_current[y, x] <- Inf
    samples[[i]] <- c(y, x, I[y, x])
    final_stipple[y, x] <- 0.0
  }
  
  samples_matrix <- do.call(rbind, samples[1:num_points])
  return(list(stipple = final_stipple, samples = samples_matrix))
}

# Compute importance map
importance_map <- compute_importance(img_matrix)
cat("Importance map computed\n")

# Generate stippling pattern
cat("Generating blue noise stippling pattern...\n")
stipple_result <- void_and_cluster(
  img_matrix,
  percentage = 0.08,
  sigma = 0.9,
  content_bias = 0.9,
  importance_img = importance_map,
  noise_scale_factor = 0.1
)

stipple_pattern <- stipple_result$stipple
samples <- stipple_result$samples

cat("Generated", nrow(samples), "stipple points\n")
cat("Stipple pattern shape:", nrow(stipple_pattern), "x", ncol(stipple_pattern), "\n")

# Save the stippled image
saveRDS(stipple_pattern, "stippleImage.rds")
cat("Stippled image saved to: stippleImage.rds\n")
cat("Now copy this file to your statsMemeChallenge directory\n")

