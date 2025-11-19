# Quick script to pre-generate the stippled image
# Run this FIRST, then render index.qmd - it will be much faster!

options(repos = c(CRAN = "https://cloud.r-project.org"))

if (!require("imager", quietly = TRUE)) install.packages("imager", repos = "https://cloud.r-project.org")
library(imager)

cat("Loading image...\n")
original_img <- load.image('IMG_6658.jpg')
if(dim(original_img)[3] == 3) {
  original_img <- grayscale(original_img)
}

# Rotate 90 degrees counter-clockwise (same as Part 1)
original_img <- imrotate(original_img, 90)

# Resize image if needed (same as Part 1 - max 512 pixels)
max_size <- 512
img_dims <- dim(original_img)
if(img_dims[1] > max_size || img_dims[2] > max_size) {
  scale <- max_size / max(img_dims[1], img_dims[2])
  new_size <- c(round(img_dims[1] * scale), round(img_dims[2] * scale))
  original_img <- resize(original_img, new_size[1], new_size[2])
  cat("Resized image to", new_size[1], "x", new_size[2], "for processing\n")
}

# Convert to matrix and normalize
arr <- as.array(original_img)
original_array <- t(arr[,,1,1])
original_array <- original_array / max(original_array)

cat("Image loaded. Dimensions:", nrow(original_array), "x", ncol(original_array), "\n")

# Check if already exists
if(file.exists('stippleImage.rds')) {
  cat("stippleImage.rds already exists! Skipping generation.\n")
  cat("You can now render index.qmd and it will be fast.\n")
  quit(save = "no")
}

# Copy the stippling functions (same as in index.qmd)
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
  if(max(dark_mask) > 0) dark_mask <- dark_mask / max(dark_mask)
  light_mask <- exp(-((I - 1.0)^2) / (2.0 * (extreme_sigma^2)))
  light_mask[I <= extreme_threshold_high] <- 0.0
  if(max(light_mask) > 0) light_mask <- light_mask / max(light_mask)
  extreme_mask <- pmax(dark_mask, light_mask)
  importance <- I_inverted * (1.0 - extreme_downweight * extreme_mask)
  mid_tone_center <- 0.65
  mid_tone_gaussian <- exp(-((I - mid_tone_center)^2) / (2.0 * (mid_tone_sigma^2)))
  if(max(mid_tone_gaussian) > 0) mid_tone_gaussian <- mid_tone_gaussian / max(mid_tone_gaussian)
  importance <- importance * (1.0 + mid_tone_boost * mid_tone_gaussian)
  m <- min(importance); M <- max(importance)
  if(M > m) importance <- (importance - m) / (M - m)
  return(importance)
}

toroidal_gaussian_kernel <- function(h, w, sigma) {
  y <- 0:(h-1); x <- 0:(w-1)
  dy <- pmin(y, h - y); dx <- pmin(x, w - x)
  dy_mat <- matrix(rep(dy, each = w), nrow = h, ncol = w)
  dx_mat <- matrix(rep(dx, times = h), nrow = h, ncol = w)
  kern <- exp(-(dx_mat^2 + dy_mat^2) / (2.0 * sigma^2))
  return(kern / sum(kern))
}

roll2d <- function(mat, shift_y = 0, shift_x = 0) {
  h <- nrow(mat); w <- ncol(mat)
  sy <- ((shift_y %% h) + h) %% h
  sx <- ((shift_x %% w) + w) %% w
  rows <- if (sy == 0) 1:h else c((h - sy + 1):h, 1:(h - sy))
  cols <- if (sx == 0) 1:w else c((w - sx + 1):w, 1:(w - sx))
  mat[rows, cols, drop = FALSE]
}

void_and_cluster <- function(input_img, percentage = 0.08, sigma = 0.9,
                              content_bias = 0.9, importance_img = NULL,
                              noise_scale_factor = 0.1) {
  I <- pmax(pmin(input_img, 1.0), 0.0)
  h <- nrow(I); w <- ncol(I)
  if(is.null(importance_img)) {
    importance <- compute_importance(I)
  } else {
    importance <- pmax(pmin(importance_img, 1.0), 0.0)
  }
  kernel <- toroidal_gaussian_kernel(h, w, sigma)
  energy_current <- -importance * content_bias
  final_stipple <- matrix(1.0, nrow = h, ncol = w)
  samples <- vector("list", as.integer(h * w * percentage))
  energy_splat <- function(y, x) roll2d(kernel, shift_y = y - 1, shift_x = x - 1)
  num_points <- as.integer(h * w * percentage)
  set.seed(42)
  cy <- as.integer(h / 2); cx <- as.integer(w / 2)
  r <- min(20L, as.integer(h / 10), as.integer(w / 10))
  y_start <- max(1L, cy - r); y_end <- min(h, cy + r)
  x_start <- max(1L, cx - r); x_end <- min(w, cx + r)
  region <- energy_current[y_start:y_end, x_start:x_end]
  flat_idx <- which.min(region)
  ry <- ((flat_idx - 1) %% nrow(region)) + 1
  rx <- ((flat_idx - 1) %/% nrow(region)) + 1
  y0 <- y_start + ry - 1; x0 <- x_start + rx - 1
  energy_current <- energy_current + energy_splat(y0, x0)
  energy_current[y0, x0] <- Inf
  samples[[1]] <- c(y0, x0, I[y0, x0])
  final_stipple[y0, x0] <- 0.0
  for(i in 2:num_points) {
    if(i %% 100 == 0 || i == num_points) {
      cat(sprintf("  Progress: %d/%d points (%.1f%%)\r", i, num_points, 100*i/num_points))
      flush.console()
    }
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
  cat("\n")
  return(list(stipple = final_stipple, samples = do.call(rbind, samples[1:num_points])))
}

cat("Computing importance map...\n")
importance_map <- compute_importance(original_array)

h <- nrow(original_array)
w <- ncol(original_array)
total_pixels <- h * w
if(total_pixels > 250000) {
  stipple_percentage <- 0.05
  cat("Large image detected. Using 5% stipple percentage.\n")
} else {
  stipple_percentage <- 0.08
}

cat("Starting stippling generation (this will take 2-5 minutes)...\n")
stipple_result <- void_and_cluster(original_array, percentage = stipple_percentage, sigma = 0.9,
                                   content_bias = 0.9, importance_img = importance_map,
                                   noise_scale_factor = 0.1)
stipple_array <- stipple_result$stipple

saveRDS(stipple_array, "stippleImage.rds")
cat("✓ Successfully generated and saved stippleImage.rds\n")
cat("  Generated", nrow(stipple_result$samples), "stipple points\n")
cat("\nNow you can render index.qmd and it will load the pre-generated file (fast!)\n")

