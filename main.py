import cv2
import numpy as np

# --- 4.1 Setup Test ---
print("OpenCV version: " + cv2.__version__)
print("NumPy version: " + np.__version__)

# --- 4.2 First Steps ---
img = cv2.imread("resources/yoshi.png")
img = cv2.resize(img, (500, 646))

# Dimensions
print(f'Height: {img.shape[0]}, Width: {img.shape[1]}, Channels: {img.shape[2]}')# Dimensions of the Yoshi.png. Channels is BGR (RGB flipped in OpenCV)

# Convert to float
img_float = img.astype(np.float32) / 255.0# values in 0.0 to 1.0 range
print(f'Dtype: {img_float.dtype}, Max value: {img_float.max()}')

# Display both
cv2.imshow("Yoshi uint8", img)
cv2.imshow("Yoshi float32", img_float)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Red 10x10 square in center
cx = img.shape[1] // 2# width. // division operator without remainder
cy = img.shape[0] // 2# height.
cv2.rectangle(img, (cx - 5, cy - 5), (cx + 5, cy + 5), (0, 0, 255), -1)# In mathematics, Y increases upward. But images are stored in memory row by row, starting from the top. So row 0 is the top of the image, and row numbers increase as you go down. -1 tells OpenCV to fill the entire rectangle with the color.

# Replace every 5th row with black
img[::5, :] = 0# ::5 — on the row axis (height). : — on the column axis (width), select all columns. = 0 — set every selected pixel to 0, which is black

# Display result
cv2.imshow("Yoshi Modified", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save to disk
cv2.imwrite("resources/yoshi_modified.png", img)
print("Image saved.")

# --- 4.3 Color Spaces ---
img = cv2.imread("resources/yoshi.png")  # reload clean image
img = cv2.resize(img, (500, 646))
mask = cv2.imread("resources/mask.png")
mask = cv2.resize(mask, (500, 646))

# Convert Yoshi to HSV
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)# HSV stands for Hue, Saturation, Value — three channels that describe color differently than BGR
# H (Hue) — which color it is. Represented as an angle 0–179 in OpenCV (normally 0–360°). Red is near 0, green around 60, blue around 120.
# S (Saturation) — how vivid/pure the color is. 0 is grey, 255 is fully vivid.
# V (Value) — how bright the pixel is. 0 is black, 255 is full brightness.


# Create a copy to recolor
img_recolored = img_hsv.copy()

# Where mask is white, shift the hue by 140 (green -> purple/blue)
white_pixels = (mask[:, :, 0] == 255)# selects channel 0 (Blue channel) of the mask image, across all rows and all columns. compares every pixel value to 255, producing a boolean array of the same size — True where the pixel is white, False where it's black. 2D array of True/False values that acts as a map of Yoshi's body shape
img_recolored[white_pixels, 0] = 140# uses the boolean array to select only the pixels where the mask was white. of those selected pixels, target only channel 0, which in HSV is the Hue channel. set the hue to 140, which corresponds to purple/blue in OpenCV's 0–179 hue range

# Convert back to BGR for display
img_recolored_bgr = cv2.cvtColor(img_recolored, cv2.COLOR_HSV2BGR)# cv2.imshow() only understands BGR. If you passed the HSV image directly to it, the colors would look completely wrong because it would misinterpret the HSV values as if they were BGR values.

# Show original and recolored side by side
combined = np.hstack((img, img_recolored_bgr))# takes img (original green Yoshi, 1292×1000) and img_recolored_bgr (purple Yoshi, 1292×1000) and places them next to each other,
cv2.imshow("Original | Recolored", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

# --- 4.4 Reinhard Color Transfer ---
def color_transfer(source, target):
    source = source.astype(np.float32) / 255.0# conversion to float
    target = target.astype(np.float32) / 255.0

    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2Lab)# converts from BGR to Lab, L — lightness, 0 is black, 100 is white, a — green–red axis, negative values are green, positive are red, b — blue–yellow axis, negative values are blue, positive are yellow
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2Lab)

    result = source_lab.copy()
    for i in range(3):# runs 3 times, once for each channel (i=0 is L, i=1 is a, i=2 is b). Everything inside is applied independently to each channel.
        src_channel = source_lab[:, :, i]#  extracts channel i from the source image. So on the first iteration it's the entire L channel, second iteration the a channel, etc.
        tgt_channel = target_lab[:, :, i]

        src_mean = src_channel.mean()# NumPy functions that compute the average and standard deviation of all pixel values in that channel across the whole image.
        src_std  = src_channel.std()
        tgt_mean = tgt_channel.mean()
        tgt_std  = tgt_channel.std()

        result[:, :, i] = (src_channel - src_mean) / src_std * tgt_std + tgt_mean# Reinhard algorithm, four steps in one line

    result_bgr = cv2.cvtColor(result, cv2.COLOR_Lab2BGR)# converts the result back from Lab to BGR for display.
    result_bgr = np.clip(result_bgr, 0, 1)# the math operations can push some values slightly outside the valid [0, 1] range. clip forces any value below 0 back to 0 and any value above 1 back to 1.
    result_bgr = (result_bgr * 255).astype(np.uint8)#  converts back from float [0,1] to uint8 [0,255] for saving and display
    return result_bgr
# src_channel - src_mean — shift source mean to 0
# / src_std — normalize so standard deviation becomes 1
# * tgt_std — scale to match target's spread
# + tgt_mean — shift to target's mean
# The source channel now has the same statistical distribution as the target channel.




source = cv2.imread("resources/FigSource.png")
target = cv2.imread("resources/FigTarget.png")

result = color_transfer(source, target)

# Resize all to same height for side-by-side display
h = min(source.shape[0], target.shape[0], result.shape[0])
source_r = cv2.resize(source, (int(source.shape[1] * h / source.shape[0]), h))
target_r = cv2.resize(target, (int(target.shape[1] * h / target.shape[0]), h))
result_r = cv2.resize(result, (int(result.shape[1] * h / result.shape[0]), h))

combined = np.hstack((source_r, target_r, result_r))
cv2.imshow("Source | Target | Result", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("resources/color_transfer_result.png", result)
print("Result saved.")