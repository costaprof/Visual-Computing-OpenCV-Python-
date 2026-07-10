import cv2
import numpy as np
from plotHistogram import plotHistogram

# --- 4.1 Setup Test ---
print("OpenCV version: " + cv2.__version__)
print("NumPy version: " + np.__version__)
""""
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
img[::5, :] = (255, 0, 0)# ::5 — on the row axis (height). : — on the column axis (width), select all columns. = 0 — set every selected pixel to 0, which is black
# (1, 0, 0) BGR for Blue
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
mask = cv2.imread("resources/mask.png", cv2.IMREAD_GRAYSCALE)# greyscale for black=0 or white=255
mask = cv2.resize(mask, (500, 646))

# Convert Yoshi to HSV
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)# HSV stands for Hue, Saturation, Value — three channels that describe color differently than BGR
# H (Hue) — which color it is. Represented as an angle 0–179 in OpenCV (normally 0–360°). Red is near 0, green around 60, blue around 120.
# S (Saturation) — how vivid/pure the color is. 0 is grey, 255 is fully vivid.
# V (Value) — how bright the pixel is. 0 is black, 255 is full brightness.


# Create a copy to recolor
img_recolored = img_hsv.copy()

# Where mask is white, shift the hue by 140 (green -> purple/blue)
white_pixels = (mask == 255)# selects channel 0 (Blue channel) of the mask image, across all rows and all columns. compares every pixel value to 255, producing a boolean array of the same size — True where the pixel is white, False where it's black. 2D array of True/False values that acts as a map of Yoshi's body shape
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




target = cv2.imread("resources/FigSource.png")
source = cv2.imread("resources/mask.png")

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
"""

#A grayscale image stores 1 number per pixel, usually in the range 0–255 for an 8-bit image. 0 = pure black, 255 = pure white, Everything in between = a shade of gray, where higher numbers are brighter
#img.shape has 3 channels (height, width, 3) 3 => number of color channels (BGR), while grayscale has only 2 channels (height, width), because there's nothing to separate; there's just one brightness value per pixel

# --- 5.1 — Linear Grayscale Transformation ---
img_gray = cv2.imread("resources/schrott.png", cv2.IMREAD_GRAYSCALE)#cv2.IMREAD_GRAYSCALE is an actual grayscale histogram
#Normal Histogram-img1
hist = plotHistogram(img_gray, cumulative=False)#relatively many pixels are in the middle gray range, which means the image has limited contrast and doesnt use th full 0 to 255 range with strong dark/light extremes
#Cumulative Histogram-img2
hist_cum = plotHistogram(img_gray, cumulative=True)#steep sections in the cumulative curve directly correspond to peaks/high-density regions in the normal histogram, and flat sections correspond to gaps/low-density regions
#the cumulative histogram encodes the same information as the normal histogram, just as an accumulated running total

#min and max gray value
img_gray_min = np.min(img_gray)# 0
img_gray_max = np.max(img_gray)# 230
print(f"Min gray value: {img_gray_min}, Max gray value: {img_gray_max}")

#the linear rescale to range [100, 150]. 0 becomes 100(darkest) and 230 becomes 150(brightest), and all other values are linearly mapped in between
#Linear Transformation Formula: new_value = (old_value - old_min) / (old_max - old_min) × (new_max - new_min) + new_min
"""
(old_value - old_min) — shifts the data so the minimum becomes 0
/ (old_max - old_min) — divides by the original range, so everything is now scaled into [0, 1]
× (new_max - new_min) — stretches that [0,1] range out to the new range's width
+ new_min — shifts it up so it starts at the new minimum instead of 0
"""
#old_min = 0, old_max = 230, new_min = 100, new_max = 150

#1) Convert img_gray to float32 for precision (no need for /255) because target range is [100, 150] not [0, 1] like Yoshi
img_float = img_gray.astype(np.float32)
print(f'Dtype: {img_float.dtype}, Max value: {img_float.max()}')

#2) Apply the formula
new_value = (img_float - img_float.min()) / (img_float.max() - img_float.min()) * (150 - 100) + 100

#3) Convert the result back to uint8 so it can be saved and displayed and as normal image (no *255 needed, values are already in [100,150])
new_value_int = new_value.astype(np.uint8)

#4) Display and run plotHistogram on it
cv2.imshow("low contrast", new_value_int)
plotHistogram(new_value_int, cumulative=False)

#stretching the range back out to fill the full [0, 255] range

#1) Convert img_gray to float32 for precision (no need for /255) because target range is [100, 150] not [0, 1] like Yoshi
img_float_second = new_value_int.astype(np.float32)
print(f'Dtype: {img_float_second.dtype}, Max value: {img_float_second.max()}')

#2) Apply the formula
new_value_second = (img_float_second - img_float_second.min()) / (img_float_second.max() - img_float_second.min()) * (255 - 0) + 0

#3) Convert the result back to uint8 so it can be saved and displayed and as normal image (no *255 needed, values are already in [100,150])
new_value_int_second = new_value_second.astype(np.uint8)

#4) Display and run plotHistogram on it
cv2.imshow("low contrast", new_value_int_second)
plotHistogram(new_value_int_second, cumulative=False)
"""
Compressing the original gray levels earlier down to [100, 150] caused many different original values to get mapped to the same compressed value resulting in the irreversible loss of information  (specifically, a loss of precision/resolution in the gray levels).
Stretching it back  to [0, 255] means multiplying existing discrete values by a bigger scale factor but this does not recreate values that no longer exist, which is represented by the gaps in the comb-like shaped histogram.
"""

#5.2 — Histogram Equalization
"""
simple linear rescaling has a real weakness: it treats the whole range uniformly, but if pixels are unevenly distributed (like your bus image, with tons of pixels crammed into the middle grays), a linear stretch doesn't actually spread out the crowded region much — it just moves the whole range. 
Detail hidden in a densely-packed part of the histogram stays hidden.
Histogram equalization fixes this by re-mapping intensities so that regions with many pixels get spread out more, and regions with few pixels get compressed.
"""

hist_two = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).flatten()#cv2.calcHist returns a 2D array shaped (256, 1)
print(hist_two.shape)#flat 1D array with one entry per possible intensity (0–255)
print(hist_two[:10])#pixel counts for intensities 0 through 9

cum_hist = hist_two.cumsum()
print(cum_hist[:10])
print(cum_hist[-1])# should equal the total number of pixels in the image

test = img_gray.shape[0] * img_gray.shape[1]#height * width in grayscale = total number of pixels
print(test)

#CDF (Cumulative Distribution Function)
total_pixels = img_gray.shape[0] * img_gray.shape[1]
cdf = cum_hist / total_pixels
print(cdf[:10])
print(cdf[-1])  # should be very close to 1.0

#Scale to target range and mapping table
mapping = np.floor(cdf * 255).astype(np.uint8)
print(mapping[:10])
print(mapping[-1])  # should be 255. confirms the table correctly reaches full white at the top end.
#the first 9 entries all map to 0, because their CDF values were still very small fractions, and floor(small_number × 255) rounds down to 0. Only at index 9 does the accumulated probability get high enough (0.0057 × 255 ≈ 1.46) to floor to 1
#spread out densely-populated intensities across a wider output range

#Apply the mapping to every pixel
img_equalized = mapping[img_gray]
cv2.imshow("Equalized", img_equalized)
plotHistogram(img_equalized, cumulative=False)
plotHistogram(img_equalized, cumulative=True)
"""
In Normal Histogram values are spread across the entire 0–255 range (before, everything was squeezed into roughly 80–200). the shape is spiky and full of gaps (zero-height sections between spikes), rather than smooth. This is the same "information loss" phenomenon from 5.1: equalization maps.
In the Equalized image contrast is dramatically improved and we can see much more detail in the bus.
The Cumulative Histogram is now almost a perfectly straight diagonal line, rising steadily from 0 to its max.

A perfectly straight cumulative histogram means the underlying (non-cumulative) histogram is flat/uniform — every intensity level is now represented with roughly equal frequency. 
That's literally the definition of histogram equalization — the algorithm is designed so the CDF (which you computed and used as your mapping) becomes as close to linear as possible, since the CDF itself was used to build the intensity mapping. 
This is why it's called "equalization" — it equalizes the frequency of each intensity level, which is directly visible as a straight-line cumulative histogram.
"""

# behavior on the low-contrast image from 5.1
hist_lc = cv2.calcHist([new_value_int], [0], None, [256], [0, 256]).flatten()
cum_hist_lc = hist_lc.cumsum()
total_pixels_lc = new_value_int.shape[0] * new_value_int.shape[1]
cdf_lc = cum_hist_lc / total_pixels_lc
mapping_lc = np.floor(cdf_lc * 255).astype(np.uint8)
img_equalized_lc = mapping_lc[new_value_int]

cv2.imshow("Equalized (low contrast input)", img_equalized_lc)
plotHistogram(img_equalized_lc, cumulative=False)
#Visually, the equalized low-contrast image (Image 1) looks almost identical to the equalized schrott.png result from before
"""
Histogram equalization is invariant to monotonic linear rescaling of the input. 
Because the algorithm only depends on the relative order and proportions of pixel intensities (via the CDF), not their absolute range, applying it to a contrast-reduced version of an image produces essentially the same result as applying it to the original — 
confirming that equalization recovers the relative distribution information, even though the earlier 5.1 rescaling had visually flattened the image.
"""

#5.3 Convolution
kante = cv2.imread("resources/kante.png", cv2.IMREAD_GRAYSCALE)

# F1: horizontal derivative filter
F1 = np.array([[0, 0, 0],
                    [-1, 1, 0],
                    [0, 0, 0]], dtype=np.float32)#using dtype and .float32 we store the array's values as 32bit floating-point numbers

result_f1 = cv2.filter2D(kante, -1, F1, delta=128)#-1 preserves the output depth, delta adds 128 to pixel values for visibility, F1 convolution is applied to the image kante

#Resize and display the result
cv2.namedWindow("F1 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F1 result", 300, 300)
cv2.imshow("F1 result", result_f1)

#Original image
cv2.namedWindow("original", cv2.WINDOW_NORMAL)
cv2.resizeWindow("original", 300, 300)
cv2.imshow("original", kante)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""
in the kernel only two positions are non-zero: -1 directly to the left of center, and 1 at the center itself.
Everything else (top row, bottom row, right neighbor) gets multiplied by 0 and contributes nothing.
if we take the pixel at row 1, column 3 (value 150), whose left neighbor (row 1, column 2) is 90: result = 150 - 90 = 60 then we add delta so we get 60 + 128 = 188 a value brighter than the neutral 128 gray.
if we take the pixel where nothing changes, say row 1, column 5 (value 210), whose left neighbor (row 1, column 4) is also 210: result = 210 - 210 = 0 and add delta 0 + 128 = 128  exactly neutral gray, no visible feature.
Here, current_pixel - left_neighbor is literally the discrete (pixel-by-pixel) equivalent of "how much did the brightness change as I moved one step to the right?" If nothing changes locally (flat region), the derivative is 0.
Where there's a jump (like 90→150→210 edge), the derivative is a big non-zero number — a spike.
so the stripe's derivative is not equal to zero because the pixels in it have neighbors with different values.
"""

#F2 Kernel

F2 = np.array([[0, 0, 0],
                    [0, -1, 1],
                    [0, 0, 0]], dtype=np.float32)

result_F2 = cv2.filter2D(result_f1, -1, F2, delta=128)

cv2.namedWindow("F2 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F2 result", 300, 300)
cv2.imshow("F2 result", result_F2)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""
F2 is now applied to that F1 result, computing right_neighbor - center on the F1 image.
Where F1's output transitions from gray → bright (going left to right into the bump), F2 sees right(bright) - center(gray) = positive → bright response.
Where F1's output transitions from bright → gray (coming out the other side of the bump), F2 sees right(gray) - center(bright) = negative → dark response.
So F2 is essentially detecting the edges of F1's edge — i.e., where the original edge's derivative itself started and stopped being nonzero. 
This is the discrete equivalent of taking a second derivative: the first derivative (F1) had a bump at the edge; the second derivative (F2 applied on top) shows where that bump begins (positive) and ends (negative) — the concavity of the original signal.
"""

#F3 Kernel
F3 = np.array([[0, 0, 0],
               [1, -2, 1],
               [0, 0, 0]], dtype=np.float32)

result_f3 = cv2.filter2D(kante, -1, F3, delta=128)

cv2.namedWindow("F3 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F3 result", 300, 300)
cv2.imshow("F3 result", result_f3)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""
Applying F1 then F2 sequentially produces mathematically the exact same result as applying F3 directly in one step. 
This makes sense because F3's kernel [1, -2, 1] is literally the same as combining F1 and F2: if you shift and subtract F1's formula from F2's formula ((right - center) - (center - left) = right - 2×center + left), you get exactly F3's formula. 
F3 is the composition of F1 and F2 — doing "the derivative of the derivative" in one convolution step instead of two.
F3 computes the second derivative of the image in the row (horizontal) direction.
In calculus, differentiating a function once gives you its rate of change (slope). 
Differentiating it again — taking the derivative of the derivative — gives you the second derivative, which measures the rate of change of the slope itself, i.e., how quickly the slope is changing. 
This is also called concavity: positive second derivative = curving upward, negative = curving downward, zero = no curvature (locally straight or at an inflection point)
"""

#F4 and F5

F4 = np.array([[0, 0, 0],
               [0.333, 0.333, 0.333],
               [0, 0, 0]], dtype=np.float32)

F5 = np.array([[0, 0, 0],
               [0, 1, 0],
               [0, 0, 0]], dtype=np.float32)

result_f4 = cv2.filter2D(kante, -1, F4, delta=128)
result_f5 = cv2.filter2D(kante, -1, F5, delta=128)

cv2.namedWindow("F4 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F4 result", 300, 300)
cv2.imshow("F4 result", result_f4)

cv2.namedWindow("F5 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F5 result", 300, 300)
cv2.imshow("F5 result", result_f5)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""
kante.png values are 90 (dark side) and 210 (light side), with 150 in between. 
Both F4 and F5 essentially preserve the original pixel values (F4 averages very similar neighboring values, which barely changes anything since regions are locally flat; F5 literally passes the center value through unchanged).
But then delta=128 gets added on top:

Dark region: 90 + 128 = 218
Transition: 150 + 128 = 278 → clips to 255 (can't exceed max for uint8)
Light region: 210 + 128 = 338 → clips to 255 (also clipped)

Only the darkest region (218) stays under 255 and shows as light gray; everything else saturates to pure white (Overflow/Clipping).
delta=128 made sense for F1–F3 because those filters compute differences (derivatives), which naturally center around 0 — adding 128 shifts that 0-centered range into the middle of the visible 0–255 range
But F4 and F5 don't compute differences — they pass through (or average) the original brightness values directly, which are already in a normal 0–255 range. Adding another 128 on top pushes real image values out of range entirely.
"""

result_f4 = cv2.filter2D(kante, -1, F4)  # no delta
result_f5 = cv2.filter2D(kante, -1, F5)  # no delta
cv2.namedWindow("F4 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F4 result", 300, 300)
cv2.imshow("F4 result", result_f4)
cv2.namedWindow("F5 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F5 result", 300, 300)
cv2.imshow("F5 result", result_f5)
cv2.waitKey(0)
cv2.destroyAllWindows()

"""
F5: identity filter
F5's kernel is just 1 at the center, 0 everywhere else — meaning result = 1 × center_pixel, nothing added, nothing subtracted, no neighbors involved at all. 
So the output is mathematically identical to the input — that's exactly why it looks unchanged. 
This is called an identity filter: convolving any image with it returns the same image, unmodified. 

F4: horizontal averaging (blur)
F4 averages each pixel with its left and right neighbor (each weighted 0.333, roughly ⅓). 
Near the transition, you now see an extra intermediate gray band that wasn't in the original — this is a smoothing/blur effect, similar to what we did on paper with the Gaussian kernel earlier: averaging a pixel with its neighbors softens sharp transitions.

Since this is only a 1D horizontal average (not the full 2D Gaussian like F1-F6 in your paper work), it only blurs left-right, not up-down
"""

#F6=F4-F5

F6 = np.array([[0, 0, 0],
               [0.333, -0.667, 0.333],
               [0, 0, 0]], dtype=np.float32)

result_f6 = cv2.filter2D(kante, -1, F6, delta=128)

cv2.namedWindow("F6 result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("F6 result", 300, 300)
cv2.imshow("F6 result", result_f6)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""
F6 = F3 scaled by 1/3 (since 1/3, -2/3, 1/3 = (1,-2,1) × (1/3)).
F3 kernel: [1, -2, 1] (pure second derivative)
F6 kernel: [0.333, -0.667, 0.333] (blur minus identity)

column 2 (value 90, left=90, right=150) verification:
F3: 90 - 2(90) + 150 = 60
F6: 0.333(90) - 0.667(90) + 0.333(150) = 29.97 - 60.03 + 49.95 = 19.89 ≈ 60/3

Q3:
F6 produces the exact same edge pattern as F3, just scaled down to about ⅓ the magnitude. 
After adding delta=128, this means F6's bright/dark stripes will look less extreme/less contrasty than F3's — closer to neutral gray — because the underlying deviations from 0 are three times smaller.

Why the difference exists: 
F3's kernel (1,-2,1) isn't normalized (its non-zero entries have magnitude summing to 4 in absolute value: |1|+|-2|+|1|=4), while F6's kernel (0.333,-0.667,0.333) is essentially the same shape but scaled down by the blur's normalization factor (F4 divides by 3, since it's an average of 3 pixels). 
So mathematically they detect the exact same feature (the second derivative / concavity at the edge), just with F6's response uniformly weaker due to that extra 1/3 scaling factor inherited from the averaging in F4.

Q4:
F4 = horizontal blur/smoothing; F5 = identity (no change).

Q5:
F3 currently differentiates only in the row direction (horizontal, left-right neighbors)
0    0    0
1   -2    1
0    0    0
Rotating it 90° gives you the same shape, but operating in the column direction (vertical, up-down neighbors)
0    1    0
0   -2    0
0    1    0
Adding these two together:
0    1    0
1   -4    1
0    1    0

This combined kernel takes the second derivative in both directions simultaneously (horizontal + vertical) — this is the well-known Laplacian operator, one of the most common edge/blob detectors in image processing. 
It measures the total second-order rate of change in all directions at once (not just left-right), making it sensitive to edges regardless of their orientation, not just horizontal ones.
"""