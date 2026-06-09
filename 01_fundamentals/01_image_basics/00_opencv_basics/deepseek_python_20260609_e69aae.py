
import json

cells = []

def md(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source if isinstance(source, list) else [source]
    })

def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source if isinstance(source, list) else [source]
    })

# ─────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────
md("""# 🎯 OpenCV Complete Reference Guide — A to Z
> **Focus:** Every major `cv2` function, module, flag, and API — with practical code for each.
> Work through top-to-bottom or jump to any section as a reference.

---

## 📋 Table of Contents
1. [Installation & Setup](#1)
2. [Core I/O — imread · imwrite · imshow](#2)
3. [Image Properties & Pixel Access](#3)
4. [Color Space Conversions — cvtColor](#4)
5. [Channel Operations — split · merge · mixChannels](#5)
6. [Drawing Functions](#6)
7. [Arithmetic & Bitwise Operations](#7)
8. [Geometric Transformations](#8)
9. [Remapping & Undistortion](#9)
10. [Thresholding — threshold · adaptiveThreshold](#10)
11. [Filtering & Blurring](#11)
12. [Custom Kernels & filter2D](#12)
13. [Morphological Operations — morphologyEx](#13)
14. [Image Gradients — Sobel · Scharr · Laplacian](#14)
15. [Edge Detection — Canny](#15)
16. [Hough Transforms — Lines & Circles](#16)
17. [Histograms — calcHist · equalizeHist · CLAHE](#17)
18. [Template Matching — matchTemplate](#18)
19. [Contours — findContours & full API](#19)
20. [Contour Descriptors & Shape Analysis](#20)
21. [Feature Detection — Harris · Shi-Tomasi · FAST · SIFT · ORB · AKAZE](#21)
22. [Feature Matching — BFMatcher · FLANN](#22)
23. [Homography & Perspective Stitching](#23)
24. [Image Pyramids — pyrDown · pyrUp](#24)
25. [Object Detection — CascadeClassifier](#25)
26. [Video I/O — VideoCapture · VideoWriter](#26)
27. [Background Subtraction — MOG2 · KNN](#27)
28. [Optical Flow — Lucas-Kanade · Farneback](#28)
29. [Image Segmentation — watershed · grabCut · kmeans](#29)
30. [Distance Transform & Connected Components](#30)
31. [Camera Calibration & Undistortion](#31)
32. [Stereo Vision & Depth](#32)
33. [Photo Module — Denoising · Inpainting · Stylization](#33)
34. [Deep Learning Module — cv2.dnn](#34)
35. [Machine Learning Module — cv2.ml](#35)
36. [Performance — getTickCount · useOptimized · UMat](#36)
37. [Miscellaneous Utilities](#37)
""")

# ─────────────────────────────────────────────
# 1. INSTALLATION & SETUP
# ─────────────────────────────────────────────
md("""---
<a id='1'></a>
## 1. Installation & Setup

### Packages
| Package | Description |
|---|---|
| `opencv-python` | Main package (no GUI) |
| `opencv-contrib-python` | Main + contrib modules (SIFT, SURF, etc.) |
| `opencv-python-headless` | No GUI — for servers/CI |
| `opencv-contrib-python-headless` | Contrib + no GUI |

> ⚠️ Only install **one** of the above at a time — they conflict with each other.
""")

code("""# Install (run once)
# !pip install opencv-contrib-python matplotlib numpy

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.figsize'] = (14, 6)
matplotlib.rcParams['axes.titlesize'] = 12

print("OpenCV version  :", cv2.__version__)
print("NumPy version   :", np.__version__)

# Full build info (shows what's compiled in — CUDA, FFmpeg, etc.)
print()
print(cv2.getBuildInformation())
""")

# ─────────────────────────────────────────────
# 2. CORE I/O
# ─────────────────────────────────────────────
md("""---
<a id='2'></a>
## 2. Core I/O — `imread` · `imwrite` · `imshow`

### `cv2.imread(filename, flags)`
| Flag | Value | Meaning |
|---|---|---|
| `cv2.IMREAD_COLOR` | 1 | BGR 3-channel (default) |
| `cv2.IMREAD_GRAYSCALE` | 0 | Single-channel |
| `cv2.IMREAD_UNCHANGED` | -1 | Include alpha channel |
| `cv2.IMREAD_ANYDEPTH` | 2 | 16-bit / 32-bit if present |
| `cv2.IMREAD_ANYCOLOR` | 4 | Any possible color |

> **Returns `None`** if path is wrong — always check!

### `cv2.imwrite(filename, img, params=[])`
Common `params`:
- `[cv2.IMWRITE_JPEG_QUALITY, 95]` — JPEG quality 0-100
- `[cv2.IMWRITE_PNG_COMPRESSION, 3]` — PNG compression 0-9
- `[cv2.IMWRITE_WEBP_QUALITY, 90]`

### `cv2.imshow(winname, mat)` + `cv2.waitKey(delay)`
- `waitKey(0)` — wait forever until key press
- `waitKey(25)` — wait 25 ms (use in video loops)
- Returns the ASCII code of the key pressed
""")

code("""# ── Helper: show images inside Jupyter using matplotlib ──
def show(images, titles=None, cmap=None, rows=1):
    \"\"\"Display one or more images inline. BGR→RGB conversion automatic.\"\"\"
    if not isinstance(images, (list, tuple)):
        images, titles = [images], [titles or '']
    if titles is None:
        titles = ['' for _ in images]
    cols = int(np.ceil(len(images) / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    axes = np.array(axes).flatten()
    for ax, img, title in zip(axes, images, titles):
        if img is None:
            ax.axis('off'); continue
        if len(img.shape) == 3 and img.shape[2] == 3:
            display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            display = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        else:
            display = img
        ax.imshow(display, cmap=cmap or ('gray' if len(img.shape) == 2 else None))
        ax.set_title(title); ax.axis('off')
    for ax in axes[len(images):]:
        ax.axis('off')
    plt.tight_layout(); plt.show()

# ── Create a synthetic test image (no file needed) ──
canvas = np.zeros((400, 600, 3), dtype=np.uint8)
canvas[50:200, 50:200]   = (255, 0, 0)    # blue square
canvas[100:300, 200:400] = (0, 255, 0)    # green square
canvas[150:350, 350:550] = (0, 0, 255)    # red square
show(canvas, 'Synthetic test image')
""")

code("""# ── imread flags demo ──
# Simulate reading a color image then converting flags manually
color_img  = canvas.copy()
gray_img   = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# imread with IMREAD_COLOR (default)
# img = cv2.imread('photo.jpg', cv2.IMREAD_COLOR)
# imread with IMREAD_GRAYSCALE
# img_gray = cv2.imread('photo.jpg', cv2.IMREAD_GRAYSCALE)
# imread with IMREAD_UNCHANGED (keeps alpha)
# img_alpha = cv2.imread('photo.png', cv2.IMREAD_UNCHANGED)

show([color_img, gray_img], ['IMREAD_COLOR (BGR)', 'IMREAD_GRAYSCALE'])

# ── imwrite examples ──
cv2.imwrite('/tmp/output.jpg', canvas)                                      # default JPEG
cv2.imwrite('/tmp/output_q50.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 50]) # low quality
cv2.imwrite('/tmp/output.png', canvas, [cv2.IMWRITE_PNG_COMPRESSION, 0])   # no compression
cv2.imwrite('/tmp/output.webp', canvas, [cv2.IMWRITE_WEBP_QUALITY, 90])    # WebP
print("Images saved successfully.")

# ── imencode / imdecode (in-memory I/O) ──
retval, buf = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
img_decoded = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
print(f"imencode → buffer size: {buf.size} bytes | imdecode shape: {img_decoded.shape}")
""")

# ─────────────────────────────────────────────
# 3. IMAGE PROPERTIES & PIXEL ACCESS
# ─────────────────────────────────────────────
md("""---
<a id='3'></a>
## 3. Image Properties & Pixel Access

Every OpenCV image is a **NumPy ndarray**:
- Shape `(H, W, C)` for color, `(H, W)` for grayscale
- dtype usually `uint8` (0-255), but can be `float32`, `uint16`, etc.
- Color order is **BGR** (not RGB!)
""")

code("""img = canvas.copy()

# ── Basic properties ──
print("shape :", img.shape)        # (H, W, C)
print("size  :", img.size)         # total number of elements = H*W*C
print("dtype :", img.dtype)        # uint8
h, w, c = img.shape
print(f"Height={h}  Width={w}  Channels={c}")

# ── Pixel access ──
# Single pixel (BGR order)
pixel = img[100, 300]          # row=100, col=300
print("Pixel BGR:", pixel)

# Get individual channels
b = img[100, 300, 0]
g = img[100, 300, 1]
r = img[100, 300, 2]
print(f"B={b}  G={g}  R={r}")

# Set a pixel
img[100, 300] = [255, 255, 255]

# ── item() / itemset() — faster than array indexing ──
b_val = img.item(100, 300, 0)
img.itemset((100, 300, 0), 128)

# ── Region of Interest (ROI) ──
roi = img[50:200, 50:200]           # y1:y2, x1:x2
img[50:200, 400:550] = roi          # copy ROI to another location
show(img, 'ROI copy (blue square pasted on right)')

# ── Resetting image ──
img2 = np.zeros_like(img)
img2[:] = (128, 128, 128)           # fill with gray
show(img2, 'Solid gray fill')
""")

code("""# ── dtype conversions ──
img_u8  = canvas.astype(np.uint8)
img_f32 = canvas.astype(np.float32) / 255.0   # normalize to [0,1]
img_f64 = canvas.astype(np.float64)

# convertScaleAbs — scale + offset + abs + convert to uint8
scaled = cv2.convertScaleAbs(canvas, alpha=0.5, beta=30)
show([canvas, scaled], ['Original', 'convertScaleAbs(alpha=0.5, beta=30)'])

# normalize — remap pixel values
normed = cv2.normalize(canvas, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# ── copyMakeBorder ──
border_replicate  = cv2.copyMakeBorder(canvas, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
border_reflect    = cv2.copyMakeBorder(canvas, 20, 20, 20, 20, cv2.BORDER_REFLECT)
border_constant   = cv2.copyMakeBorder(canvas, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255,255,0))
border_wrap       = cv2.copyMakeBorder(canvas, 20, 20, 20, 20, cv2.BORDER_WRAP)

show([border_replicate, border_reflect, border_constant, border_wrap],
     ['BORDER_REPLICATE', 'BORDER_REFLECT', 'BORDER_CONSTANT (yellow)', 'BORDER_WRAP'])
""")

# ─────────────────────────────────────────────
# 4. COLOR SPACE CONVERSIONS
# ─────────────────────────────────────────────
md("""---
<a id='4'></a>
## 4. Color Space Conversions — `cv2.cvtColor`

### `cv2.cvtColor(src, code)`
OpenCV has **150+ color conversion codes** (`cv2.COLOR_*`).

| Common Code | Description |
|---|---|
| `COLOR_BGR2GRAY` | BGR → Grayscale |
| `COLOR_BGR2RGB` | BGR → RGB (for matplotlib / PIL) |
| `COLOR_BGR2HSV` | BGR → Hue-Saturation-Value |
| `COLOR_BGR2HLS` | BGR → Hue-Lightness-Saturation |
| `COLOR_BGR2LAB` | BGR → CIELAB |
| `COLOR_BGR2LUV` | BGR → CIE Luv |
| `COLOR_BGR2YCrCb` | BGR → YCrCb (used in JPEG) |
| `COLOR_BGR2XYZ` | BGR → CIE XYZ |
| `COLOR_BGR2YUV` | BGR → YUV |
| `COLOR_GRAY2BGR` | Grayscale → BGR (3-ch) |
| `COLOR_RGB2BGR` | RGB → BGR |
| `COLOR_HSV2BGR` | HSV → BGR |
| `COLOR_BayerBG2BGR` | Bayer pattern → BGR |
| `COLOR_BGR2BGRA` | Add alpha channel |
| `COLOR_BGRA2BGR` | Remove alpha channel |

**HSV ranges in OpenCV (uint8):**  H: 0-179, S: 0-255, V: 0-255
""")

code("""img = canvas.copy()

gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv     = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
hls     = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
ycrcb   = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
yuv     = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
xyz     = cv2.cvtColor(img, cv2.COLOR_BGR2XYZ)
luv     = cv2.cvtColor(img, cv2.COLOR_BGR2LUV)

show([gray, hsv, hls, lab],
     ['GRAY', 'HSV', 'HLS', 'LAB'])
show([ycrcb, yuv, xyz, luv],
     ['YCrCb', 'YUV', 'XYZ', 'LUV'])
""")

code("""# ── HSV color range masking (key technique) ──
# Create a colorful test scene
scene = np.zeros((300, 600, 3), dtype=np.uint8)
scene[0:300, 0:200]   = (30, 200, 30)    # green region
scene[0:300, 200:400] = (0, 0, 220)      # red region
scene[0:300, 400:600] = (220, 180, 0)    # cyan region

hsv_scene = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)

# Red has two ranges in HSV (wraps around 0/180)
lower_red1 = np.array([0,   120, 70])
upper_red1 = np.array([10,  255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

mask_red1 = cv2.inRange(hsv_scene, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv_scene, lower_red2, upper_red2)
mask_red  = cv2.bitwise_or(mask_red1, mask_red2)

# Green range
lower_green = np.array([35, 80, 40])
upper_green = np.array([85, 255, 255])
mask_green = cv2.inRange(hsv_scene, lower_green, upper_green)

result_red   = cv2.bitwise_and(scene, scene, mask=mask_red)
result_green = cv2.bitwise_and(scene, scene, mask=mask_green)

show([scene, mask_red, result_red, mask_green, result_green],
     ['Original', 'Red Mask', 'Red Extracted', 'Green Mask', 'Green Extracted'],
     rows=2)
""")

# ─────────────────────────────────────────────
# 5. CHANNEL OPERATIONS
# ─────────────────────────────────────────────
md("""---
<a id='5'></a>
## 5. Channel Operations — `split` · `merge` · `mixChannels`

| Function | Description |
|---|---|
| `cv2.split(src)` | Split multi-channel image into list of single-channel planes |
| `cv2.merge(mv)` | Merge list of single-channel planes into multi-channel image |
| `cv2.mixChannels(src, dst, fromTo)` | Fine-grained channel remapping |
| `cv2.extractChannel(src, coi)` | Extract one channel by index |
| `cv2.insertChannel(src, dst, coi)` | Insert channel into multi-channel image |
""")

code("""img = canvas.copy()

# ── split ──
b, g, r = cv2.split(img)
print("Blue channel shape:", b.shape, "dtype:", b.dtype)

# Visualize each channel as grayscale
show([b, g, r], ['B channel', 'G channel', 'R channel'])

# ── merge ──
img_merged = cv2.merge([b, g, r])
print("Merged shape:", img_merged.shape)

# Swap channels: BGR → GBR
swapped = cv2.merge([g, b, r])
show([img, swapped], ['Original BGR', 'Swapped GBR'])

# ── mixChannels — advanced remapping ──
# fromTo pairs: [src_ch, dst_ch, src_ch, dst_ch, ...]
# Reverse channel order BGR → RGB using mixChannels
src = [img]
dst = [np.zeros_like(img)]
from_to = [2, 0,   # src ch2 (R) → dst ch0
           1, 1,   # src ch1 (G) → dst ch1
           0, 2]   # src ch0 (B) → dst ch2
cv2.mixChannels(src, dst, from_to)
show([img, dst[0]], ['Original', 'BGR→RGB via mixChannels'])

# ── Alpha channel (BGRA) ──
bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
alpha = bgra[:, :, 3]
print("BGRA shape:", bgra.shape)

# Set custom alpha gradient
alpha_gradient = np.tile(np.linspace(0, 255, img.shape[1], dtype=np.uint8), (img.shape[0], 1))
bgra[:, :, 3] = alpha_gradient
b2, g2, r2, a2 = cv2.split(bgra)
show([b2, g2, r2, a2], ['B', 'G', 'R', 'A (gradient)'])
""")

# ─────────────────────────────────────────────
# 6. DRAWING FUNCTIONS
# ─────────────────────────────────────────────
md("""---
<a id='6'></a>
## 6. Drawing Functions

All drawing functions work **in-place** (modify the image directly).  
Use `.copy()` before drawing if you want to preserve the original.

### Parameters common to all drawing functions
- `img` — destination image (modified in-place)
- `color` — `(B, G, R)` tuple for BGR; scalar for grayscale
- `thickness` — line width in px; **-1** → filled shape
- `lineType` — `cv2.LINE_8` (default), `cv2.LINE_AA` (antialiased), `cv2.LINE_4`
- `shift` — fractional bits in coordinates (default 0)

| Function | Signature |
|---|---|
| `cv2.line` | `(img, pt1, pt2, color, thickness, lineType)` |
| `cv2.arrowedLine` | `(img, pt1, pt2, color, thickness, tipLength=0.1)` |
| `cv2.rectangle` | `(img, pt1, pt2, color, thickness)` |
| `cv2.circle` | `(img, center, radius, color, thickness)` |
| `cv2.ellipse` | `(img, center, axes, angle, startAngle, endAngle, color, thickness)` |
| `cv2.polylines` | `(img, pts, isClosed, color, thickness)` |
| `cv2.fillPoly` | `(img, pts, color)` |
| `cv2.putText` | `(img, text, org, fontFace, fontScale, color, thickness)` |
| `cv2.drawMarker` | `(img, position, color, markerType, markerSize, thickness)` |
""")

code("""draw = np.ones((600, 900, 3), dtype=np.uint8) * 30  # dark background

# ── Lines ──
cv2.line(draw, (20, 20), (200, 20), (255, 255, 255), 2, cv2.LINE_AA)
cv2.line(draw, (20, 40), (200, 40), (0, 200, 255),  4, cv2.LINE_8)
cv2.arrowedLine(draw, (20, 70), (200, 70), (0, 255, 0), 2, tipLength=0.15)

# ── Rectangles ──
cv2.rectangle(draw, (20, 100), (200, 200), (255, 100, 0), 2)          # outline
cv2.rectangle(draw, (220, 100), (400, 200), (255, 100, 0), -1)        # filled
cv2.rectangle(draw, (420, 100), (600, 200), (0, 255, 255), 3, cv2.LINE_AA)

# ── Circles ──
cv2.circle(draw, (100, 280), 60, (0, 100, 255), 3)           # outline
cv2.circle(draw, (300, 280), 60, (0, 100, 255), -1)          # filled
cv2.circle(draw, (500, 280), 60, (100, 255, 100), -1)
cv2.circle(draw, (500, 280), 40, (30, 30, 30), -1)           # "donut"

# ── Ellipses ──
# ellipse(img, center, (a, b), angle, start, end, color, thickness)
cv2.ellipse(draw, (100, 420), (80, 40),  0,   0, 360, (255, 0, 255), 2)
cv2.ellipse(draw, (300, 420), (80, 40), 45,   0, 360, (255, 200, 0), -1)
cv2.ellipse(draw, (500, 420), (80, 40),  0,  45, 270, (0, 200, 255), 3)  # arc

# ── Polygons ──
pts_star = np.array([[700, 100],[720, 160],[780, 160],[732, 200],
                      [752, 260],[700, 222],[648, 260],[668, 200],
                      [620, 160],[680, 160]], dtype=np.int32)
cv2.polylines(draw, [pts_star], True, (0, 200, 255), 2, cv2.LINE_AA)

pts_triangle = np.array([[820, 100],[870, 200],[770, 200]], dtype=np.int32)
cv2.fillPoly(draw, [pts_triangle], (0, 255, 150))

# ── Text ──
fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN,
         cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX]
font_names = ['SIMPLEX','PLAIN','DUPLEX','COMPLEX','TRIPLEX','SCRIPT']
for i, (font, name) in enumerate(zip(fonts, font_names)):
    cv2.putText(draw, f'{name}: OpenCV 4.x', (20 + i%3*280, 500 + (i//3)*50),
                font, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

# ── Markers ──
marker_types = [cv2.MARKER_CROSS, cv2.MARKER_TILTED_CROSS, cv2.MARKER_STAR,
                cv2.MARKER_DIAMOND, cv2.MARKER_SQUARE, cv2.MARKER_TRIANGLE_UP]
for i, mt in enumerate(marker_types):
    cv2.drawMarker(draw, (700 + i*35, 420), (0,200,255), mt, 20, 2, cv2.LINE_AA)

# ── getTextSize — measure text before drawing ──
text = "Hello OpenCV"
(tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
print(f"Text size: width={tw}, height={th}, baseline={baseline}")
# Draw text centered
cx = (draw.shape[1] - tw) // 2
cv2.putText(draw, text, (cx, 570), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,100), 2, cv2.LINE_AA)

show(draw, 'All Drawing Functions')
""")

# ─────────────────────────────────────────────
# 7. ARITHMETIC & BITWISE OPERATIONS
# ─────────────────────────────────────────────
md("""---
<a id='7'></a>
## 7. Arithmetic & Bitwise Operations

OpenCV arithmetic functions use **saturating arithmetic** (values clamp to 0-255) — unlike NumPy which wraps.

| Function | Description |
|---|---|
| `cv2.add(src1, src2)` | Saturating addition |
| `cv2.subtract(src1, src2)` | Saturating subtraction |
| `cv2.multiply(src1, src2, scale)` | Element-wise multiply |
| `cv2.divide(src1, src2, scale)` | Element-wise divide |
| `cv2.addWeighted(src1, α, src2, β, γ)` | Blending: `α·src1 + β·src2 + γ` |
| `cv2.absdiff(src1, src2)` | Absolute difference |
| `cv2.bitwise_and(src1, src2, mask)` | Bitwise AND |
| `cv2.bitwise_or(src1, src2, mask)` | Bitwise OR |
| `cv2.bitwise_xor(src1, src2, mask)` | Bitwise XOR |
| `cv2.bitwise_not(src, mask)` | Bitwise NOT (invert) |
| `cv2.accumulate(src, dst, mask)` | Accumulate into float dst |
| `cv2.accumulateWeighted(src, dst, alpha)` | Running average |
""")

code("""a = np.zeros((200, 300, 3), dtype=np.uint8)
b2 = np.zeros((200, 300, 3), dtype=np.uint8)
a[20:180, 20:160]   = (200, 100, 50)
b2[50:150, 100:280] = (50, 200, 150)

# ── add vs NumPy add ──
cv_add  = cv2.add(a, b2)        # saturates at 255
np_add  = a + b2                # wraps (overflow)
show([a, b2, cv_add, np_add],
     ['Image A', 'Image B', 'cv2.add (saturate)', 'np add (wrap)'])

# ── addWeighted — image blending / alpha compositing ──
blend_50 = cv2.addWeighted(a, 0.5, b2, 0.5, 0)     # 50/50
blend_30 = cv2.addWeighted(a, 0.3, b2, 0.7, 0)     # 30/70
bright   = cv2.addWeighted(a, 1.0, b2, 1.0, 30)    # gamma=30 brightens

show([blend_50, blend_30, bright],
     ['50/50 blend', '30/70 blend', 'blend + gamma=30'])

# ── absdiff — change detection ──
diff = cv2.absdiff(a, b2)
show([a, b2, diff], ['A', 'B', 'absdiff(A, B)'])
""")

code("""# ── Bitwise operations + masking ──
img1 = np.zeros((200, 400, 3), dtype=np.uint8)
img2 = np.zeros((200, 400, 3), dtype=np.uint8)
cv2.rectangle(img1, (40, 40), (200, 160), (255, 255, 255), -1)
cv2.circle(img2, (250, 100), 80, (255, 255, 255), -1)

band = cv2.bitwise_and(img1, img2)
bor  = cv2.bitwise_or(img1, img2)
bxor = cv2.bitwise_xor(img1, img2)
bnot = cv2.bitwise_not(img1)

show([img1, img2, band, bor, bxor, bnot],
     ['img1', 'img2', 'AND', 'OR', 'XOR', 'NOT(img1)'], rows=2)

# ── Practical masking: put a colored logo on a background ──
bg   = canvas.copy()
logo = np.zeros((120, 120, 3), dtype=np.uint8)
cv2.circle(logo, (60, 60), 55, (0, 165, 255), -1)
cv2.putText(logo, 'CV', (20, 75), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)

logo_gray  = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)
_, mask    = cv2.threshold(logo_gray, 10, 255, cv2.THRESH_BINARY)
mask_inv   = cv2.bitwise_not(mask)

roi = bg[10:130, 10:130]
bg_masked   = cv2.bitwise_and(roi, roi, mask=mask_inv)   # black out logo area
logo_masked = cv2.bitwise_and(logo, logo, mask=mask)     # keep only logo pixels
combined    = cv2.add(bg_masked, logo_masked)
bg[10:130, 10:130] = combined

show(bg, 'Logo overlaid via bitwise masking')
""")

# ─────────────────────────────────────────────
# 8. GEOMETRIC TRANSFORMATIONS
# ─────────────────────────────────────────────
md("""---
<a id='8'></a>
## 8. Geometric Transformations

### Interpolation Flags (used in resize, warpAffine, warpPerspective)
| Flag | Description |
|---|---|
| `cv2.INTER_NEAREST` | Nearest-neighbor (fastest, pixelated) |
| `cv2.INTER_LINEAR` | Bilinear (default, good quality) |
| `cv2.INTER_CUBIC` | Bicubic (slower, sharper) |
| `cv2.INTER_LANCZOS4` | Lanczos (best quality, slowest) |
| `cv2.INTER_AREA` | Best for downscaling |
| `cv2.INTER_LINEAR_EXACT` | Exact bilinear |

### Border Modes (used in warpAffine, etc.)
`BORDER_CONSTANT`, `BORDER_REPLICATE`, `BORDER_REFLECT`, `BORDER_REFLECT_101`, `BORDER_WRAP`, `BORDER_TRANSPARENT`
""")

code("""img = canvas.copy()
h, w = img.shape[:2]

# ──────────────────────────────────────────
# cv2.resize(src, dsize, fx, fy, interpolation)
# ──────────────────────────────────────────
r_half   = cv2.resize(img, (w//2, h//2))                           # explicit size
r_double = cv2.resize(img, None, fx=2, fy=2)                       # scale factor
r_lanc   = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_LANCZOS4)
r_area   = cv2.resize(img, (w//3, h//3), interpolation=cv2.INTER_AREA)
print("Original:", img.shape, "→ Half:", r_half.shape, "→ Double:", r_double.shape)
show([img, r_half, r_area, r_double],
     ['Original', 'Resize ½', 'Resize ⅓ INTER_AREA', 'Resize ×2'])

# ──────────────────────────────────────────
# cv2.warpAffine(src, M, dsize, flags, borderMode, borderValue)
# ──────────────────────────────────────────

# Translation matrix  [[1, 0, tx], [0, 1, ty]]
tx, ty = 80, 50
M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
translated = cv2.warpAffine(img, M_trans, (w, h),
                             borderMode=cv2.BORDER_REPLICATE)

# Rotation: getRotationMatrix2D(center, angle_deg, scale)
center = (w//2, h//2)
M_rot30  = cv2.getRotationMatrix2D(center, 30, 1.0)    # 30° CCW, no scale
M_rot45s = cv2.getRotationMatrix2D(center, 45, 0.7)    # 45° CCW, shrink
rotated  = cv2.warpAffine(img, M_rot30, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(50,50,50))
rot_scaled = cv2.warpAffine(img, M_rot45s, (w, h))

show([translated, rotated, rot_scaled],
     ['Translation (80,50)', 'Rotation 30°', 'Rotation 45° + scale 0.7'])
""")

code("""img = canvas.copy()
h, w = img.shape[:2]

# ──────────────────────────────────────────
# Affine transform from 3 point pairs
# ──────────────────────────────────────────
pts1 = np.float32([[50,50], [250,50], [50,250]])
pts2 = np.float32([[80,100],[300,50],[100,320]])
M_affine = cv2.getAffineTransform(pts1, pts2)
affine = cv2.warpAffine(img, M_affine, (w, h))
show([img, affine], ['Original', 'Affine from 3 points'])

# ──────────────────────────────────────────
# Perspective transform (homography) from 4 point pairs
# cv2.getPerspectiveTransform(src4pts, dst4pts)
# cv2.warpPerspective(src, M, dsize)
# ──────────────────────────────────────────
pts_src = np.float32([[100, 50], [500, 50], [550, 350], [50, 350]])
pts_dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
M_persp = cv2.getPerspectiveTransform(pts_src, pts_dst)
warped  = cv2.warpPerspective(img, M_persp, (w, h))

# Draw the quad on the original
vis = img.copy()
cv2.polylines(vis, [pts_src.astype(int)], True, (0,255,255), 2)
show([vis, warped], ['Quad selected', 'Perspective-corrected'])

# ──────────────────────────────────────────
# cv2.flip(src, flipCode)
#   0  = vertical axis flip
#   1  = horizontal axis flip
#  -1  = both axes
# ──────────────────────────────────────────
flip_v  = cv2.flip(img, 0)
flip_h  = cv2.flip(img, 1)
flip_b  = cv2.flip(img, -1)
show([img, flip_v, flip_h, flip_b],
     ['Original', 'flip(0) vertical', 'flip(1) horizontal', 'flip(-1) both'])

# ── cv2.transpose ──
transposed = cv2.transpose(img)
show([img, transposed], ['Original', 'Transposed'])
""")

# ─────────────────────────────────────────────
# 9. REMAPPING
# ─────────────────────────────────────────────
md("""---
<a id='9'></a>
## 9. Remapping — `cv2.remap`

`cv2.remap(src, map1, map2, interpolation, borderMode, borderValue)`

Creates arbitrary geometric transformations by specifying where each output pixel comes from in the source image.
- `map1`, `map2`: x and y coordinate maps (float32 or int16+uint16 pair)
- Very flexible — used for lens correction, fisheye, barrel distortion, etc.
""")

code("""img = canvas.copy()
h, w = img.shape[:2]

# ── Barrel distortion effect ──
K = np.float32([[w*0.9, 0, w/2], [0, w*0.9, h/2], [0,0,1]])  # camera matrix
dist_barrel = np.float32([-0.3, 0, 0, 0, 0])                  # barrel distortion
dist_pincush = np.float32([0.3, 0, 0, 0, 0])                  # pincushion

map1_b, map2_b = cv2.initUndistortRectifyMap(K, dist_barrel,  None, K, (w,h), cv2.CV_32FC1)
map1_p, map2_p = cv2.initUndistortRectifyMap(K, dist_pincush, None, K, (w,h), cv2.CV_32FC1)

barrel   = cv2.remap(img, map1_b, map2_b, cv2.INTER_LINEAR)
pincush  = cv2.remap(img, map1_p, map2_p, cv2.INTER_LINEAR)

# ── Wave / Ripple distortion (custom maps) ──
map_x = np.zeros((h, w), dtype=np.float32)
map_y = np.zeros((h, w), dtype=np.float32)
for y in range(h):
    for x in range(w):
        map_x[y, x] = x + 20 * np.sin(y / 20.0)
        map_y[y, x] = y + 20 * np.sin(x / 20.0)
wave = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# ── Vectorized wave (much faster) ──
xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
map_x2 = xx + 15 * np.sin(yy / 15.0).astype(np.float32)
map_y2 = yy + 15 * np.sin(xx / 15.0).astype(np.float32)
wave2 = cv2.remap(img, map_x2, map_y2, cv2.INTER_LINEAR)

show([img, barrel, pincush, wave2],
     ['Original', 'Barrel distortion', 'Pincushion distortion', 'Wave distortion'])
""")

# ─────────────────────────────────────────────
# 10. THRESHOLDING
# ─────────────────────────────────────────────
md("""---
<a id='10'></a>
## 10. Thresholding — `threshold` · `adaptiveThreshold`

### `cv2.threshold(src, thresh, maxval, type) → retval, dst`
Input must be **grayscale**.

| Type | Description |
|---|---|
| `THRESH_BINARY` | > thresh → maxval, else 0 |
| `THRESH_BINARY_INV` | > thresh → 0, else maxval |
| `THRESH_TRUNC` | > thresh → thresh, else unchanged |
| `THRESH_TOZERO` | > thresh → unchanged, else 0 |
| `THRESH_TOZERO_INV` | > thresh → 0, else unchanged |
| `THRESH_OTSU` | Auto threshold (add to any above) |
| `THRESH_TRIANGLE` | Triangle algorithm auto threshold |

### `cv2.adaptiveThreshold(src, maxval, adaptiveMethod, thresholdType, blockSize, C)`
| adaptiveMethod | Description |
|---|---|
| `ADAPTIVE_THRESH_MEAN_C` | Mean of neighborhood − C |
| `ADAPTIVE_THRESH_GAUSSIAN_C` | Gaussian-weighted mean − C |
- `blockSize` must be odd (3, 5, 7, …)
- `C` is subtracted from the computed threshold
""")

code("""# Create grayscale gradient test image
grad = np.zeros((200, 600), dtype=np.uint8)
for x in range(600):
    grad[:, x] = int(x / 600 * 255)

# Add some shapes on top
grad2 = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# ── Simple thresholding ──
_, bin_thresh  = cv2.threshold(grad2, 100, 255, cv2.THRESH_BINARY)
_, bin_inv     = cv2.threshold(grad2, 100, 255, cv2.THRESH_BINARY_INV)
_, trunc       = cv2.threshold(grad2, 100, 255, cv2.THRESH_TRUNC)
_, tozero      = cv2.threshold(grad2, 100, 255, cv2.THRESH_TOZERO)
_, tozero_inv  = cv2.threshold(grad2, 100, 255, cv2.THRESH_TOZERO_INV)

show([grad2, bin_thresh, bin_inv, trunc, tozero, tozero_inv],
     ['Original', 'BINARY', 'BINARY_INV', 'TRUNC', 'TOZERO', 'TOZERO_INV'], rows=2)

# ── Otsu's thresholding ──
otsu_val, otsu_img = cv2.threshold(grad2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Otsu's automatic threshold value: {otsu_val}")

# ── Triangle method ──
tri_val, tri_img = cv2.threshold(grad2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
print(f"Triangle threshold value: {tri_val}")

show([otsu_img, tri_img], [f'Otsu (thresh={otsu_val:.0f})', f'Triangle (thresh={tri_val:.0f})'])
""")

code("""# ── Adaptive thresholding ──
# Create image with uneven lighting
noisy = grad2.copy()
noise = np.random.normal(0, 20, grad2.shape).astype(np.int16)
noisy = np.clip(noisy.astype(np.int16) + noise, 0, 255).astype(np.uint8)

# Global threshold fails on uneven lighting
_, global_thresh = cv2.threshold(noisy, 127, 255, cv2.THRESH_BINARY)

# Adaptive mean: each pixel's threshold = mean of blockSize×blockSize neighborhood − C
adapt_mean = cv2.adaptiveThreshold(noisy, 255,
                                    cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 21, 5)

# Adaptive Gaussian: weighted by Gaussian kernel
adapt_gauss = cv2.adaptiveThreshold(noisy, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, 5)

show([noisy, global_thresh, adapt_mean, adapt_gauss],
     ['Noisy input', 'Global thresh=127', 'Adaptive MEAN', 'Adaptive GAUSSIAN'])
""")

# ─────────────────────────────────────────────
# 11. FILTERING & BLURRING
# ─────────────────────────────────────────────
md("""---
<a id='11'></a>
## 11. Filtering & Blurring

| Function | Description |
|---|---|
| `cv2.blur(src, ksize)` | Normalized box (averaging) filter |
| `cv2.boxFilter(src, ddepth, ksize, normalize)` | Box filter with depth control |
| `cv2.GaussianBlur(src, ksize, sigmaX, sigmaY)` | Gaussian kernel blur |
| `cv2.medianBlur(src, ksize)` | Median filter — best for salt & pepper noise |
| `cv2.bilateralFilter(src, d, sigmaColor, sigmaSpace)` | Edge-preserving smooth |
| `cv2.stackBlur(src, ksize)` | Fast approximate Gaussian (OpenCV 4.7+) |
| `cv2.sepFilter2D` | Separable kernel filter |
| `cv2.sqrBoxFilter` | Sum of squares box filter |

> `ksize` must be a **positive odd integer tuple** `(W, H)` for Gaussian; an integer for medianBlur.
> For `GaussianBlur`: sigmaX=0 computes sigma from ksize automatically.
> For `bilateralFilter`: `d=-1` → computed from `sigmaSpace`; `d=9` is good.
""")

code("""# Add noise to test image
noisy_img = canvas.astype(np.float32)
noise = np.random.normal(0, 25, canvas.shape)
noisy_img = np.clip(noisy_img + noise, 0, 255).astype(np.uint8)
# Salt & pepper noise
sp = noisy_img.copy()
rng = np.random.default_rng(42)
sp_flat = sp.reshape(-1, 3)
n_salt = int(0.03 * sp_flat.shape[0])
sp_flat[rng.choice(sp_flat.shape[0], n_salt, replace=False)] = 255
sp_flat[rng.choice(sp_flat.shape[0], n_salt, replace=False)] = 0

# ── All blur functions ──
blur_avg     = cv2.blur(noisy_img, (9, 9))
blur_gauss5  = cv2.GaussianBlur(noisy_img, (9, 9), 0)
blur_gauss15 = cv2.GaussianBlur(noisy_img, (21, 21), 0)
blur_median3 = cv2.medianBlur(sp, 3)
blur_median7 = cv2.medianBlur(sp, 7)
blur_bi      = cv2.bilateralFilter(noisy_img, 15, 75, 75)
blur_box     = cv2.boxFilter(noisy_img, -1, (9,9), normalize=True)

show([noisy_img, blur_avg, blur_gauss5, blur_gauss15],
     ['Gaussian noise', 'blur avg (9×9)', 'GaussianBlur (9×9)', 'GaussianBlur (21×21)'])
show([sp, blur_median3, blur_median7, blur_bi],
     ['Salt & pepper', 'medianBlur (3)', 'medianBlur (7)', 'bilateralFilter (edge-preserving)'])
""")

code("""# ── bilateralFilter — edge preservation demo ──
# Create a sharp-edged test image
sharp = np.zeros((200, 400, 3), dtype=np.uint8)
cv2.rectangle(sharp, (50, 50), (350, 150), (200, 100, 50), -1)
noisy_sharp = np.clip(sharp.astype(np.float32) + np.random.normal(0,30,sharp.shape), 0,255).astype(np.uint8)

gauss_result = cv2.GaussianBlur(noisy_sharp, (15,15), 0)
bi_result    = cv2.bilateralFilter(noisy_sharp, 15, 100, 100)

show([noisy_sharp, gauss_result, bi_result],
     ['Noisy sharp edges', 'GaussianBlur (blurs edges)', 'bilateralFilter (preserves edges)'])

# ── GaussianBlur sigma control ──
sigs = [1, 5, 15, 30]
blurred = [cv2.GaussianBlur(canvas, (0,0), s) for s in sigs]
show(blurred, [f'σ = {s}' for s in sigs])
""")

# ─────────────────────────────────────────────
# 12. CUSTOM KERNELS & filter2D
# ─────────────────────────────────────────────
md("""---
<a id='12'></a>
## 12. Custom Kernels & `filter2D`

`cv2.filter2D(src, ddepth, kernel, anchor, delta, borderType)`
- `ddepth = -1` keeps same depth as source
- `anchor = (-1,-1)` centers the kernel
- `delta` is added to results before storing

### Common hand-crafted kernels
""")

code("""img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)

# ── Sharpening kernels ──
k_sharpen  = np.array([[ 0,-1, 0],
                        [-1, 5,-1],
                        [ 0,-1, 0]], dtype=np.float32)

k_sharpen2 = np.array([[-1,-1,-1],
                        [-1, 9,-1],
                        [-1,-1,-1]], dtype=np.float32)

k_unsharp  = -(np.array([[ 1, 4, 6, 4, 1],
                           [ 4,16,24,16, 4],
                           [ 6,24,-476,24,6],
                           [ 4,16,24,16, 4],
                           [ 1, 4, 6, 4, 1]], dtype=np.float32) / -256)

# ── Edge kernels ──
k_edge_h = np.array([[-1,-1,-1],[0,0,0],[1,1,1]], dtype=np.float32)   # horizontal
k_edge_v = np.array([[-1,0,1],[-1,0,1],[-1,0,1]], dtype=np.float32)   # vertical

# ── Emboss ──
k_emboss = np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=np.float32)

# ── Box average ──
k_box = np.ones((5,5), dtype=np.float32) / 25.0

# Apply all
sharpen  = cv2.filter2D(canvas, -1, k_sharpen)
sharpen2 = cv2.filter2D(canvas, -1, k_sharpen2)
edge_h   = cv2.convertScaleAbs(cv2.filter2D(canvas, cv2.CV_32F, k_edge_h))
edge_v   = cv2.convertScaleAbs(cv2.filter2D(canvas, cv2.CV_32F, k_edge_v))
emboss   = cv2.convertScaleAbs(cv2.filter2D(canvas, cv2.CV_32F, k_emboss) + 128)
box_avg  = cv2.filter2D(canvas, -1, k_box)

show([canvas, sharpen, sharpen2, box_avg],
     ['Original', 'Sharpen (5-cross)', 'Sharpen (9-cross)', 'Box avg 5×5'])
show([edge_h, edge_v, emboss],
     ['Horizontal edges', 'Vertical edges', 'Emboss'])

# ── getGaussianKernel ──
gauss_k = cv2.getGaussianKernel(11, 2.0)   # 1D; outer product gives 2D
gauss_2d = gauss_k @ gauss_k.T
print("1D Gaussian kernel (11, σ=2):")
print(np.round(gauss_k.flatten(), 4))
print("2D Gaussian kernel range:", gauss_2d.min(), "→", gauss_2d.max())

# ── sepFilter2D — separable filter (more efficient) ──
# Gaussian blur via sepFilter2D
gk = cv2.getGaussianKernel(15, 5)
sep_result = cv2.sepFilter2D(canvas, -1, gk, gk)
show([canvas, sep_result], ['Original', 'sepFilter2D Gaussian'])
""")

# ─────────────────────────────────────────────
# 13. MORPHOLOGICAL OPERATIONS
# ─────────────────────────────────────────────
md("""---
<a id='13'></a>
## 13. Morphological Operations — `morphologyEx`

All morph ops act on binary or grayscale images.

### Structuring Elements — `cv2.getStructuringElement(shape, ksize)`
| Shape | Code |
|---|---|
| Rectangle | `cv2.MORPH_RECT` |
| Ellipse/disk | `cv2.MORPH_ELLIPSE` |
| Cross | `cv2.MORPH_CROSS` |

### Operations — `cv2.morphologyEx(src, op, kernel, iterations)`
| Op constant | Description |
|---|---|
| `MORPH_ERODE` | Erosion — shrinks foreground |
| `MORPH_DILATE` | Dilation — expands foreground |
| `MORPH_OPEN` | Erosion → Dilation: removes small objects |
| `MORPH_CLOSE` | Dilation → Erosion: fills small holes |
| `MORPH_GRADIENT` | Dilation − Erosion: edge outline |
| `MORPH_TOPHAT` | src − open(src): bright spots on dark bg |
| `MORPH_BLACKHAT` | close(src) − src: dark spots on bright bg |
| `MORPH_HITMISS` | Hit-or-miss: exact pattern matching |

Direct: `cv2.erode(src, kernel, iterations)`, `cv2.dilate(src, kernel, iterations)`
""")

code("""# Build a binary test image
binary = np.zeros((300, 500), dtype=np.uint8)
cv2.rectangle(binary, (30, 30),  (200, 150), 255, -1)
cv2.circle(binary,    (350, 100), 80,         255, -1)
cv2.circle(binary,    (100, 230), 50,          255, -1)
# Add salt & pepper noise
rng = np.random.default_rng(0)
noisy_bin = binary.copy()
idx = rng.choice(binary.size, 2000, replace=False)
noisy_bin.flat[idx[:1000]] = 255   # salt
noisy_bin.flat[idx[1000:]] = 0     # pepper

# ── Structuring elements ──
k3_rect  = cv2.getStructuringElement(cv2.MORPH_RECT,    (9, 9))
k3_ellip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
k3_cross = cv2.getStructuringElement(cv2.MORPH_CROSS,   (9, 9))

print("RECT kernel:\n",  k3_rect)
print("ELLIPSE kernel:\n", k3_ellip)
print("CROSS kernel:\n", k3_cross)

# ── All operations ──
erode    = cv2.erode(noisy_bin, k3_rect, iterations=2)
dilate   = cv2.dilate(noisy_bin, k3_rect, iterations=2)
opened   = cv2.morphologyEx(noisy_bin, cv2.MORPH_OPEN,     k3_rect)
closed   = cv2.morphologyEx(noisy_bin, cv2.MORPH_CLOSE,    k3_rect)
gradient = cv2.morphologyEx(binary,    cv2.MORPH_GRADIENT, k3_ellip)
tophat   = cv2.morphologyEx(binary,    cv2.MORPH_TOPHAT,   cv2.getStructuringElement(cv2.MORPH_RECT,(30,30)))
blackhat = cv2.morphologyEx(binary,    cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT,(30,30)))

show([noisy_bin, erode, dilate, opened, closed, gradient, tophat, blackhat],
     ['Noisy binary','Erode (×2)','Dilate (×2)','Open (denoise)','Close (fill holes)',
      'Gradient (edges)','Top Hat','Black Hat'], rows=2)
""")

code("""# ── Iterations and kernel size effects ──
shapes = []
lbls = []
k_base = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
for itr in [1, 2, 5, 10]:
    shapes.append(cv2.dilate(binary, k_base, iterations=itr))
    lbls.append(f'dilate iter={itr}')
show(shapes, lbls)

# ── Practical: remove horizontal/vertical lines ──
# Create grid-line image
grid = np.zeros((300, 300), dtype=np.uint8)
for i in range(0, 300, 20): cv2.line(grid, (0,i), (300,i), 255, 1)
for i in range(0, 300, 20): cv2.line(grid, (i,0), (i,300), 255, 1)
cv2.circle(grid, (150,150), 60, 255, -1)  # blob on top

# Remove horizontal lines
h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40,1))
no_h = cv2.morphologyEx(grid, cv2.MORPH_OPEN, h_kernel)

# Remove vertical lines
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,40))
no_v = cv2.morphologyEx(grid, cv2.MORPH_OPEN, v_kernel)

show([grid, no_h, no_v], ['Grid + blob', 'After horizontal removal', 'After vertical removal'])
""")

# ─────────────────────────────────────────────
# 14. IMAGE GRADIENTS
# ─────────────────────────────────────────────
md("""---
<a id='14'></a>
## 14. Image Gradients — `Sobel` · `Scharr` · `Laplacian`

| Function | Description |
|---|---|
| `cv2.Sobel(src, ddepth, dx, dy, ksize)` | Sobel derivative in x or y (ksize=1,3,5,7) |
| `cv2.Scharr(src, ddepth, dx, dy)` | More accurate 3×3 derivative (ksize=−1 in Sobel) |
| `cv2.Laplacian(src, ddepth, ksize)` | Laplacian (2nd derivative) |
| `cv2.spatialGradient(src)` | Returns Sobel x and y together |

- Use `ddepth=cv2.CV_64F` (or `CV_32F`) to avoid losing negative gradients
- `cv2.convertScaleAbs` converts back to uint8 for display
""")

code("""gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# ── Sobel ──
sobel_x  = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y  = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
sobel_x5 = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)

# Convert to uint8 (take absolute value first)
abs_x  = cv2.convertScaleAbs(sobel_x)
abs_y  = cv2.convertScaleAbs(sobel_y)
abs_x5 = cv2.convertScaleAbs(sobel_x5)

# Combine x and y gradients → magnitude
sobel_mag = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
# Or use numpy: magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
mag = cv2.convertScaleAbs(np.sqrt(sobel_x**2 + sobel_y**2))

show([gray, abs_x, abs_y, sobel_mag, mag],
     ['Gray', 'Sobel X', 'Sobel Y', 'Sobel combined (addWeighted)', 'Gradient magnitude'], rows=2)

# ── Scharr (more accurate than Sobel ksize=3) ──
scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
abs_sx = cv2.convertScaleAbs(scharr_x)
abs_sy = cv2.convertScaleAbs(scharr_y)

# Note: Scharr = Sobel with ksize=-1
sobel_scharr = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=-1)
show([abs_sx, abs_sy], ['Scharr X', 'Scharr Y'])

# ── Laplacian ──
lap3 = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
lap5 = cv2.Laplacian(gray, cv2.CV_64F, ksize=5)
show([cv2.convertScaleAbs(lap3), cv2.convertScaleAbs(lap5)],
     ['Laplacian ksize=3', 'Laplacian ksize=5'])

# ── Gradient direction ──
angle = np.arctan2(sobel_y, sobel_x) * 180 / np.pi
print("Gradient angle range:", angle.min(), "→", angle.max())

# ── spatialGradient ──
dx, dy = cv2.spatialGradient(gray)   # returns int16 arrays
dx_abs = cv2.convertScaleAbs(dx)
dy_abs = cv2.convertScaleAbs(dy)
show([dx_abs, dy_abs], ['spatialGradient X', 'spatialGradient Y'])
""")

# ─────────────────────────────────────────────
# 15. CANNY EDGE DETECTION
# ─────────────────────────────────────────────
md("""---
<a id='15'></a>
## 15. Edge Detection — `cv2.Canny`

`cv2.Canny(image, threshold1, threshold2, apertureSize=3, L2gradient=False)`

The Canny algorithm:
1. **Gaussian smoothing** (reduce noise)
2. **Sobel gradient** computation
3. **Non-maximum suppression** (thin edges to 1px)
4. **Double hysteresis thresholding**: strong edges kept, weak edges only kept if connected to strong

Parameters:
- `threshold1` (minVal), `threshold2` (maxVal): hysteresis thresholds
- `apertureSize`: Sobel kernel size (3, 5, 7)
- `L2gradient=True`: more accurate gradient magnitude
- Common ratio: `threshold2 = 2× or 3× threshold1`

**Auto-threshold trick**: use median pixel value to pick thresholds automatically.
""")

code("""gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5,5), 0)

# ── Basic Canny ──
edges_low   = cv2.Canny(blurred, 30,  90)
edges_mid   = cv2.Canny(blurred, 100, 200)
edges_high  = cv2.Canny(blurred, 200, 400)

show([edges_low, edges_mid, edges_high],
     ['Canny (30, 90)', 'Canny (100, 200)', 'Canny (200, 400)'])

# ── L2 gradient vs L1 ──
e_l1 = cv2.Canny(blurred, 100, 200, L2gradient=False)
e_l2 = cv2.Canny(blurred, 100, 200, L2gradient=True)
show([e_l1, e_l2], ['L1 gradient (default)', 'L2 gradient (accurate)'])

# ── apertureSize effect ──
e3 = cv2.Canny(blurred, 50, 150, apertureSize=3)
e5 = cv2.Canny(blurred, 50, 150, apertureSize=5)
e7 = cv2.Canny(blurred, 50, 150, apertureSize=7)
show([e3, e5, e7], ['apertureSize=3', 'apertureSize=5', 'apertureSize=7'])

# ── Auto-Canny: compute thresholds from median ──
def auto_canny(image, sigma=0.33):
    v = np.median(image)
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(image, lo, hi), lo, hi

auto_edges, lo, hi = auto_canny(blurred)
print(f"Auto Canny thresholds: lo={lo}, hi={hi}")
show(auto_edges, f'Auto Canny (lo={lo}, hi={hi})')

# ── Colored edges overlay ──
colored_edges = np.zeros_like(canvas)
colored_edges[auto_edges > 0] = (0, 255, 0)
overlay = cv2.addWeighted(canvas, 0.7, colored_edges, 1.0, 0)
show(overlay, 'Edges overlaid on original')
""")

# ─────────────────────────────────────────────
# 16. HOUGH TRANSFORMS
# ─────────────────────────────────────────────
md("""---
<a id='16'></a>
## 16. Hough Transforms — Lines & Circles

### `cv2.HoughLines(image, rho, theta, threshold, ...)`
- Standard Hough — returns `(ρ, θ)` pairs (line in polar form)
- `rho` = distance resolution (pixels, e.g. 1)
- `theta` = angle resolution (radians, e.g. `np.pi/180`)
- `threshold` = minimum votes

### `cv2.HoughLinesP(image, rho, theta, threshold, minLineLength, maxLineGap)`
- Probabilistic Hough — returns line **segments** `(x1,y1,x2,y2)`

### `cv2.HoughCircles(image, method, dp, minDist, param1, param2, minRadius, maxRadius)`
- `method = cv2.HOUGH_GRADIENT` or `cv2.HOUGH_GRADIENT_ALT`
- `dp` = inverse ratio of accumulator resolution (1 = full; 2 = half)
- `param1` = Canny high threshold; `param2` = accumulator threshold
""")

code("""# Build a synthetic scene with lines and circles
scene = np.zeros((400, 600, 3), dtype=np.uint8)
cv2.line(scene, (50, 50), (550, 50), (255,255,255), 2)
cv2.line(scene, (50,150), (550,350), (200,200,200), 2)
cv2.line(scene, (300,0),  (300,400), (180,180,180), 2)
cv2.line(scene, (0, 300), (600, 200),(220,220,220), 2)
cv2.circle(scene, (200,280), 70, (255,255,255), 2)
cv2.circle(scene, (450,250), 50, (200,200,200), 2)
scene = cv2.GaussianBlur(scene, (3,3), 0)
gray_scene = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray_scene, 50, 150)

# ── Standard HoughLines ──
lines = cv2.HoughLines(edges, 1, np.pi/180, 80)
hl_vis = scene.copy()
if lines is not None:
    for line in lines[:20]:
        rho, theta = line[0]
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a*rho, b*rho
        x1, y1 = int(x0 + 1000*(-b)), int(y0 + 1000*(a))
        x2, y2 = int(x0 - 1000*(-b)), int(y0 - 1000*(a))
        cv2.line(hl_vis, (x1,y1), (x2,y2), (0,0,255), 1)
    print(f"HoughLines found: {len(lines)} lines")

# ── Probabilistic HoughLinesP ──
linesP = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                          minLineLength=50, maxLineGap=15)
hlp_vis = scene.copy()
if linesP is not None:
    for seg in linesP:
        x1,y1,x2,y2 = seg[0]
        cv2.line(hlp_vis, (x1,y1), (x2,y2), (0,255,0), 2)
    print(f"HoughLinesP found: {len(linesP)} segments")

show([scene, edges, hl_vis, hlp_vis],
     ['Scene', 'Edges', 'HoughLines (full lines)', 'HoughLinesP (segments)'])
""")

code("""# ── HoughCircles ──
circle_scene = np.zeros((300, 500, 3), dtype=np.uint8)
radii = [30, 50, 40, 25, 60]
centers = [(80,150),(180,100),(300,180),(400,120),(420,220)]
for c, r in zip(centers, radii):
    cv2.circle(circle_scene, c, r, (255,255,255), 2)
circle_gray = cv2.cvtColor(circle_scene, cv2.COLOR_BGR2GRAY)
circle_gray = cv2.GaussianBlur(circle_gray, (5,5), 0)

circles = cv2.HoughCircles(circle_gray,
                            cv2.HOUGH_GRADIENT,
                            dp=1,
                            minDist=40,
                            param1=100,
                            param2=20,
                            minRadius=15,
                            maxRadius=80)

vis_c = circle_scene.copy()
if circles is not None:
    circles_int = np.round(circles[0]).astype(int)
    for (cx, cy, r) in circles_int:
        cv2.circle(vis_c, (cx, cy), r, (0, 255, 0), 2)     # circle
        cv2.circle(vis_c, (cx, cy), 2, (0, 0, 255), 3)     # center
    print(f"HoughCircles found: {len(circles_int)} circles")

show([circle_scene, vis_c], ['Input circles', f'Detected ({len(circles_int) if circles is not None else 0} circles)'])
""")

# ─────────────────────────────────────────────
# 17. HISTOGRAMS
# ─────────────────────────────────────────────
md("""---
<a id='17'></a>
## 17. Histograms — `calcHist` · `equalizeHist` · `CLAHE`

### `cv2.calcHist(images, channels, mask, histSize, ranges)`
- `images`: list of images e.g. `[img]`
- `channels`: list of channel indices e.g. `[0]`
- `mask`: optional binary mask; `None` = whole image
- `histSize`: list of bin counts e.g. `[256]`
- `ranges`: list of ranges e.g. `[0, 256]`

### `cv2.equalizeHist(src)` — histogram equalization (grayscale only)

### `cv2.createCLAHE(clipLimit, tileGridSize)` — Contrast Limited Adaptive HE

### `cv2.compareHist(H1, H2, method)` — histogram similarity
| Method | Description |
|---|---|
| `HISTCMP_CORREL` | Correlation (1 = identical) |
| `HISTCMP_CHISQR` | Chi-Square (0 = identical) |
| `HISTCMP_INTERSECT` | Intersection (higher = more similar) |
| `HISTCMP_BHATTACHARYYA` | Bhattacharyya (0 = identical) |

### `cv2.calcBackProject(images, channels, hist, ranges, scale)` — histogram back-projection
""")

code("""gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
b, g, r = cv2.split(canvas)

# ── calcHist ──
hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
hist_b    = cv2.calcHist([canvas], [0], None, [256], [0, 256])
hist_g    = cv2.calcHist([canvas], [1], None, [256], [0, 256])
hist_r    = cv2.calcHist([canvas], [2], None, [256], [0, 256])

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(hist_gray, color='gray', label='gray')
axes[0].set_title('Grayscale histogram'); axes[0].set_xlim([0,256])
axes[1].plot(hist_b, color='blue',  label='B')
axes[1].plot(hist_g, color='green', label='G')
axes[1].plot(hist_r, color='red',   label='R')
axes[1].set_title('BGR color histograms'); axes[1].set_xlim([0,256])
axes[1].legend(); plt.tight_layout(); plt.show()

# ── Masked histogram ──
mask = np.zeros(gray.shape, dtype=np.uint8)
mask[50:300, 50:300] = 255
hist_masked = cv2.calcHist([gray], [0], mask, [256], [0, 256])
hist_full   = cv2.calcHist([gray], [0], None, [256], [0, 256])
plt.figure(figsize=(10,3))
plt.plot(hist_full, color='gray', label='Full'); plt.plot(hist_masked, color='orange', label='Masked ROI')
plt.legend(); plt.title('Masked vs Full histogram'); plt.show()
""")

code("""# ── equalizeHist ──
# Works on grayscale uint8 only
dark_img = (canvas * 0.3).astype(np.uint8)
dark_gray = cv2.cvtColor(dark_img, cv2.COLOR_BGR2GRAY)
equalized = cv2.equalizeHist(dark_gray)

# For color: apply to V channel of HSV
dark_hsv = cv2.cvtColor(dark_img, cv2.COLOR_BGR2HSV)
dark_hsv[:,:,2] = cv2.equalizeHist(dark_hsv[:,:,2])
equalized_color = cv2.cvtColor(dark_hsv, cv2.COLOR_HSV2BGR)

show([dark_gray, equalized, dark_img, equalized_color],
     ['Dark gray', 'equalizeHist (gray)', 'Dark color', 'equalizeHist (HSV-V)'])

# ── CLAHE — better than equalizeHist, avoids over-amplification ──
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_gray   = clahe.apply(dark_gray)
clahe_strong = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(4, 4)).apply(dark_gray)

show([dark_gray, equalized, clahe_gray, clahe_strong],
     ['Dark', 'equalizeHist', 'CLAHE (clip=2, 8×8)', 'CLAHE (clip=8, 4×4)'])

# ── compareHist ──
H1 = cv2.calcHist([canvas], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
H2 = cv2.calcHist([cv2.flip(canvas,1)], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
H3 = cv2.calcHist([np.zeros_like(canvas)], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
cv2.normalize(H1, H1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
cv2.normalize(H2, H2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
cv2.normalize(H3, H3, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

for mname, method in [('CORREL',cv2.HISTCMP_CORREL),('CHISQR',cv2.HISTCMP_CHISQR),
                       ('INTERSECT',cv2.HISTCMP_INTERSECT),('BHATTACHARYYA',cv2.HISTCMP_BHATTACHARYYA)]:
    d12 = cv2.compareHist(H1, H2, method)
    d13 = cv2.compareHist(H1, H3, method)
    print(f"{mname:20} same-family={d12:.4f}  vs-black={d13:.4f}")
""")

# ─────────────────────────────────────────────
# 18. TEMPLATE MATCHING
# ─────────────────────────────────────────────
md("""---
<a id='18'></a>
## 18. Template Matching — `cv2.matchTemplate`

`cv2.matchTemplate(image, templ, method, result, mask)`

The output is a **result map** where each pixel represents the match quality at that location.  
Use `cv2.minMaxLoc(result)` to find the best match.

| Method | Best match | Description |
|---|---|---|
| `TM_SQDIFF` | **min** | Sum of squared differences |
| `TM_SQDIFF_NORMED` | **min** | Normalized SSD |
| `TM_CCORR` | max | Cross-correlation |
| `TM_CCORR_NORMED` | max | Normalized cross-correlation |
| `TM_CCOEFF` | max | Correlation coefficient |
| `TM_CCOEFF_NORMED` | max | Normalized correlation (−1 to 1; **best in practice**) |
""")

code("""# ── Build scene with multiple instances of a template ──
scene = np.ones((400, 700, 3), dtype=np.uint8) * 60
template = np.zeros((60, 60, 3), dtype=np.uint8)
cv2.circle(template, (30,30), 25, (50, 200, 255), -1)
cv2.putText(template, 'O', (18,42), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)

# Paste template at known locations
positions = [(80,80), (300,150), (500,250), (150,300)]
for (x,y) in positions:
    scene[y:y+60, x:x+60] = template

# Add some noise
scene = np.clip(scene.astype(np.float32) + np.random.normal(0,10,scene.shape), 0,255).astype(np.uint8)

scene_gray    = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
th, tw = template_gray.shape[:2]

methods = ['TM_SQDIFF_NORMED', 'TM_CCORR_NORMED', 'TM_CCOEFF_NORMED']
vis_list, titles = [], []
for mname in methods:
    method = getattr(cv2, mname)
    result = cv2.matchTemplate(scene_gray, template_gray, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    loc = min_loc if 'SQDIFF' in mname else max_loc
    vis = scene.copy()
    cv2.rectangle(vis, loc, (loc[0]+tw, loc[1]+th), (0,255,0), 2)
    vis_list.append(vis); titles.append(mname)
show(vis_list, titles)
""")

code("""# ── Multi-scale template matching ──
scene_gray    = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
th, tw = template_gray.shape

best = None
for scale in np.linspace(0.5, 1.5, 20):
    scaled_templ = cv2.resize(template_gray, None, fx=scale, fy=scale)
    if scaled_templ.shape[0] >= scene_gray.shape[0] or scaled_templ.shape[1] >= scene_gray.shape[1]:
        continue
    result = cv2.matchTemplate(scene_gray, scaled_templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if best is None or max_val > best[0]:
        best = (max_val, max_loc, scaled_templ.shape, scale)

val, loc, (ht,wt), sc = best
vis_ms = scene.copy()
cv2.rectangle(vis_ms, loc, (loc[0]+wt, loc[1]+ht), (0,255,0), 2)
cv2.putText(vis_ms, f'scale={sc:.2f} score={val:.3f}', (loc[0], loc[1]-5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
show(vis_ms, f'Multi-scale template match (best scale={sc:.2f})')

# ── Multiple matches with thresholding ──
result = cv2.matchTemplate(scene_gray, template_gray, cv2.TM_CCOEFF_NORMED)
threshold = 0.5
ylocs, xlocs = np.where(result >= threshold)
vis_multi = scene.copy()
for (px, py) in zip(xlocs, ylocs):
    cv2.rectangle(vis_multi, (px,py), (px+tw,py+th), (0,255,0), 2)
# Deduplicate with NMS approach
print(f"Raw matches above {threshold}: {len(xlocs)}")
show(vis_multi, 'All matches above threshold')
""")

# ─────────────────────────────────────────────
# 19. CONTOURS
# ─────────────────────────────────────────────
md("""---
<a id='19'></a>
## 19. Contours — Full `findContours` API

### `cv2.findContours(image, mode, method)`
- Input must be **binary** (use threshold or Canny)
- Returns `(contours, hierarchy)`

**Retrieval Mode:**
| Mode | Description |
|---|---|
| `RETR_EXTERNAL` | Only outermost contours |
| `RETR_LIST` | All contours, no hierarchy |
| `RETR_CCOMP` | 2-level hierarchy (outer + holes) |
| `RETR_TREE` | Full hierarchy tree |

**Approximation Method:**
| Method | Description |
|---|---|
| `CHAIN_APPROX_NONE` | All boundary points |
| `CHAIN_APPROX_SIMPLE` | Compress horizontal/vertical/diagonal |
| `CHAIN_APPROX_TC89_L1` | Teh-Chin L1 approximation |
| `CHAIN_APPROX_TC89_KCOS` | Teh-Chin KCos approximation |

### `cv2.drawContours(image, contours, contourIdx, color, thickness, hierarchy, maxLevel)`
- `contourIdx = -1` draws all contours
""")

code("""# Build a binary test image with shapes
shapes_img = np.zeros((400, 600, 3), dtype=np.uint8)
cv2.rectangle(shapes_img, (20,20),   (150,120), (255,255,255), -1)
cv2.circle(shapes_img,    (280,80),   70,        (200,200,200), -1)
cv2.circle(shapes_img,    (280,80),   30,        (0,0,0),       -1)   # hole
cv2.ellipse(shapes_img,   (480,80), (90,50), 0, 0, 360, (180,180,180), -1)
pts = np.array([[50,200],[150,250],[250,200],[200,320],[100,320]], dtype=np.int32)
cv2.fillPoly(shapes_img, [pts], (220,220,220))
cv2.circle(shapes_img,    (450,280), 80,        (160,160,160), -1)

shapes_gray = cv2.cvtColor(shapes_img, cv2.COLOR_BGR2GRAY)
_, binary_shapes = cv2.threshold(shapes_gray, 50, 255, cv2.THRESH_BINARY)

# ── findContours with different modes ──
cnts_ext,  hier_ext  = cv2.findContours(binary_shapes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts_list, hier_list = cv2.findContours(binary_shapes, cv2.RETR_LIST,     cv2.CHAIN_APPROX_SIMPLE)
cnts_tree, hier_tree = cv2.findContours(binary_shapes, cv2.RETR_TREE,     cv2.CHAIN_APPROX_SIMPLE)
cnts_cc,   hier_cc   = cv2.findContours(binary_shapes, cv2.RETR_CCOMP,    cv2.CHAIN_APPROX_SIMPLE)

print(f"RETR_EXTERNAL: {len(cnts_ext)} contours")
print(f"RETR_LIST    : {len(cnts_list)} contours")
print(f"RETR_CCOMP   : {len(cnts_cc)} contours")
print(f"RETR_TREE    : {len(cnts_tree)} contours")

# ── drawContours ──
vis_ext  = shapes_img.copy()
vis_tree = shapes_img.copy()
vis_hier = shapes_img.copy()

# Draw all external (colored by index)
colors = [(0,255,0),(255,0,0),(0,0,255),(255,255,0),(0,255,255),(255,0,255)]
for i, cnt in enumerate(cnts_ext):
    cv2.drawContours(vis_ext, cnts_ext, i, colors[i%len(colors)], 2)

# Draw TREE hierarchy with different thickness per level
for i, cnt in enumerate(cnts_tree):
    level = 0
    h = hier_tree[0][i]
    p = h[3]
    while p >= 0:
        level += 1
        p = hier_tree[0][p][3]
    cv2.drawContours(vis_tree, cnts_tree, i, (0, 255 - level*60, level*60), max(1, 3-level))

show([shapes_img, vis_ext, vis_tree],
     ['Shapes', 'RETR_EXTERNAL', 'RETR_TREE (hierarchy levels)'])
""")

# ─────────────────────────────────────────────
# 20. CONTOUR DESCRIPTORS
# ─────────────────────────────────────────────
md("""---
<a id='20'></a>
## 20. Contour Descriptors & Shape Analysis

| Function | Returns |
|---|---|
| `cv2.contourArea(cnt)` | Area in pixels |
| `cv2.arcLength(cnt, closed)` | Perimeter |
| `cv2.approxPolyDP(cnt, epsilon, closed)` | Douglas-Peucker approximation |
| `cv2.convexHull(cnt)` | Convex hull points |
| `cv2.isContourConvex(cnt)` | Boolean |
| `cv2.boundingRect(cnt)` | Upright `(x,y,w,h)` |
| `cv2.minAreaRect(cnt)` | Rotated rect `(center, (w,h), angle)` |
| `cv2.minEnclosingCircle(cnt)` | `(center, radius)` |
| `cv2.minEnclosingTriangle(cnt)` | Area, triangle vertices |
| `cv2.fitEllipse(cnt)` | Rotated rect (for ellipse fitting) |
| `cv2.fitLine(cnt, distType, ...)` | Line fitting |
| `cv2.moments(cnt)` | All moments (m00,m10,m01…) |
| `cv2.HuMoments(M)` | 7 Hu invariant moments |
| `cv2.matchShapes(cnt1, cnt2, method, param)` | Shape similarity |
| `cv2.convexityDefects(cnt, hull)` | Convexity defects |
| `cv2.pointPolygonTest(cnt, pt, measureDist)` | Point in / on / out contour |
""")

code("""# Use one contour for analysis
shapes_gray = cv2.cvtColor(shapes_img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(shapes_gray, 50, 255, cv2.THRESH_BINARY)
cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

vis = shapes_img.copy()
for cnt in cnts:
    area   = cv2.contourArea(cnt)
    perim  = cv2.arcLength(cnt, True)
    if area < 100: continue

    # Moments and centroid
    M = cv2.moments(cnt)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        cv2.circle(vis, (cx, cy), 4, (0,0,255), -1)

    # Bounding rect
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(vis, (x,y), (x+w,y+h), (255,0,0), 1)

    # Minimum area rotated rect
    rect = cv2.minAreaRect(cnt)
    box  = cv2.boxPoints(rect)               # 4 corner points
    box  = np.int32(box)
    cv2.drawContours(vis, [box], 0, (0,255,255), 1)

    # Minimum enclosing circle
    (ex,ey), radius = cv2.minEnclosingCircle(cnt)
    cv2.circle(vis, (int(ex),int(ey)), int(radius), (0,255,0), 1)

    # approxPolyDP — polygon approximation
    epsilon = 0.03 * perim
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    cv2.drawContours(vis, [approx], 0, (255,100,100), 2)

    # Convex hull
    hull = cv2.convexHull(cnt)
    cv2.polylines(vis, [hull], True, (255,255,0), 1)

    is_convex = cv2.isContourConvex(cnt)
    cv2.putText(vis, f'A={area:.0f} N={len(approx)} Conv={is_convex}',
                (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,255), 1)

show(vis, 'Contour descriptors: rect(blue) rotated-rect(cyan) circle(green) poly(pink) hull(yellow)')
""")

code("""# ── Hu moments + matchShapes ──
def get_shape(name):
    img = np.zeros((100,100), dtype=np.uint8)
    if name == 'circle': cv2.circle(img,(50,50),40,255,-1)
    elif name == 'rect':  cv2.rectangle(img,(10,10),(90,90),255,-1)
    elif name == 'tri':
        pts = np.array([[50,10],[90,90],[10,90]])
        cv2.fillPoly(img,[pts],255)
    return img

shapes_dict = {n: get_shape(n) for n in ['circle','rect','tri']}
cnts_dict = {}
for name, im in shapes_dict.items():
    c, _ = cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts_dict[name] = max(c, key=cv2.contourArea)

# Compare shapes
print("matchShapes (CONTOURS_MATCH_I2) — lower = more similar:")
names = list(cnts_dict.keys())
for i in range(len(names)):
    for j in range(i, len(names)):
        d = cv2.matchShapes(cnts_dict[names[i]], cnts_dict[names[j]],
                            cv2.CONTOURS_MATCH_I2, 0)
        print(f"  {names[i]:8} vs {names[j]:8} → {d:.6f}")

# Hu moments for circle
M = cv2.moments(cnts_dict['circle'])
hu = cv2.HuMoments(M).flatten()
print("\nHu moments (circle):", [f"{v:.4e}" for v in hu])

# ── pointPolygonTest ──
cnt_c = cnts_dict['circle']
pt_in    = (50, 50)
pt_on    = (50, 10)
pt_out   = (5,  5)
print("\npointPolygonTest (measureDist=True):")
for pt, label in [(pt_in,'inside'),(pt_on,'on edge'),(pt_out,'outside')]:
    d = cv2.pointPolygonTest(cnt_c, pt, True)
    print(f"  {label}: dist={d:.2f}")
""")

# ─────────────────────────────────────────────
# 21. FEATURE DETECTION
# ─────────────────────────────────────────────
md("""---
<a id='21'></a>
## 21. Feature Detection — Harris · Shi-Tomasi · FAST · SIFT · ORB · AKAZE

### Summary
| Detector | Function | Speed | Invariant to | Notes |
|---|---|---|---|---|
| Harris | `cornerHarris` | Fast | Rotation | Classic, manual threshold |
| Shi-Tomasi | `goodFeaturesToTrack` | Fast | Rotation | Better than Harris |
| FAST | `FastFeatureDetector_create` | Fastest | Rotation | For real-time |
| SIFT | `SIFT_create` | Slow | Scale+Rotation | Patented (free in 4.4+) |
| ORB | `ORB_create` | Fast | Scale+Rotation | Free alternative to SIFT |
| AKAZE | `AKAZE_create` | Medium | Scale+Rotation | Non-linear scale space |
| BRISK | `BRISK_create` | Fast | Scale+Rotation | Binary descriptor |
| KAZE | `KAZE_create` | Slow | Scale+Rotation | Full non-linear |

All modern detectors share the **Feature2D API**:  
`detector.detect(img)` → `List[KeyPoint]`  
`descriptor.compute(img, kpts)` → `(kpts, descriptors)`  
`detector.detectAndCompute(img, mask)` → `(kpts, descriptors)`
""")

code("""gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# ─────────────────────────────────────────
# Harris Corner Detector
# cornerHarris(src, blockSize, ksize, k)
#   blockSize = neighborhood size
#   ksize     = Sobel aperture
#   k         = Harris free parameter (0.04–0.06)
# ─────────────────────────────────────────
harris = cv2.cornerHarris(gray.astype(np.float32), blockSize=2, ksize=3, k=0.04)
harris = cv2.dilate(harris, None)   # dilate for visibility

vis_harris = canvas.copy()
vis_harris[harris > 0.01 * harris.max()] = (0, 0, 255)
print(f"Harris corners found: {np.sum(harris > 0.01 * harris.max())}")

# cornerSubPix — refine corner locations to sub-pixel accuracy
corners = np.argwhere(harris > 0.01 * harris.max()).astype(np.float32)
corners = corners[:, ::-1]   # argwhere returns (row,col); need (x,y)
if len(corners) > 0:
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (5,5), (-1,-1), criteria)
    print(f"Refined {len(corners_refined)} sub-pixel corners")

show(vis_harris, f'Harris corners (k=0.04, thresh=0.01×max)')
""")

code("""# ─────────────────────────────────────────
# Shi-Tomasi — goodFeaturesToTrack
# goodFeaturesToTrack(img, maxCorners, qualityLevel, minDistance,
#                     mask, blockSize, useHarrisDetector, k)
# ─────────────────────────────────────────
shi_corners = cv2.goodFeaturesToTrack(gray, maxCorners=50,
                                       qualityLevel=0.01,
                                       minDistance=10,
                                       blockSize=3,
                                       useHarrisDetector=False)
vis_shi = canvas.copy()
if shi_corners is not None:
    shi_corners = np.int32(shi_corners)
    for pt in shi_corners:
        cv2.circle(vis_shi, tuple(pt[0]), 4, (0,255,0), -1)
    print(f"Shi-Tomasi corners: {len(shi_corners)}")
show(vis_shi, f'Shi-Tomasi (max=50, quality=0.01)')

# ─────────────────────────────────────────
# FAST — Features from Accelerated Segment Test
# ─────────────────────────────────────────
fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True,
                                       type=cv2.FastFeatureDetector_TYPE_9_16)
kp_fast = fast.detect(gray, None)
vis_fast = cv2.drawKeypoints(canvas, kp_fast, None, color=(255,0,0),
                              flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
print(f"FAST keypoints: {len(kp_fast)}")

# Disable NMS
fast2 = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=False)
kp_fast2 = fast2.detect(gray, None)
vis_fast2 = cv2.drawKeypoints(canvas, kp_fast2, None, color=(0,0,255))
show([vis_fast, vis_fast2], [f'FAST NMS=True ({len(kp_fast)} kps)', f'FAST NMS=False ({len(kp_fast2)} kps)'])
""")

code("""# ─────────────────────────────────────────
# SIFT — Scale-Invariant Feature Transform
# ─────────────────────────────────────────
sift = cv2.SIFT_create(nfeatures=0,
                        nOctaveLayers=3,
                        contrastThreshold=0.04,
                        edgeThreshold=10,
                        sigma=1.6)

kp_sift, desc_sift = sift.detectAndCompute(gray, None)
vis_sift = cv2.drawKeypoints(canvas, kp_sift, None,
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
print(f"SIFT: {len(kp_sift)} keypoints, descriptor shape: {desc_sift.shape if desc_sift is not None else 'None'}")
show(vis_sift, f'SIFT ({len(kp_sift)} keypoints with scale+orientation)')

# ─────────────────────────────────────────
# ORB — Oriented FAST + Rotated BRIEF
# ─────────────────────────────────────────
orb = cv2.ORB_create(nfeatures=500,
                      scaleFactor=1.2,
                      nlevels=8,
                      edgeThreshold=31,
                      firstLevel=0,
                      WTA_K=2,
                      scoreType=cv2.ORB_HARRIS_SCORE,
                      patchSize=31,
                      fastThreshold=20)

kp_orb, desc_orb = orb.detectAndCompute(gray, None)
vis_orb = cv2.drawKeypoints(canvas, kp_orb, None,
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                             color=(0,200,255))
print(f"ORB: {len(kp_orb)} keypoints, descriptor: {desc_orb.dtype} {desc_orb.shape if desc_orb is not None else 'None'}")
show(vis_orb, f'ORB ({len(kp_orb)} keypoints)')

# ─────────────────────────────────────────
# AKAZE
# ─────────────────────────────────────────
akaze = cv2.AKAZE_create(descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
                          descriptor_size=0,
                          descriptor_channels=3,
                          threshold=0.001,
                          nOctaves=4,
                          nOctaveLayers=4)
kp_ak, desc_ak = akaze.detectAndCompute(gray, None)
vis_ak = cv2.drawKeypoints(canvas, kp_ak, None, color=(255,100,0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
print(f"AKAZE: {len(kp_ak)} keypoints")
show(vis_ak, f'AKAZE ({len(kp_ak)} keypoints)')

# KeyPoint attributes
if kp_sift:
    kp = kp_sift[0]
    print(f"\nKeyPoint attributes: pt={kp.pt} size={kp.size:.2f} angle={kp.angle:.1f} response={kp.response:.5f} octave={kp.octave}")
""")

# ─────────────────────────────────────────────
# 22. FEATURE MATCHING
# ─────────────────────────────────────────────
md("""---
<a id='22'></a>
## 22. Feature Matching — `BFMatcher` · `FLANN`

### BFMatcher — Brute Force
`cv2.BFMatcher(normType, crossCheck)`
- For SIFT/SURF: `cv2.NORM_L2`
- For ORB/BRISK/BRIEF: `cv2.NORM_HAMMING`

Methods:
- `.match(desc1, desc2)` → sorted `List[DMatch]`
- `.knnMatch(desc1, desc2, k)` → `List[List[DMatch]]`
- `.radiusMatch(desc1, desc2, maxDist)`

`DMatch` attributes: `.queryIdx`, `.trainIdx`, `.distance`

### FLANN — Fast Library for Approximate Nearest Neighbors
Much faster on large descriptor sets.  
- For float descriptors (SIFT): `FLANN_INDEX_KDTREE`
- For binary descriptors (ORB): `FLANN_INDEX_LSH`

### Ratio Test (Lowe's)
Keep match only if `good.distance < 0.75 * second_best.distance`

### `cv2.drawMatches` · `cv2.drawMatchesKnn`
`drawMatches(img1, kp1, img2, kp2, matches, outImg, matchColor, singlePointColor, flags)`

Flags: `DrawMatchesFlags_DEFAULT`, `DrawMatchesFlags_DRAW_RICH_KEYPOINTS`, `DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS`
""")

code("""# ── Create two slightly different views ──
img1 = canvas.copy()
M_rot = cv2.getRotationMatrix2D((canvas.shape[1]//2, canvas.shape[0]//2), 15, 0.9)
img2 = cv2.warpAffine(canvas, M_rot, (canvas.shape[1], canvas.shape[0]))

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ── Detect & compute ──
sift = cv2.SIFT_create(nfeatures=200)
kp1, d1 = sift.detectAndCompute(gray1, None)
kp2, d2 = sift.detectAndCompute(gray2, None)
print(f"img1 kps: {len(kp1)}, img2 kps: {len(kp2)}")

# ── BFMatcher + match ──
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
matches_bf = bf.match(d1, d2)
matches_bf = sorted(matches_bf, key=lambda x: x.distance)[:50]

vis_bf = cv2.drawMatches(img1, kp1, img2, kp2, matches_bf[:30], None,
                          matchColor=(0,255,0), singlePointColor=(200,200,200),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
show(vis_bf, f'BFMatcher crossCheck (top 30 of {len(matches_bf)})')

# ── BFMatcher + knnMatch + Lowe's ratio test ──
bf2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
knn_matches = bf2.knnMatch(d1, d2, k=2)

good = []
ratio = 0.75
for m, n in knn_matches:
    if m.distance < ratio * n.distance:
        good.append([m])

vis_ratio = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good[:30], None,
                                matchColor=(0,200,255),
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
print(f"After ratio test ({ratio}): {len(good)} good matches")
show(vis_ratio, f"Lowe's ratio test ({len(good)} good matches)")

# ── FLANN matcher (faster for large sets) ──
FLANN_INDEX_KDTREE = 1
index_params  = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)
flann_matches = flann.knnMatch(d1, d2, k=2)

flann_good = [[m] for m,n in flann_matches if m.distance < 0.7 * n.distance]
vis_flann = cv2.drawMatchesKnn(img1, kp1, img2, kp2, flann_good[:30], None,
                                matchColor=(255,100,0),
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
print(f"FLANN good matches: {len(flann_good)}")
show(vis_flann, f'FLANN ({len(flann_good)} good matches)')
""")

# ─────────────────────────────────────────────
# 23. HOMOGRAPHY
# ─────────────────────────────────────────────
md("""---
<a id='23'></a>
## 23. Homography & Perspective Stitching

### `cv2.findHomography(srcPoints, dstPoints, method, ransacReprojThreshold)`

| Method | Description |
|---|---|
| `0` | Least squares |
| `cv2.RANSAC` | RANSAC (robust, default) |
| `cv2.LMEDS` | Least Median of Squares |
| `cv2.RHO` | PROSAC-based robust method |

Returns `(H, mask)` where `H` is 3×3 homography and `mask` marks inliers.

Use `cv2.perspectiveTransform(pts, H)` to transform points.
""")

code("""# ── Find homography between two views ──
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
orb = cv2.ORB_create(nfeatures=500)
kp1, d1 = orb.detectAndCompute(gray1, None)
kp2, d2 = orb.detectAndCompute(gray2, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = sorted(bf.match(d1, d2), key=lambda x: x.distance)[:80]

if len(matches) >= 4:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

    H, mask = cv2.findHomography(src_pts, dst_pts,
                                  cv2.RANSAC,
                                  ransacReprojThreshold=5.0)

    matchesMask = mask.ravel().tolist()
    inliers = sum(matchesMask)
    print(f"Total matches: {len(matches)}, RANSAC inliers: {inliers}")
    print(f"Homography matrix H:\n{H}")

    # Draw only inlier matches
    draw_params = dict(matchColor=(0,255,0), singlePointColor=None,
                       matchesMask=matchesMask,
                       flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    vis_h = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, **draw_params)
    show(vis_h, f'Inlier matches after RANSAC ({inliers}/{len(matches)})')

    # ── Warp img1 to img2 space ──
    h, w = img2.shape[:2]
    warped = cv2.warpPerspective(img1, H, (w, h))
    show([img1, warped, img2], ['img1', 'img1 warped by H', 'img2 (target)'])

    # ── Project image boundary ──
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    warped_corners = cv2.perspectiveTransform(corners, H)
    vis_boundary = img2.copy()
    cv2.polylines(vis_boundary, [np.int32(warped_corners)], True, (0,255,0), 3)
    show(vis_boundary, 'Projected boundary of img1 onto img2')
""")

# ─────────────────────────────────────────────
# 24. IMAGE PYRAMIDS
# ─────────────────────────────────────────────
md("""---
<a id='24'></a>
## 24. Image Pyramids — `pyrDown` · `pyrUp` · `buildPyramid`

| Function | Description |
|---|---|
| `cv2.pyrDown(src)` | Gaussian blur + downsample by 2 |
| `cv2.pyrUp(src)` | Upsample by 2 + Gaussian blur |
| `cv2.buildPyramid(src, maxlevel)` | Build list of Gaussian levels |

**Laplacian pyramid** = difference between Gaussian levels — used for **lossless image blending**.
""")

code("""img = canvas.copy()

# ── Gaussian pyramid ──
levels = [img]
for _ in range(4):
    levels.append(cv2.pyrDown(levels[-1]))
print("Gaussian pyramid sizes:", [l.shape[:2] for l in levels])
show(levels, [f'Level {i} {l.shape[:2]}' for i,l in enumerate(levels)], rows=2)

# ── Laplacian pyramid ──
lap_pyramid = []
for i in range(len(levels)-1):
    up = cv2.pyrUp(levels[i+1], dstsize=(levels[i].shape[1], levels[i].shape[0]))
    lap = cv2.subtract(levels[i].astype(np.float32), up.astype(np.float32))
    lap_pyramid.append(lap)
lap_pyramid.append(levels[-1].astype(np.float32))

# Visualize Laplacian (offset by 128 for display)
lap_vis = [cv2.convertScaleAbs(l + 128) for l in lap_pyramid]
show(lap_vis, [f'Laplacian L{i} {l.shape[:2]}' for i,l in enumerate(lap_vis)], rows=2)

# ── Reconstruct from Laplacian pyramid ──
reconstructed = lap_pyramid[-1].copy()
for i in range(len(lap_pyramid)-2, -1, -1):
    h, w = lap_pyramid[i].shape[:2]
    up = cv2.pyrUp(reconstructed, dstsize=(w, h))
    reconstructed = cv2.add(up, lap_pyramid[i])
reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
diff = cv2.absdiff(img, reconstructed)
print(f"Reconstruction error: max={diff.max()}, mean={diff.mean():.4f}")
show([img, reconstructed], ['Original', 'Reconstructed from Laplacian pyramid'])
""")

code("""# ── Pyramid blending (seamless image blending) ──
A = np.zeros((256, 256, 3), dtype=np.uint8)
B = np.zeros((256, 256, 3), dtype=np.uint8)
A[:, :128] = (255, 100, 50)
A[:, 128:] = (50,  100, 255)
B[:, :128] = (50,  200, 50)
B[:, 128:] = (200, 50,  200)

def build_gaussian_pyr(img, levels):
    g = img.astype(np.float32)
    pyr = [g]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr

def build_laplacian_pyr(g_pyr):
    l_pyr = []
    for i in range(len(g_pyr)-1):
        up = cv2.pyrUp(g_pyr[i+1], dstsize=(g_pyr[i].shape[1], g_pyr[i].shape[0]))
        l_pyr.append(g_pyr[i] - up)
    l_pyr.append(g_pyr[-1])
    return l_pyr

N = 5
gpA = build_gaussian_pyr(A, N)
gpB = build_gaussian_pyr(B, N)
lpA = build_laplacian_pyr(gpA)
lpB = build_laplacian_pyr(gpB)

# Blend: left half from A, right half from B at each level
LS = []
for la, lb in zip(lpA, lpB):
    rows, cols, _ = la.shape
    ls = np.hstack((la[:, :cols//2], lb[:, cols//2:]))
    LS.append(ls)

# Reconstruct
rec = LS[-1].copy()
for i in range(len(LS)-2, -1, -1):
    h, w = LS[i].shape[:2]
    rec = cv2.pyrUp(rec, dstsize=(w, h)) + LS[i]
blended = np.clip(rec, 0, 255).astype(np.uint8)

# Simple cut
cut = np.hstack((A[:, :128], B[:, 128:]))
show([A, B, cut, blended], ['Image A', 'Image B', 'Direct cut', 'Pyramid blend'])
""")

# ─────────────────────────────────────────────
# 25. OBJECT DETECTION — CASCADE CLASSIFIER
# ─────────────────────────────────────────────
md("""---
<a id='25'></a>
## 25. Object Detection — `CascadeClassifier`

`cv2.CascadeClassifier(filename)` — loads an XML Haar/LBP cascade.

`classifier.detectMultiScale(image, scaleFactor, minNeighbors, flags, minSize, maxSize)`

| Parameter | Description |
|---|---|
| `scaleFactor` | Scale between pyramid levels (e.g. 1.1) |
| `minNeighbors` | Min neighboring detections for validity (3–6) |
| `minSize` | Minimum object size `(w, h)` |
| `maxSize` | Maximum object size |
| `flags` | Legacy; usually 0 or `cv2.CASCADE_SCALE_IMAGE` |

Returns `(x, y, w, h)` rectangles.

Built-in cascades in OpenCV:
- `haarcascade_frontalface_default.xml`
- `haarcascade_eye.xml`
- `haarcascade_eye_tree_eyeglasses.xml`
- `haarcascade_fullbody.xml`
- `haarcascade_upperbody.xml`
- `haarcascade_profileface.xml`
- `haarcascade_smile.xml`
- `lbpcascade_frontalface_improved.xml`
""")

code("""import os

# ── Find built-in cascade location ──
data_dir = cv2.data.haarcascades
print("Cascade files location:", data_dir)
print("Available cascades:")
for f in sorted(os.listdir(data_dir)):
    if f.endswith('.xml'):
        print(f"  {f}")

# ── Load face + eye cascades ──
face_cascade = cv2.CascadeClassifier(data_dir + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(data_dir + 'haarcascade_eye.xml')

print(f"\nFace cascade loaded: {not face_cascade.empty()}")
print(f"Eye  cascade loaded: {not eye_cascade.empty()}")
""")

code("""# ── Demonstrate on synthetic face-like pattern ──
# (real usage: replace with cv2.imread of a photo)
face_sim = np.ones((200, 200, 3), dtype=np.uint8) * 200
cv2.ellipse(face_sim, (100,100), (80,100), 0, 0, 360, (220,180,140), -1)  # face
cv2.ellipse(face_sim, (70,80),   (20,15),  0, 0, 360, (60,50,40), -1)    # left eye
cv2.ellipse(face_sim, (130,80),  (20,15),  0, 0, 360, (60,50,40), -1)    # right eye
cv2.ellipse(face_sim, (100,130), (30,15),  0, 0, 180, (150,80,80), -1)   # mouth

# detectMultiScale returns (x, y, w, h) rectangles
gray_face = cv2.cvtColor(face_sim, cv2.COLOR_BGR2GRAY)

# Show how to use the function and interpret results
faces = face_cascade.detectMultiScale(
    gray_face,
    scaleFactor=1.1,
    minNeighbors=3,
    minSize=(20, 20),
    flags=cv2.CASCADE_SCALE_IMAGE
)

vis_face = face_sim.copy()
print(f"Faces detected: {len(faces) if isinstance(faces, np.ndarray) else 0}")
if isinstance(faces, np.ndarray) and len(faces) > 0:
    for (x,y,w,h) in faces:
        cv2.rectangle(vis_face, (x,y), (x+w,y+h), (0,255,0), 2)
        # Detect eyes within face ROI
        roi_gray = gray_face[y:y+h, x:x+w]
        roi_color = vis_face[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(10,10))
        for (ex,ey,ew,eh) in eyes:
            cv2.rectangle(roi_color, (ex,ey), (ex+ew,ey+eh), (255,0,0), 1)

show([face_sim, vis_face], ['Synthetic face', 'detectMultiScale result'])

# ── Template for real photo usage ──
print("""
# Real usage:
# img = cv2.imread('photo.jpg')
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# gray = cv2.equalizeHist(gray)   # improves detection
# faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
# for (x,y,w,h) in faces:
#     cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
""")
""")

# ─────────────────────────────────────────────
# 26. VIDEO I/O
# ─────────────────────────────────────────────
md("""---
<a id='26'></a>
## 26. Video I/O — `VideoCapture` · `VideoWriter`

### `cv2.VideoCapture(source)`
- `source = 0` (or 1, 2…) → webcam index
- `source = 'file.mp4'` → video file
- `source = 'rtsp://...'` → IP camera / stream

### Common `cap.get(propId)` / `cap.set(propId, value)` properties
| PropId | Constant | Description |
|---|---|---|
| 0 | `CAP_PROP_POS_MSEC` | Position in milliseconds |
| 1 | `CAP_PROP_POS_FRAMES` | Frame index |
| 3 | `CAP_PROP_FRAME_WIDTH` | Width |
| 4 | `CAP_PROP_FRAME_HEIGHT` | Height |
| 5 | `CAP_PROP_FPS` | Frames per second |
| 7 | `CAP_PROP_FRAME_COUNT` | Total frames |
| 8 | `CAP_PROP_FORMAT` | Frame format |
| 10 | `CAP_PROP_BRIGHTNESS` | |
| 11 | `CAP_PROP_CONTRAST` | |
| 12 | `CAP_PROP_SATURATION` | |
| 14 | `CAP_PROP_GAIN` | |
| 15 | `CAP_PROP_EXPOSURE` | |

### `cv2.VideoWriter(filename, fourcc, fps, frameSize)`
- `cv2.VideoWriter_fourcc(*'mp4v')` → .mp4
- `cv2.VideoWriter_fourcc(*'XVID')` → .avi
- `cv2.VideoWriter_fourcc(*'MJPG')` → .avi MJPEG
- `cv2.VideoWriter_fourcc(*'avc1')` → H.264

### `cv2.waitKey(delay)` behavior in video loops
- `delay = 1` → fast as possible (1 ms)
- `delay = 25` → ~40 FPS
- `key & 0xFF == ord('q')` → check for quit
""")

code("""# ── Simulate video frame processing (without needing a camera) ──
def make_fake_frame(t, w=640, h=360):
    \"\"\"Generate synthetic frame at time t.\"\"\"
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (20, 30, 50)
    cx = int(w/2 + (w/3)*np.cos(t*0.1))
    cy = int(h/2 + (h/4)*np.sin(t*0.2))
    cv2.circle(frame, (cx, cy), 40, (0, 200, 255), -1)
    cv2.circle(frame, (cx, cy), 45, (255,255,255), 2)
    cv2.putText(frame, f'Frame {t:04d}', (20,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return frame

# ── VideoWriter ──
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps, w, h = 30, 640, 360
out = cv2.VideoWriter('/tmp/test_video.mp4', fourcc, fps, (w, h))

frames_to_show = []
for t in range(90):  # 3 seconds at 30fps
    frame = make_fake_frame(t, w, h)
    out.write(frame)
    if t % 15 == 0:
        frames_to_show.append(frame.copy())

out.release()
print("Video written: /tmp/test_video.mp4")

show(frames_to_show, [f'Frame {t*15}' for t in range(len(frames_to_show))])

# ── VideoCapture from file ──
cap = cv2.VideoCapture('/tmp/test_video.mp4')

print(f"\\nVideoCapture properties:")
print(f"  Width   : {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
print(f"  Height  : {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
print(f"  FPS     : {cap.get(cv2.CAP_PROP_FPS)}")
print(f"  Frames  : {cap.get(cv2.CAP_PROP_FRAME_COUNT)}")
print(f"  Format  : {cap.get(cv2.CAP_PROP_FORMAT)}")
print(f"  isOpen  : {cap.isOpened()}")

# Seek to specific frame
cap.set(cv2.CAP_PROP_POS_FRAMES, 45)
ret, frame_45 = cap.read()
cap.set(cv2.CAP_PROP_POS_MSEC, 500)
ret, frame_500ms = cap.read()

if ret:
    show([frame_45, frame_500ms], ['Frame at index 45', 'Frame at 500ms'])

cap.release()
print("VideoCapture released")
""")

code("""# ── Standard video processing loop pattern ──
print('''
# Canonical video processing loop:

cap = cv2.VideoCapture(0)  # 0 = default webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 30.0, (1280, 720))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ── Your processing here ──
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    processed = cv2.Canny(gray, 100, 200)
    processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    out.write(processed_bgr)
    cv2.imshow('Live', processed_bgr)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):   break
    if key == ord('p'):   cv2.waitKey(0)  # pause
    if key == ord('s'):   cv2.imwrite('snapshot.jpg', frame)

cap.release()
out.release()
cv2.destroyAllWindows()
''')

# ── Demonstrate per-frame processing on fake video ──
cap = cv2.VideoCapture('/tmp/test_video.mp4')
processed_frames = []
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = cv2.addWeighted(frame, 0.6, colored, 0.4, 0)
    processed_frames.append(combined)
cap.release()

show([processed_frames[0], processed_frames[30], processed_frames[60]],
     ['Processed frame 0', 'Processed frame 30', 'Processed frame 60'])
print(f"Processed {len(processed_frames)} frames")
""")

# ─────────────────────────────────────────────
# 27. BACKGROUND SUBTRACTION
# ─────────────────────────────────────────────
md("""---
<a id='27'></a>
## 27. Background Subtraction — `MOG2` · `KNN`

### `cv2.createBackgroundSubtractorMOG2(history, varThreshold, detectShadows)`
- Gaussian Mixture Model per pixel
- `history` = frames used to model background (default 500)
- `varThreshold` = Mahalanobis distance threshold (default 16; higher = less sensitive)
- `detectShadows = True` → marks shadows as 127 instead of 255

### `cv2.createBackgroundSubtractorKNN(history, dist2Threshold, detectShadows)`
- K-nearest neighbor approach
- Better for scenes with significant background changes

Both return a subtractor object. Call:
`fgmask = subtractor.apply(frame, learningRate=-1)`
- `learningRate = -1` → automatic
- `learningRate = 0` → no update (freeze background)
- `learningRate = 1` → update every frame
""")

code("""# ── Simulate video with moving object ──
def make_bg_scene(t, w=320, h=240, with_object=True):
    bg = np.ones((h, w, 3), dtype=np.uint8) * [40, 50, 60]
    cv2.rectangle(bg, (0,0),(w,h), (40,50,60), -1)
    # Static background elements
    cv2.rectangle(bg, (10,10),(60,60), (80,80,80), -1)
    cv2.rectangle(bg, (w-70,10),(w-10,60), (70,70,70), -1)
    if with_object:
        cx = int(50 + (w-100)*(t/100.0) % (w-100))
        cy = int(h//2 + 30*np.sin(t*0.2))
        cv2.circle(bg, (cx, cy), 20, (0, 200, 255), -1)
    return bg

# ── MOG2 ──
mog2 = cv2.createBackgroundSubtractorMOG2(history=50,
                                            varThreshold=40,
                                            detectShadows=True)

# KNN
knn  = cv2.createBackgroundSubtractorKNN(history=50,
                                          dist2Threshold=400,
                                          detectShadows=True)

vis_frames, mog_masks, knn_masks = [], [], []
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

for t in range(120):
    frame = make_bg_scene(t, with_object=(t > 20))  # object appears at t=20
    mog_mask = mog2.apply(frame)
    knn_mask = knn.apply(frame)
    # Clean masks
    mog_clean = cv2.morphologyEx(mog_mask, cv2.MORPH_OPEN, kernel)
    knn_clean = cv2.morphologyEx(knn_mask, cv2.MORPH_OPEN, kernel)
    if t in (25, 50, 80, 100):
        vis_frames.append(frame)
        mog_masks.append(mog_clean)
        knn_masks.append(knn_clean)

show(vis_frames, [f't={t}' for t in (25,50,80,100)])
show(mog_masks,  [f'MOG2 t={t}' for t in (25,50,80,100)])
show(knn_masks,  [f'KNN  t={t}' for t in (25,50,80,100)])

# ── getBackgroundImage ──
bg_image = mog2.getBackgroundImage()
if bg_image is not None:
    show(bg_image, 'MOG2 learned background model')

# ── Shadow detection demo ──
shadow_frame = vis_frames[-1].copy()
cv2.ellipse(shadow_frame, (150,130), (60,20), 0, 0, 360, (30,40,50), -1)  # fake shadow
shadow_mask = mog2.apply(shadow_frame)
# Shadows are marked as 127; foreground as 255
shadow_pixels   = np.sum(shadow_mask == 127)
fg_pixels       = np.sum(shadow_mask == 255)
print(f"Shadow pixels: {shadow_pixels}, Foreground pixels: {fg_pixels}")
print("Shadow value = 127, Foreground value = 255")
""")

# ─────────────────────────────────────────────
# 28. OPTICAL FLOW
# ─────────────────────────────────────────────
md("""---
<a id='28'></a>
## 28. Optical Flow — Lucas-Kanade · Farneback

### `cv2.calcOpticalFlowPyrLK` — Sparse (tracks specific points)
`calcOpticalFlowPyrLK(prevImg, nextImg, prevPts, nextPts, status, err, winSize, maxLevel, criteria)`

- `prevPts` → points from `goodFeaturesToTrack`
- Returns `(nextPts, status, err)`
- `status[i] = 1` → point tracked successfully

### `cv2.calcOpticalFlowFarneback` — Dense (every pixel)
`calcOpticalFlowFarneback(prev, next, flow, pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags)`

| Parameter | Typical value | Description |
|---|---|---|
| `pyr_scale` | 0.5 | Scale between pyramid levels |
| `levels` | 3 | Pyramid levels |
| `winsize` | 15 | Averaging window |
| `iterations` | 3 | Iterations per level |
| `poly_n` | 5 | Pixel neighborhood |
| `poly_sigma` | 1.2 | Gaussian smoothing sigma |
| `flags` | 0 | `OPTFLOW_USE_INITIAL_FLOW`, `OPTFLOW_FARNEBACK_GAUSSIAN` |

Returns flow `(H, W, 2)` — (dx, dy) per pixel.
""")

code("""# ── Lucas-Kanade sparse optical flow ──
def make_motion_frame(t, w=400, h=300):
    frame = np.ones((h, w, 3), dtype=np.uint8) * 30
    for i, (bx, by, vx, vy) in enumerate([
        (50, 100, 3, 1), (200, 150, -2, 2), (320, 80, 1, -1), (100, 220, 2, 0)]):
        cx = int((bx + vx * t) % w)
        cy = int((by + vy * t) % h)
        cv2.circle(frame, (cx, cy), 20, [(0,200,255),(255,100,0),(100,255,0),(200,0,255)][i], -1)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

prev_gray = make_motion_frame(0)
pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=50, qualityLevel=0.01, minDistance=7)
print(f"Initial tracking points: {len(pts) if pts is not None else 0}")

lk_params = dict(winSize=(21, 21),
                  maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.03))

vis_frames = []
for t in range(1, 30, 5):
    next_gray = make_motion_frame(t)
    if pts is not None and len(pts) > 0:
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray,
                                                           pts, None, **lk_params)
        good_new = next_pts[status.flatten() == 1]
        good_old = pts[status.flatten() == 1]

        vis = cv2.cvtColor(next_gray, cv2.COLOR_GRAY2BGR)
        for new, old in zip(good_new, good_old):
            a, b = new.ravel().astype(int)
            c, d = old.ravel().astype(int)
            cv2.arrowedLine(vis, (c,d), (a,b), (0,255,0), 2, tipLength=0.3)
            cv2.circle(vis, (a,b), 3, (0,0,255), -1)
        cv2.putText(vis, f't={t} tracked={len(good_new)}', (5,20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        vis_frames.append(vis)
        pts = good_new.reshape(-1, 1, 2)
        prev_gray = next_gray

show(vis_frames, [f'LK frame {t}' for t in range(1,30,5)])
""")

code("""# ── Dense Farneback optical flow ──
prev_gray = make_motion_frame(0)
frames_fb = []

for t in range(1, 20, 4):
    next_gray = make_motion_frame(t)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray,
                                         None,
                                         pyr_scale=0.5,
                                         levels=3,
                                         winsize=15,
                                         iterations=3,
                                         poly_n=5,
                                         poly_sigma=1.2,
                                         flags=0)

    # Visualize: magnitude → V, angle → H in HSV
    mag, ang = cv2.cartToPolar(flow[:,:,0], flow[:,:,1])
    hsv = np.zeros((prev_gray.shape[0], prev_gray.shape[1], 3), dtype=np.uint8)
    hsv[:,:,0] = ang * 180 / np.pi / 2         # Hue = direction
    hsv[:,:,1] = 255                             # Saturation = full
    hsv[:,:,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # Value = speed
    bgr_flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Arrow grid visualization
    vis = cv2.cvtColor(next_gray, cv2.COLOR_GRAY2BGR)
    step = 20
    h, w = flow.shape[:2]
    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            if np.sqrt(fx**2 + fy**2) > 0.5:
                cv2.arrowedLine(vis, (x,y), (int(x+fx*3), int(y+fy*3)),
                                (0,255,0), 1, tipLength=0.4)

    frames_fb.append((bgr_flow, vis))
    prev_gray = next_gray

show([f[0] for f in frames_fb], [f'Farneback HSV t={t}' for t in range(1,20,4)])
show([f[1] for f in frames_fb], [f'Arrow grid t={t}' for t in range(1,20,4)])
""")

# ─────────────────────────────────────────────
# 29. IMAGE SEGMENTATION
# ─────────────────────────────────────────────
md("""---
<a id='29'></a>
## 29. Image Segmentation — `watershed` · `grabCut` · `kmeans`

### `cv2.watershed(image, markers)`
- `markers` = int32 array — pre-labeled regions (positive ints); unknown = 0; border = -1
- Borders are marked -1 in output

### `cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iterCount, mode)`
- `mode = cv2.GC_INIT_WITH_RECT` or `cv2.GC_INIT_WITH_MASK`
- Mask labels: `GC_BGD=0` (sure bg), `GC_FGD=1` (sure fg), `GC_PR_BGD=2`, `GC_PR_FGD=3`

### `cv2.kmeans(data, K, bestLabels, criteria, attempts, flags, centers)`
- `data` must be `float32` and shape `(N, D)`
- Flags: `KMEANS_RANDOM_CENTERS`, `KMEANS_PP_CENTERS`, `KMEANS_USE_INITIAL_LABELS`
""")

code("""# ── Watershed ──
seg_img = np.zeros((300, 400, 3), dtype=np.uint8)
cv2.circle(seg_img, (100,150), 80, (200,100,50), -1)
cv2.circle(seg_img, (250,120), 60, (50,150,200), -1)
cv2.ellipse(seg_img, (320,220), (60,50), 0, 0, 360, (100,200,100), -1)
seg_img = cv2.GaussianBlur(seg_img, (5,5), 0)

gray = cv2.cvtColor(seg_img, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
# Remove noise
kernel = np.ones((3,3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
# Sure background
sure_bg = cv2.dilate(opening, kernel, iterations=3)
# Distance transform → sure foreground
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
sure_fg = sure_fg.astype(np.uint8)
# Unknown region
unknown = cv2.subtract(sure_bg, sure_fg)

# Marker labelling
_, markers = cv2.connectedComponents(sure_fg)
markers += 1
markers[unknown == 255] = 0

markers = cv2.watershed(seg_img, markers)

# Visualize
vis_watershed = seg_img.copy()
vis_watershed[markers == -1] = [0, 0, 255]  # borders = red

# Color each region
colormap = np.random.randint(50, 255, (markers.max()+1, 3), dtype=np.uint8)
colormap[0] = [0,0,0]; colormap[1] = [40,40,40]
colored = colormap[markers]
show([seg_img, sure_fg, vis_watershed, colored],
     ['Input', 'Sure Foreground', 'Watershed borders', 'Colored regions'])
""")

code("""# ── GrabCut ──
grabcut_img = seg_img.copy()
h, w = grabcut_img.shape[:2]

# Define rectangle around foreground (x, y, w, h)
rect = (20, 20, w-40, h-40)

bgd_model = np.zeros((1, 65), np.float64)
fgd_model = np.zeros((1, 65), np.float64)
mask_gc = np.zeros((h, w), np.uint8)

# First run with rectangle
cv2.grabCut(grabcut_img, mask_gc, rect,
             bgd_model, fgd_model,
             iterCount=5,
             mode=cv2.GC_INIT_WITH_RECT)

# Extract foreground
fg_mask = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
result = cv2.bitwise_and(grabcut_img, grabcut_img, mask=fg_mask)
show([grabcut_img, fg_mask, result], ['Input', 'GrabCut mask', 'Extracted foreground'])

# ── K-means color segmentation ──
kmeans_img = seg_img.copy()
data = kmeans_img.reshape(-1, 3).astype(np.float32)

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

k_results = []
for K in [2, 3, 4, 6]:
    _, labels, centers = cv2.kmeans(data, K, None, criteria,
                                     attempts=3,
                                     flags=cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    segmented = centers[labels.flatten()].reshape(kmeans_img.shape)
    k_results.append(segmented)

show(k_results, [f'K={k}' for k in [2,3,4,6]])
""")

# ─────────────────────────────────────────────
# 30. DISTANCE TRANSFORM & CONNECTED COMPONENTS
# ─────────────────────────────────────────────
md("""---
<a id='30'></a>
## 30. Distance Transform & Connected Components

### `cv2.distanceTransform(src, distanceType, maskSize)`
Computes distance of each foreground pixel to the nearest background pixel.

| distanceType | Description |
|---|---|
| `DIST_L2` | Euclidean distance |
| `DIST_L1` | Manhattan distance |
| `DIST_C` | Chebyshev distance |
| `DIST_LABEL_CCOMP` | Label connected components |

### `cv2.connectedComponents(image, connectivity=8)` → `(retval, labels)`
### `cv2.connectedComponentsWithStats(image, connectivity)` → `(retval, labels, stats, centroids)`

Stats columns: `CC_STAT_LEFT`, `CC_STAT_TOP`, `CC_STAT_WIDTH`, `CC_STAT_HEIGHT`, `CC_STAT_AREA`

### `cv2.floodFill(image, mask, seedPoint, newVal, loDiff, upDiff, flags)`
""")

code("""binary_test = np.zeros((300, 500), dtype=np.uint8)
cv2.rectangle(binary_test, (20,20), (120,120), 255, -1)
cv2.circle(binary_test, (250,150), 80, 255, -1)
cv2.circle(binary_test, (250,150), 40, 0, -1)  # hole
cv2.ellipse(binary_test, (420,220), (60,40), 0, 0, 360, 255, -1)
cv2.rectangle(binary_test, (30,200), (100,280), 255, -1)

# ── distanceTransform ──
dist_L2 = cv2.distanceTransform(binary_test, cv2.DIST_L2, 5)
dist_L1 = cv2.distanceTransform(binary_test, cv2.DIST_L1, 3)
dist_C  = cv2.distanceTransform(binary_test, cv2.DIST_C,  3)

norm_L2 = cv2.normalize(dist_L2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
norm_L1 = cv2.normalize(dist_L1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
norm_C  = cv2.normalize(dist_C,  None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

show([binary_test, norm_L2, norm_L1, norm_C],
     ['Binary', 'distanceTransform L2', 'distanceTransform L1', 'distanceTransform Chebyshev'])

# ── connectedComponentsWithStats ──
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    binary_test, connectivity=8)

print(f"Number of labels (including background=0): {num_labels}")
vis_cc = cv2.cvtColor(binary_test, cv2.COLOR_GRAY2BGR)
colormap = np.random.randint(50, 255, (num_labels, 3), dtype=np.uint8)
colormap[0] = [0, 0, 0]   # background = black

for label in range(1, num_labels):
    color = colormap[label].tolist()
    x = stats[label, cv2.CC_STAT_LEFT]
    y = stats[label, cv2.CC_STAT_TOP]
    w = stats[label, cv2.CC_STAT_WIDTH]
    h = stats[label, cv2.CC_STAT_HEIGHT]
    area = stats[label, cv2.CC_STAT_AREA]
    cx, cy = int(centroids[label][0]), int(centroids[label][1])
    vis_cc[labels == label] = color
    cv2.rectangle(vis_cc, (x,y), (x+w,y+h), (255,255,255), 1)
    cv2.circle(vis_cc, (cx,cy), 4, (255,255,255), -1)
    cv2.putText(vis_cc, f'{label}({area})', (x, y-3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
    print(f"  Component {label}: area={area}, bbox=({x},{y},{w},{h}), centroid=({cx},{cy})")

show(vis_cc, f'{num_labels-1} connected components (excl. background)')

# ── floodFill ──
flood_img = cv2.cvtColor(binary_test, cv2.COLOR_GRAY2BGR)
mask_ff = np.zeros((binary_test.shape[0]+2, binary_test.shape[1]+2), dtype=np.uint8)
# Fill from seed point (50,50) with green
cv2.floodFill(flood_img, mask_ff, (50,50), (0,255,0),
               loDiff=(10,10,10), upDiff=(10,10,10),
               flags=cv2.FLOODFILL_FIXED_RANGE)
show([vis_cc, flood_img], ['Connected components', 'floodFill from (50,50)'])
""")

# ─────────────────────────────────────────────
# 31. CAMERA CALIBRATION
# ─────────────────────────────────────────────
md("""---
<a id='31'></a>
## 31. Camera Calibration & Undistortion

### Full pipeline
1. Collect chessboard images
2. `cv2.findChessboardCorners` → detect corners
3. `cv2.cornerSubPix` → refine corners
4. `cv2.calibrateCamera` → compute K, dist
5. `cv2.undistort` / `cv2.initUndistortRectifyMap` + `cv2.remap` → undistort

### Key functions
| Function | Description |
|---|---|
| `cv2.findChessboardCorners(img, patternSize)` | Detect chessboard grid |
| `cv2.drawChessboardCorners(img, patternSize, corners, found)` | Draw detected corners |
| `cv2.calibrateCamera(objPoints, imgPoints, size, ...)` | Returns K, dist, rvecs, tvecs |
| `cv2.undistort(src, K, dist, newK)` | Undistort image |
| `cv2.getOptimalNewCameraMatrix(K, dist, size, alpha)` | Crop undistorted image |
| `cv2.solvePnP(objPts, imgPts, K, dist)` | Estimate 3D pose |
| `cv2.projectPoints(obj3D, rvec, tvec, K, dist)` | Project 3D→2D |
| `cv2.Rodrigues(rvec)` | Rotation vector ↔ matrix |
| `cv2.stereoCalibrate(...)` | Stereo camera calibration |
| `cv2.stereoRectify(...)` | Compute stereo rectification |
| `cv2.reprojectImageTo3D(disparity, Q)` | Disparity map → 3D points |
""")

code("""# ── Simulate camera calibration ──
# Generate synthetic chessboard images with known distortion
BOARD_W, BOARD_H = 9, 6   # inner corners
SQUARE_SIZE = 1.0          # in world units

# Object points (3D coordinates of chessboard corners)
objp = np.zeros((BOARD_H * BOARD_W, 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_W, 0:BOARD_H].T.reshape(-1, 2) * SQUARE_SIZE

# True camera matrix and distortion
K_true   = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float64)
dist_true = np.array([-0.3, 0.1, 0, 0, 0], dtype=np.float64)

def make_chessboard_image(rvec, tvec, K, dist, w=640, h=480):
    \"\"\"Render a chessboard projected with given camera params.\"\"\"
    obj_pts = objp.copy()
    img_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    img = np.ones((h, w), dtype=np.uint8) * 200
    pts = img_pts.reshape(-1, 2)
    for row in range(BOARD_H):
        for col in range(BOARD_W-1):
            p1 = tuple(pts[row*BOARD_W+col].astype(int))
            p2 = tuple(pts[row*BOARD_W+col+1].astype(int))
            cv2.line(img, p1, p2, 0, 1)
        for col in range(BOARD_W):
            if row < BOARD_H-1:
                p1 = tuple(pts[row*BOARD_W+col].astype(int))
                p2 = tuple(pts[(row+1)*BOARD_W+col].astype(int))
                cv2.line(img, p1, p2, 0, 1)
    return img

# Create several synthetic views
angles = np.linspace(-0.3, 0.3, 8)
obj_points_all = []
img_points_all = []
sample_images  = []

for a in angles:
    rvec = np.array([a, a*0.5, 0.1], dtype=np.float64)
    tvec = np.array([0, 0, 10], dtype=np.float64)
    img_cb = make_chessboard_image(rvec, tvec, K_true, dist_true)
    sample_images.append(img_cb)

    ret, corners = cv2.findChessboardCorners(img_cb, (BOARD_W, BOARD_H), None)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(img_cb, corners, (11,11), (-1,-1), criteria)
        obj_points_all.append(objp)
        img_points_all.append(corners_refined)

print(f"Usable views: {len(obj_points_all)}")

# Draw corners on one image
cb_vis = cv2.cvtColor(sample_images[0], cv2.COLOR_GRAY2BGR)
_, corners0 = cv2.findChessboardCorners(sample_images[0], (BOARD_W, BOARD_H))
if corners0 is not None:
    cv2.drawChessboardCorners(cb_vis, (BOARD_W, BOARD_H), corners0, True)
show(cb_vis, f'Chessboard corners detected ({BOARD_W}×{BOARD_H})')
""")

code("""# ── calibrateCamera ──
if len(obj_points_all) >= 4:
    ret, K_est, dist_est, rvecs, tvecs = cv2.calibrateCamera(
        obj_points_all, img_points_all,
        (640, 480), None, None)

    print(f"Calibration RMS reprojection error: {ret:.4f} pixels")
    print(f"Estimated K:\n{K_est}")
    print(f"Estimated distortion: {dist_est.flatten()}")
    print(f"True      distortion: {dist_true.flatten()}")

    # ── undistort ──
    test_img = sample_images[3]
    undist = cv2.undistort(test_img, K_est, dist_est)

    # getOptimalNewCameraMatrix — control crop
    new_K, roi = cv2.getOptimalNewCameraMatrix(K_est, dist_est, (640,480), alpha=0)
    undist_cropped = cv2.undistort(test_img, K_est, dist_est, None, new_K)
    x,y,w,h = roi
    if w > 0 and h > 0:
        undist_cropped = undist_cropped[y:y+h, x:x+w]

    show([test_img, undist], ['Distorted', 'Undistorted'])

    # ── Using remap (preferred for video — compute maps once) ──
    map1, map2 = cv2.initUndistortRectifyMap(K_est, dist_est, None, K_est, (640,480), cv2.CV_32FC1)
    undist_remap = cv2.remap(test_img, map1, map2, cv2.INTER_LINEAR)
    show([undist, undist_remap], ['cv2.undistort', 'initUndistortRectifyMap + remap'])

    # ── solvePnP — pose estimation ──
    rvec_est, tvec_est, _ = cv2.solvePnPRansac(
        objp, img_points_all[0], K_est, dist_est)[:3]
    print(f"\nsolvePnP rvec: {rvec_est.flatten()}")
    print(f"         tvec: {tvec_est.flatten()}")

    R, _ = cv2.Rodrigues(rvec_est)
    print(f"Rotation matrix:\n{np.round(R, 3)}")
""")

# ─────────────────────────────────────────────
# 32. STEREO VISION
# ─────────────────────────────────────────────
md("""---
<a id='32'></a>
## 32. Stereo Vision & Depth

### Key functions
| Function | Description |
|---|---|
| `cv2.StereoSGBM_create(...)` | Semi-global block matching |
| `cv2.StereoBM_create(numDisparities, blockSize)` | Simple block matching |
| `cv2.reprojectImageTo3D(disp, Q)` | Disparity → 3D point cloud |
| `cv2.stereoCalibrate(...)` | Joint calibration of stereo pair |
| `cv2.stereoRectify(...)` | Compute rectification transforms |
""")

code("""# ── Simulate stereo pair ──
scene3d = np.zeros((300, 400, 3), dtype=np.uint8)
cv2.rectangle(scene3d, (50,50),  (150,150), (200,100,50), -1)
cv2.circle(scene3d,    (250,150), 70,        (50,150,200), -1)
cv2.ellipse(scene3d,   (350,220), (40,30),   0,0,360, (100,200,100), -1)
scene3d = cv2.GaussianBlur(scene3d, (3,3), 0)

# Simulate disparity (offset left/right images)
def make_stereo_pair(img, disparity=15):
    left  = img.copy()
    right_full = np.roll(img, -disparity, axis=1)
    right_full[:, -disparity:] = 0
    return left, right_full

left_img, right_img = make_stereo_pair(scene3d, disparity=20)
left_gray  = cv2.cvtColor(left_img,  cv2.COLOR_BGR2GRAY)
right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

# ── StereoBM ──
bm = cv2.StereoBM_create(numDisparities=64, blockSize=15)
disp_bm = bm.compute(left_gray, right_gray).astype(np.float32) / 16.0

# ── StereoSGBM ──
sgbm = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)
disp_sgbm = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0

# Normalize for display
norm_bm   = cv2.normalize(disp_bm,   None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
norm_sgbm = cv2.normalize(disp_sgbm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

show([left_img, right_img, norm_bm, norm_sgbm],
     ['Left', 'Right', 'StereoBM disparity', 'StereoSGBM disparity'])
print(f"Disparity range BM  : [{disp_bm.min():.1f}, {disp_bm.max():.1f}]")
print(f"Disparity range SGBM: [{disp_sgbm.min():.1f}, {disp_sgbm.max():.1f}]")
""")

# ─────────────────────────────────────────────
# 33. PHOTO MODULE
# ─────────────────────────────────────────────
md("""---
<a id='33'></a>
## 33. Photo Module — Denoising · Inpainting · Stylization

### Denoising (`cv2.photo`)
| Function | Description |
|---|---|
| `cv2.fastNlMeansDenoising(src, h, templateWindowSize, searchWindowSize)` | Grayscale |
| `cv2.fastNlMeansDenoisingColored(src, h, hColor, ...)` | Color (BGR) |
| `cv2.fastNlMeansDenoisingMulti(srcImgs, imgToDenoiseIndex, temporalWindowSize, ...)` | Video |

### Inpainting
| Function | Description |
|---|---|
| `cv2.inpaint(src, inpaintMask, inpaintRadius, flags)` | Fill masked regions |
| `cv2.INPAINT_TELEA` | Fast marching method |
| `cv2.INPAINT_NS` | Navier-Stokes |

### Computational Photography
| Function | Description |
|---|---|
| `cv2.stylization(src, sigma_s, sigma_r)` | Stylization |
| `cv2.pencilSketch(src, sigma_s, sigma_r, shade_factor)` | Pencil sketch |
| `cv2.edgePreservingFilter(src, flags, sigma_s, sigma_r)` | Edge-preserving |
| `cv2.detailEnhance(src, sigma_s, sigma_r)` | Detail enhancer |
| `cv2.decolor(src)` | Decolorization |
| `cv2.colorChange(src, mask, red_mul, green_mul, blue_mul)` | Seamless color change |
| `cv2.seamlessClone(src, dst, mask, center, flags)` | Seamless image cloning |
""")

code("""noisy_canvas = canvas.astype(np.float32)
noise = np.random.normal(0, 25, canvas.shape)
noisy_canvas = np.clip(noisy_canvas + noise, 0, 255).astype(np.uint8)

# ── fastNlMeansDenoisingColored ──
# h controls filter strength; 10 is a good default
denoised3 = cv2.fastNlMeansDenoisingColored(noisy_canvas, None,
                                              h=3,
                                              hColor=3,
                                              templateWindowSize=7,
                                              searchWindowSize=21)
denoised10 = cv2.fastNlMeansDenoisingColored(noisy_canvas, None,
                                              h=10,
                                              hColor=10,
                                              templateWindowSize=7,
                                              searchWindowSize=21)
denoised20 = cv2.fastNlMeansDenoisingColored(noisy_canvas, None,
                                              h=20,
                                              hColor=20,
                                              templateWindowSize=7,
                                              searchWindowSize=21)
show([noisy_canvas, denoised3, denoised10, denoised20],
     ['Noisy input', 'NLM h=3', 'NLM h=10', 'NLM h=20'])

# ── Inpainting — remove objects ──
inpaint_img = canvas.copy()
mask_inp = np.zeros(inpaint_img.shape[:2], dtype=np.uint8)
# "damage" the image
cv2.line(inpaint_img, (50,0), (50,400), (0,0,0), 8)
cv2.line(inpaint_img, (200,0), (250,400), (0,0,0), 6)
cv2.rectangle(inpaint_img, (300,100),(450,200),(0,0,0),-1)

mask_inp[inpaint_img[:,:,0] == 0] = 255
mask_inp[inpaint_img[:,:,1] == 0] = 255

repaired_telea = cv2.inpaint(inpaint_img, mask_inp, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
repaired_ns    = cv2.inpaint(inpaint_img, mask_inp, inpaintRadius=7, flags=cv2.INPAINT_NS)
show([inpaint_img, mask_inp, repaired_telea, repaired_ns],
     ['Damaged', 'Mask', 'Inpaint TELEA', 'Inpaint Navier-Stokes'])
""")

code("""# ── Stylization effects ──
photo = canvas.copy()
photo = cv2.resize(photo, (300, 200))

styled  = cv2.stylization(photo, sigma_s=60, sigma_r=0.45)
enhanced = cv2.detailEnhance(photo, sigma_s=10, sigma_r=0.15)
ep_recursive = cv2.edgePreservingFilter(photo, flags=cv2.RECURS_FILTER,  sigma_s=60, sigma_r=0.4)
ep_normconv  = cv2.edgePreservingFilter(photo, flags=cv2.NORMCONV_FILTER, sigma_s=60, sigma_r=0.4)

# Pencil sketch
gray_sketch, color_sketch = cv2.pencilSketch(photo, sigma_s=60, sigma_r=0.07, shade_factor=0.05)

show([photo, styled, enhanced, ep_recursive],
     ['Original', 'stylization', 'detailEnhance', 'edgePreserving RECURS'])
show([gray_sketch, color_sketch, ep_normconv],
     ['pencilSketch gray', 'pencilSketch color', 'edgePreserving NORMCONV'])

# ── seamlessClone ──
src_clone  = np.zeros((100, 100, 3), dtype=np.uint8)
cv2.circle(src_clone, (50,50), 40, (0, 200, 255), -1)
mask_clone = np.zeros((100, 100), dtype=np.uint8)
cv2.circle(mask_clone, (50,50), 38, 255, -1)

dst_clone = photo.copy()
center = (150, 100)
normal_clone  = cv2.seamlessClone(src_clone, dst_clone, mask_clone, center, cv2.NORMAL_CLONE)
mixed_clone   = cv2.seamlessClone(src_clone, dst_clone, mask_clone, center, cv2.MIXED_CLONE)
monochrome    = cv2.seamlessClone(src_clone, dst_clone, mask_clone, center, cv2.MONOCHROME_TRANSFER)
show([dst_clone, normal_clone, mixed_clone, monochrome],
     ['Base', 'NORMAL_CLONE', 'MIXED_CLONE', 'MONOCHROME_TRANSFER'])
""")

# ─────────────────────────────────────────────
# 34. DNN MODULE
# ─────────────────────────────────────────────
md("""---
<a id='34'></a>
## 34. Deep Learning Module — `cv2.dnn`

OpenCV's `dnn` module can **load and run** pre-trained models from many frameworks — no training needed.

### Supported model formats
| Framework | Function |
|---|---|
| Caffe | `cv2.dnn.readNetFromCaffe(prototxt, caffemodel)` |
| TensorFlow | `cv2.dnn.readNetFromTensorflow(pb, pbtxt)` |
| Torch | `cv2.dnn.readNetFromTorch(model)` |
| ONNX | `cv2.dnn.readNetFromONNX(onnx)` |
| Darknet | `cv2.dnn.readNetFromDarknet(cfg, weights)` |
| OpenVINO | `cv2.dnn.readNetFromModelOptimizer(xml, bin)` |
| Any | `cv2.dnn.readNet(model, config, framework)` |

### Preprocessing — `cv2.dnn.blobFromImage`
`blobFromImage(image, scalefactor, size, mean, swapRB, crop, ddepth)`
- Resizes, normalizes, swaps BGR↔RGB, subtracts mean
- Returns 4D blob `(N, C, H, W)`

### Inference
```python
net.setInput(blob)
output = net.forward()               # single output layer
outputs = net.forward(outputNames)   # multiple outputs (YOLO, SSD)
```

### Backends & targets
```python
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
```
| Backend | Constant |
|---|---|
| OpenCV (default) | `DNN_BACKEND_OPENCV` |
| CUDA | `DNN_BACKEND_CUDA` |
| OpenVINO | `DNN_BACKEND_INFERENCE_ENGINE` |
| ONNX Runtime | `DNN_BACKEND_ONNXRUNTIME` |
""")

code("""# ── dnn API walkthrough (model loading) ──

# Show all available backends and targets
print("Available DNN backends:")
for b in cv2.dnn.getAvailableBackends():
    print(f"  {b}")

# ── blobFromImage ──
img = canvas.copy()

# ImageNet-style preprocessing: 224×224, subtract mean, divide by std
mean_imagenet = (104.0, 117.0, 123.0)   # BGR mean for ImageNet
blob = cv2.dnn.blobFromImage(img,
                               scalefactor=1.0/255.0,
                               size=(224, 224),
                               mean=(0.485*255, 0.456*255, 0.406*255),
                               swapRB=True,           # BGR→RGB
                               crop=False)
print(f"blobFromImage output shape: {blob.shape}")  # (1, 3, 224, 224)

# ── blobFromImages — batch of images ──
imgs = [canvas, cv2.flip(canvas, 1), cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)]
blob_batch = cv2.dnn.blobFromImages(imgs, scalefactor=1.0/255.0, size=(224,224), swapRB=True)
print(f"blobFromImages batch shape: {blob_batch.shape}")  # (3, 3, 224, 224)

# ── imagesFromBlob — reverse ──
imgs_back = cv2.dnn.imagesFromBlob(blob_batch)
print(f"imagesFromBlob count: {len(imgs_back)}")

# ── Show blob contents ──
# Squeeze out batch dim, convert back to HWC uint8
blob_vis = (blob[0].transpose(1,2,0) * 255).clip(0,255).astype(np.uint8)
blob_vis = cv2.cvtColor(blob_vis, cv2.COLOR_RGB2BGR)
show([img, cv2.resize(blob_vis,(img.shape[1],img.shape[0]))],
     ['Original', 'Blob content (224×224 normalized, rescaled for display)'])
""")

code("""# ── Complete DNN inference template ──
print("""
# ─────────────────────────────────────────
# YOLO v4 object detection template:
# ─────────────────────────────────────────
# net = cv2.dnn.readNetFromDarknet('yolov4.cfg', 'yolov4.weights')
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# layer_names = net.getLayerNames()
# output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]

# blob = cv2.dnn.blobFromImage(img, 1/255.0, (416,416), swapRB=True, crop=False)
# net.setInput(blob)
# outs = net.forward(output_layers)   # list of 3 output tensors

# for out in outs:
#     for detection in out:
#         scores = detection[5:]
#         class_id = np.argmax(scores)
#         confidence = scores[class_id]
#         if confidence > 0.5:
#             cx, cy = int(detection[0]*W), int(detection[1]*H)
#             w_box  = int(detection[2]*W)
#             h_box  = int(detection[3]*H)
#             x1, y1 = cx - w_box//2, cy - h_box//2
#             cv2.rectangle(img, (x1,y1), (x1+w_box,y1+h_box), (0,255,0), 2)

# ─────────────────────────────────────────
# SSD MobileNet face detection template:
# ─────────────────────────────────────────
# net = cv2.dnn.readNetFromCaffe('deploy.prototxt', 'res10_300x300_ssd.caffemodel')
# blob = cv2.dnn.blobFromImage(img, 1.0, (300,300), (104,117,123), swapRB=False)
# net.setInput(blob)
# detections = net.forward()          # shape (1,1,N,7)
# for i in range(detections.shape[2]):
#     conf = detections[0,0,i,2]
#     if conf > 0.5:
#         x1 = int(detections[0,0,i,3] * W)
#         y1 = int(detections[0,0,i,4] * H)
#         x2 = int(detections[0,0,i,5] * W)
#         y2 = int(detections[0,0,i,6] * H)
#         cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
#         cv2.putText(img, f'{conf:.2f}', (x1,y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

# ─────────────────────────────────────────
# Non-Maximum Suppression (for YOLO / SSD)
# ─────────────────────────────────────────
# boxes       = [[x,y,w,h], ...]
# confidences = [0.9, 0.7, 0.85, ...]
# indices = cv2.dnn.NMSBoxes(boxes, confidences,
#                             score_threshold=0.5,
#                             nms_threshold=0.4)
""")

# ── NMSBoxes demo ──
boxes_demo = [[50,50,100,100], [60,60,100,100], [200,200,80,80], [210,210,80,80], [400,100,60,60]]
confs_demo = [0.9, 0.7, 0.85, 0.6, 0.95]
indices = cv2.dnn.NMSBoxes(boxes_demo, confs_demo, score_threshold=0.5, nms_threshold=0.4)
print(f"Before NMS: {len(boxes_demo)} boxes → After NMS: {len(indices)} boxes kept")
print("Kept indices:", indices.flatten() if isinstance(indices, np.ndarray) else indices)

demo_vis = np.zeros((400,600,3),dtype=np.uint8)
for i,(x,y,w,h) in enumerate(boxes_demo):
    cv2.rectangle(demo_vis,(x,y),(x+w,y+h),(100,100,100),1)
    cv2.putText(demo_vis,f'{confs_demo[i]:.2f}',(x,y-3),cv2.FONT_HERSHEY_SIMPLEX,0.5,(180,180,180),1)

flat_idx = indices.flatten() if isinstance(indices, np.ndarray) else list(indices)
for i in flat_idx:
    x,y,w,h = boxes_demo[i]
    cv2.rectangle(demo_vis,(x,y),(x+w,y+h),(0,255,0),2)
show(demo_vis, f'NMSBoxes: {len(boxes_demo)} → {len(flat_idx)} (green=kept)')
""")

# ─────────────────────────────────────────────
# 35. ML MODULE
# ─────────────────────────────────────────────
md("""---
<a id='35'></a>
## 35. Machine Learning Module — `cv2.ml`

OpenCV's `ml` module provides classical ML algorithms.

| Classifier | Creator | Notes |
|---|---|---|
| K-Nearest Neighbors | `ml.KNearest_create()` | Simple, good baseline |
| Support Vector Machine | `ml.SVM_create()` | Powerful, multi-kernel |
| Decision Tree | `ml.DTrees_create()` | Interpretable |
| Random Forest | `ml.RTrees_create()` | Ensemble |
| Boosting | `ml.Boost_create()` | AdaBoost, GentleBoost |
| Neural Network (MLP) | `ml.ANN_MLP_create()` | Shallow neural net |
| Naive Bayes | `ml.NormalBayesClassifier_create()` | Fast Gaussian Bayes |
| EM (Gaussian Mixture) | `ml.EM_create()` | Unsupervised clustering |
| Logistic Regression | `ml.LogisticRegression_create()` | Binary/multi |

All follow the same API:
```python
model.train(samples, cv2.ml.ROW_SAMPLE, labels)
retval, predictions = model.predict(test_samples)
```
Data must be **float32** and **row-per-sample** format.
""")

code("""from sklearn.datasets import make_classification, make_blobs
import warnings; warnings.filterwarnings('ignore')

# ── Generate synthetic 2D classification data ──
np.random.seed(42)
X, y = make_blobs(n_samples=300, centers=3, cluster_std=1.5, random_state=42)
X_train = X[:250].astype(np.float32)
y_train = y[:250].astype(np.int32).reshape(-1,1)
X_test  = X[250:].astype(np.float32)
y_test  = y[250:].astype(np.int32)

# ── KNearest ──
knn = cv2.ml.KNearest_create()
knn.setDefaultK(5)
knn.setIsClassifier(True)
knn.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
_, knn_pred, neighbors, dists = knn.findNearest(X_test, k=5)
knn_pred = knn_pred.flatten().astype(int)
knn_acc = np.mean(knn_pred == y_test)
print(f"KNN (k=5) accuracy: {knn_acc:.3f}")

# ── SVM ──
svm = cv2.ml.SVM_create()
svm.setKernel(cv2.ml.SVM_RBF)          # RBF kernel
svm.setType(cv2.ml.SVM_C_SVC)
svm.setC(10.0)
svm.setGamma(0.1)
svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-4))
svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
_, svm_pred = svm.predict(X_test)
svm_pred = svm_pred.flatten().astype(int)
svm_acc = np.mean(svm_pred == y_test)
print(f"SVM (RBF, C=10, γ=0.1) accuracy: {svm_acc:.3f}")

# ── SVM with auto-training (grid search) ──
svm_auto = cv2.ml.SVM_create()
svm_auto.setKernel(cv2.ml.SVM_RBF)
svm_auto.setType(cv2.ml.SVM_C_SVC)
svm_auto.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
_, svm_auto_pred = svm_auto.predict(X_test)
print(f"SVM auto accuracy: {np.mean(svm_auto_pred.flatten().astype(int)==y_test):.3f}")
print(f"SVM auto C={svm_auto.getC():.4f}, gamma={svm_auto.getGamma():.4f}")

# ── Decision Tree ──
dtree = cv2.ml.DTrees_create()
dtree.setMaxDepth(5)
dtree.setMinSampleCount(5)
dtree.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
_, dt_pred = dtree.predict(X_test)
print(f"Decision Tree (max_depth=5) accuracy: {np.mean(dt_pred.flatten().astype(int)==y_test):.3f}")

# ── Random Forest ──
rf = cv2.ml.RTrees_create()
rf.setMaxDepth(5)
rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 100, 0))
rf.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
_, rf_pred = rf.predict(X_test)
print(f"Random Forest (100 trees) accuracy: {np.mean(rf_pred.flatten().astype(int)==y_test):.3f}")
""")

code("""# ── Visualize decision boundaries ──
def plot_decision_boundary(model, X, y, title, ax, resolution=0.05):
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution),
                          np.arange(y_min, y_max, resolution))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    _, Z = model.predict(grid)
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='tab10')
    scatter = ax.scatter(X[:,0], X[:,1], c=y, cmap='tab10', edgecolors='k', s=20)
    ax.set_title(title)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plot_decision_boundary(svm,   X_train, y_train.flatten(), 'SVM RBF boundary', axes[0])
plot_decision_boundary(rf,    X_train, y_train.flatten(), 'Random Forest boundary', axes[1])
plt.tight_layout(); plt.show()

# ── EM Gaussian Mixture (unsupervised) ──
em = cv2.ml.EM_create()
em.setClustersNumber(3)
em.setCovarianceMatrixType(cv2.ml.EM_COV_MAT_FULL)
em.setTermCriteria((cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-6))
em.trainEM(X_train)

_, em_labels = em.predict2(X_train)[:2]
em_labels = em_labels.flatten().astype(int)
means = em.getMeans()
print(f"\nEM cluster means:\n{means}")

fig, ax = plt.subplots(figsize=(7,5))
scatter = ax.scatter(X_train[:,0], X_train[:,1], c=em_labels, cmap='Set1', s=20, alpha=0.7)
ax.scatter(means[:,0], means[:,1], c='black', marker='X', s=200, label='Cluster centers')
ax.set_title('EM Gaussian Mixture clustering'); ax.legend(); plt.show()
""")

# ─────────────────────────────────────────────
# 36. PERFORMANCE
# ─────────────────────────────────────────────
md("""---
<a id='36'></a>
## 36. Performance — Ticks · Optimization · UMat

### Timing
```python
t1 = cv2.getTickCount()
# ... your code ...
t2 = cv2.getTickCount()
elapsed_ms = (t2 - t1) / cv2.getTickFrequency() * 1000
```

### Optimization
| Function | Description |
|---|---|
| `cv2.useOptimized()` | Check if SSE/AVX enabled |
| `cv2.setUseOptimized(True/False)` | Enable/disable |
| `cv2.UMat(arr)` | OpenCL-accelerated array |
| `cv2.ocl.haveOpenCL()` | Check for OpenCL |
| `cv2.ocl.setUseOpenCL(True)` | Enable OpenCL backend |
| `cv2.getNumberOfCPUs()` | CPU count |
| `cv2.getNumThreads()` | Current thread count |
| `cv2.setNumThreads(n)` | Set threads (0 = all) |
""")

code("""# ── getTickCount timing ──
def time_function(func, *args, repeat=5):
    times = []
    for _ in range(repeat):
        t1 = cv2.getTickCount()
        result = func(*args)
        t2 = cv2.getTickCount()
        times.append((t2-t1)/cv2.getTickFrequency()*1000)
    return result, np.mean(times), np.std(times)

img_large = cv2.resize(canvas, (1280, 960))

# Compare blurring methods
_, avg_ms, avg_std = time_function(cv2.blur, img_large, (21,21))
_, gbms, gbstd     = time_function(cv2.GaussianBlur, img_large, (21,21), 0)
_, medms, medstd   = time_function(cv2.medianBlur, img_large, 21)
_, bims, bistd     = time_function(cv2.bilateralFilter, img_large, 9, 75, 75)

print(f"img size: {img_large.shape}")
print(f"blur         (21×21): {avg_ms:.2f} ± {avg_std:.2f} ms")
print(f"GaussianBlur (21×21): {gbms:.2f} ± {gbstd:.2f} ms")
print(f"medianBlur   (21):    {medms:.2f} ± {medstd:.2f} ms")
print(f"bilateralFilter(9):   {bims:.2f} ± {bistd:.2f} ms")

# ── Optimization ──
print(f"\ncv2.useOptimized(): {cv2.useOptimized()}")
print(f"cv2.getNumberOfCPUs(): {cv2.getNumberOfCPUs()}")
print(f"cv2.getNumThreads(): {cv2.getNumThreads()}")

# ── OpenCL / UMat ──
print(f"OpenCL available: {cv2.ocl.haveOpenCL()}")
if cv2.ocl.haveOpenCL():
    cv2.ocl.setUseOpenCL(True)
    umat = cv2.UMat(img_large)
    t1 = cv2.getTickCount()
    result_cl = cv2.GaussianBlur(umat, (21,21), 0)
    t2 = cv2.getTickCount()
    cl_ms = (t2-t1)/cv2.getTickFrequency()*1000
    print(f"GaussianBlur UMat (OpenCL): {cl_ms:.2f} ms")
    result_np = cv2.UMat.get(result_cl)  # back to numpy

# ── Profile Canny ──
stages = {}
t1 = cv2.getTickCount()
gray_l = cv2.cvtColor(img_large, cv2.COLOR_BGR2GRAY)
stages['cvtColor'] = (cv2.getTickCount()-t1)/cv2.getTickFrequency()*1000

t1 = cv2.getTickCount()
blurred_l = cv2.GaussianBlur(gray_l, (5,5), 0)
stages['GaussianBlur'] = (cv2.getTickCount()-t1)/cv2.getTickFrequency()*1000

t1 = cv2.getTickCount()
edges_l = cv2.Canny(blurred_l, 50, 150)
stages['Canny'] = (cv2.getTickCount()-t1)/cv2.getTickFrequency()*1000

for name, ms in stages.items():
    print(f"  {name:20}: {ms:.3f} ms")
""")

# ─────────────────────────────────────────────
# 37. MISCELLANEOUS UTILITIES
# ─────────────────────────────────────────────
md("""---
<a id='37'></a>
## 37. Miscellaneous Utilities

### Important utility functions
""")

code("""# ── cv2.norm ──
a = np.array([[1.0, 2.0], [3.0, 4.0]])
b = np.array([[1.5, 2.5], [3.5, 4.5]])
print("NORM_L1  (a):", cv2.norm(a, cv2.NORM_L1))
print("NORM_L2  (a):", cv2.norm(a, cv2.NORM_L2))
print("NORM_INF (a):", cv2.norm(a, cv2.NORM_INF))
print("NORM_L2 (a-b):", cv2.norm(a, b, cv2.NORM_L2))   # distance between two arrays

# ── cv2.mean / meanStdDev ──
mean_val  = cv2.mean(canvas)
mean4, std4 = cv2.meanStdDev(canvas)
print(f"\nImage mean  (B,G,R,α): {mean_val}")
print(f"Image mean  (cv2):  {mean4.flatten()}")
print(f"Image stdDev(cv2):  {std4.flatten()}")

# ── cv2.minMaxLoc / minMaxIdx ──
gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(gray)
print(f"\nminMaxLoc: min={min_val} at {min_loc}, max={max_val} at {max_loc}")

# ── cv2.checkRange ──
ok = cv2.checkRange(canvas, quiet=True)
print(f"checkRange (no NaN/Inf): {ok}")

# ── cv2.cartToPolar / polarToCart ──
x_vec = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32)
y_vec = np.array([0.0, 1.0,  0.0,-1.0], dtype=np.float32)
mag, ang = cv2.cartToPolar(x_vec, y_vec, angleInDegrees=True)
print(f"\ncartToPolar: mag={mag}, ang={ang}")
x_back, y_back = cv2.polarToCart(mag, ang, angleInDegrees=True)
print(f"polarToCart: x={x_back}, y={y_back}")

# ── cv2.LUT — Look Up Table ──
# Apply a gamma correction via LUT (super fast)
gamma = 2.2
lut = np.array([((i/255.0)**(1.0/gamma)) * 255 for i in range(256)], dtype=np.uint8)
gamma_corrected = cv2.LUT(canvas, lut)
show([canvas, gamma_corrected], ['Original', f'Gamma corrected (γ={gamma})'])

# ── cv2.PSNR ── Peak Signal-to-Noise Ratio
noisy_test = np.clip(canvas.astype(np.float32) + np.random.normal(0,15,canvas.shape), 0,255).astype(np.uint8)
psnr = cv2.PSNR(canvas, noisy_test)
print(f"\nPSNR (original vs noisy): {psnr:.2f} dB")

# ── cv2.warpPolar ──
# Cartesian → log-polar or linear polar
center = (canvas.shape[1]//2, canvas.shape[0]//2)
maxRadius = min(canvas.shape[:2]) // 2
polar = cv2.warpPolar(canvas, (256,256), center, maxRadius, cv2.WARP_POLAR_LINEAR)
log_polar = cv2.warpPolar(canvas, (256,256), center, maxRadius, cv2.WARP_POLAR_LOG)
show([canvas, polar, log_polar], ['Original', 'Linear Polar', 'Log Polar'])
""")

code("""# ── cv2.dft / idft — Discrete Fourier Transform ──
gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Expand to optimal DFT size (performance)
rows, cols = gray.shape
opt_r = cv2.getOptimalDFTSize(rows)
opt_c = cv2.getOptimalDFTSize(cols)
padded = cv2.copyMakeBorder(gray, 0, opt_r-rows, 0, opt_c-cols, cv2.BORDER_CONSTANT)

# DFT
dft = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)   # shift zero-frequency to center

# Magnitude spectrum
mag_spectrum = cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1])
mag_log = cv2.log(mag_spectrum + 1)
mag_norm = cv2.normalize(mag_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Low-pass filter in frequency domain
h_f, w_f = dft_shift.shape[:2]
mask_freq = np.zeros((h_f, w_f, 2), dtype=np.float32)
crow, ccol = h_f//2, w_f//2
r = 30
cv2.circle(mask_freq, (ccol, crow), r, (1,1), -1)
filtered_dft = dft_shift * mask_freq

# Inverse DFT
idft_shift = np.fft.ifftshift(filtered_dft)
idft = cv2.idft(idft_shift)
img_back = cv2.magnitude(idft[:,:,0], idft[:,:,1])
img_back = cv2.normalize(img_back[:rows,:cols], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

show([gray.astype(np.uint8), mag_norm, img_back],
     ['Original', 'DFT magnitude spectrum', 'Low-pass filtered (r=30)'])

# ── cv2.dct — Discrete Cosine Transform (JPEG compression basis) ──
gray_small = cv2.resize(gray, (256, 256))
dct = cv2.dct(gray_small)
dct_log = np.log(np.abs(dct) + 1)
dct_norm = cv2.normalize(dct_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# JPEG-like quantization: zero out high frequencies
quant_mask = np.zeros_like(dct)
quant_mask[:32,:32] = 1
dct_compressed = dct * quant_mask
img_dct_back = cv2.idct(dct_compressed)
img_dct_back = np.clip(img_dct_back, 0, 255).astype(np.uint8)

show([gray_small.astype(np.uint8), dct_norm, img_dct_back],
     ['Original', 'DCT spectrum', 'Reconstructed (top-32 DCT coeffs)'])
""")

code("""# ── Final summary cheatsheet ──
print(\"\"\"
╔══════════════════════════════════════════════════════════════════════════╗
║              OpenCV cv2 Quick Reference Cheatsheet                      ║
╠══════════════════════════════════════════════════════════════════════════╣
║  I/O         cv2.imread · imwrite · imencode · imdecode                 ║
║  Display     cv2.imshow · waitKey · destroyAllWindows                   ║
║  Color       cv2.cvtColor · inRange · split · merge                     ║
║  Draw        line · rectangle · circle · ellipse · polylines · putText  ║
║  Math        add · subtract · multiply · addWeighted · absdiff          ║
║  Bitwise     bitwise_and · or · xor · not                               ║
║  Geometry    resize · warpAffine · warpPerspective · flip · remap       ║
║  Threshold   threshold · adaptiveThreshold                               ║
║  Blur        blur · GaussianBlur · medianBlur · bilateralFilter         ║
║  Filter      filter2D · sepFilter2D · getGaussianKernel                 ║
║  Morph       erode · dilate · morphologyEx · getStructuringElement      ║
║  Gradient    Sobel · Scharr · Laplacian · Canny                        ║
║  Hough       HoughLines · HoughLinesP · HoughCircles                   ║
║  Histogram   calcHist · equalizeHist · createCLAHE · compareHist        ║
║  Template    matchTemplate · minMaxLoc · dnn.NMSBoxes                  ║
║  Contour     findContours · drawContours · moments · approxPolyDP      ║
║  Features    SIFT · ORB · AKAZE · BFMatcher · FlannBasedMatcher         ║
║  Homography  findHomography · perspectiveTransform · warpPerspective    ║
║  Video       VideoCapture · VideoWriter · CAP_PROP_*                    ║
║  BgSub       createBackgroundSubtractorMOG2 · KNN                      ║
║  Flow        calcOpticalFlowPyrLK · calcOpticalFlowFarneback            ║
║  Segment     watershed · grabCut · kmeans · distanceTransform           ║
║  CamCal      findChessboardCorners · calibrateCamera · undistort        ║
║  Photo       fastNlMeansDenoisingColored · inpaint · stylization        ║
║  DNN         readNet · blobFromImage · setInput · forward               ║
║  ML          KNearest · SVM · DTrees · RTrees · EM                      ║
║  Perf        getTickCount · getTickFrequency · UMat · ocl               ║
║  Signal      dft · idft · dct · idct                                    ║
╚══════════════════════════════════════════════════════════════════════════╝
\"\"\")
""")

# ─────────────────────────────────────────────
# BUILD NOTEBOOK
# ─────────────────────────────────────────────
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.9.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

output_path = "/mnt/user-data/outputs/opencv_complete_guide.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

total_cells = len(cells)
code_cells = sum(1 for c in cells if c["cell_type"] == "code")
md_cells   = sum(1 for c in cells if c["cell_type"] == "markdown")

import os
size_kb = os.path.getsize(output_path) / 1024
print(f"✅ Notebook written: {output_path}")
print(f"   Total cells  : {total_cells}")
print(f"   Code cells   : {code_cells}")
print(f"   Markdown cells: {md_cells}")
print(f"   File size    : {size_kb:.1f} KB")
