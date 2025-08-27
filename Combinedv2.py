import time
import cv2
import numpy as np
from numpy.lib.stride_tricks import as_strided

##########################################################Driver CNN####################################################
def preprocess_image(image, image_size=(64, 64)):
    """
    Preprocess an image (NumPy array) for the model.
    Resizes, normalizes, and converts to (C, H, W).
    """
    if image is None:
        raise ValueError("Input image is None")

    # Resize
    image = cv2.resize(image, image_size)

    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0

    # Convert HWC → CHW
    return image.transpose(2, 0, 1)

def test_model_on_frame(model, frame, refined):
    if refined is None:
        return None, None

    rx, ry, rw, rh = refined

    # Crop ROI from frame
    roi = frame[ry:ry + rh, rx:rx + rw]

    # Preprocess (resize, normalize etc.)
    img = preprocess_image(roi)

    # Forward pass
    output = model.forward(np.expand_dims(img, axis=0))  # Shape (1, C, H, W)
    confidence = float(output[0, 0])

    # Apply threshold
    predicted_label = 1 if confidence >= 0.5 else 0

    return confidence, predicted_label


class P_Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, lr=0.001):
        self.stride = stride
        self.padding = padding
        self.lr = lr
        self.kernel = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.1
        self.bias = np.zeros((out_channels, 1))
        self.optimizer_kernel = P_AdamOptimizer(self.kernel.shape, lr)
        self.optimizer_bias = P_AdamOptimizer(self.bias.shape, lr)

    def im2col(self, x):
        n, c, h, w = x.shape
        kh, kw = self.kernel.shape[2], self.kernel.shape[3]
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1

        x_padded = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                          mode='constant')
        cols = np.zeros((n, c, kh, kw, oh, ow))
        for i in range(kh):
            for j in range(kw):
                cols[:, :, i, j, :, :] = x_padded[:, :, i:i + oh * self.stride:self.stride,
                                         j:j + ow * self.stride:self.stride]
        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * oh * ow, -1)
        return cols, oh, ow

    def col2im(self, cols, x_shape, oh, ow):
        n, c, h, w = x_shape
        kh, kw = self.kernel.shape[2], self.kernel.shape[3]
        x_padded = np.zeros((n, c, h + 2 * self.padding, w + 2 * self.padding))
        cols_reshaped = cols.reshape(n, oh, ow, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)
        for i in range(kh):
            for j in range(kw):
                x_padded[:, :, i:i + oh * self.stride:self.stride, j:j + ow * self.stride:self.stride] += cols_reshaped[
                                                                                                          :, :, i, j, :,
                                                                                                          :]
        if self.padding == 0:
            return x_padded
        else:
            return x_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]

    def forward(self, x):
        self.input = x
        cols, self.oh, self.ow = self.im2col(x)
        kernel_flat = self.kernel.reshape(self.kernel.shape[0], -1)
        out = cols @ kernel_flat.T + self.bias.T
        out = out.reshape(x.shape[0], self.oh, self.ow, -1).transpose(0, 3, 1, 2)
        return out

    def backward(self, grad_output):
        grad_output_reshaped = grad_output.transpose(0, 2, 3, 1).reshape(-1, self.kernel.shape[0])
        cols, _, _ = self.im2col(self.input)
        self.grad_kernel = grad_output_reshaped.T @ cols
        self.grad_kernel = self.grad_kernel.reshape(self.kernel.shape)
        self.grad_bias = np.sum(grad_output, axis=(0, 2, 3)).reshape(-1, 1)
        grad_input_cols = grad_output_reshaped @ self.kernel.reshape(self.kernel.shape[0], -1)
        grad_input = self.col2im(grad_input_cols, self.input.shape, self.oh, self.ow)
        return grad_input

    def update(self):
        self.kernel = self.optimizer_kernel.update(self.kernel, self.grad_kernel)
        self.bias = self.optimizer_bias.update(self.bias, self.grad_bias)


class P_AdamOptimizer:
    def __init__(self, param_shape, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = np.zeros(param_shape)
        self.v = np.zeros(param_shape)
        self.t = 0

    def update(self, param, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad ** 2)

        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)



class R_ReLU:
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)


class P_MaxPool2D:
    def __init__(self, kernel_size=2, stride=2):
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        self.input = x
        n, c, h, w = x.shape
        out_h = h // self.kernel_size
        out_w = w // self.kernel_size
        self.argmax_mask = np.zeros_like(x)
        out = np.zeros((n, c, out_h, out_w))

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size

                region = x[:, :, h_start:h_end, w_start:w_end]
                max_val = np.max(region, axis=(2, 3), keepdims=True)
                self.argmax_mask[:, :, h_start:h_end, w_start:w_end] = (region == max_val)
                out[:, :, i, j] = max_val.squeeze(-1).squeeze(-1)
        return out

    def backward(self, grad_output):
        n, c, h, w = self.input.shape
        grad_input = np.zeros_like(self.input)
        out_h = grad_output.shape[2]
        out_w = grad_output.shape[3]

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size

                mask = self.argmax_mask[:, :, h_start:h_end, w_start:w_end]
                grad = grad_output[:, :, i, j][:, :, None, None]
                grad_input[:, :, h_start:h_end, w_start:w_end] += grad * mask
        return grad_input



class P_Flatten:
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)



class P_Dense:
    def __init__(self, in_features, out_features, lr=0.001):
        self.weights = np.random.randn(in_features, out_features) * 0.1
        self.bias = np.zeros((1, out_features))
        self.lr = lr
        self.optimizer_weights = P_AdamOptimizer(self.weights.shape, lr)
        self.optimizer_bias = P_AdamOptimizer(self.bias.shape, lr)

    def forward(self, x):
        self.input = x
        return np.dot(x, self.weights) + self.bias

    def backward(self, grad_output):
        self.grad_weights = np.dot(self.input.T, grad_output)
        self.grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        return np.dot(grad_output, self.weights.T)

    def update(self):
        self.weights = self.optimizer_weights.update(self.weights, self.grad_weights)
        self.bias = self.optimizer_bias.update(self.bias, self.grad_bias)


class P_Sigmoid:
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output

    def backward(self, grad_output):
        return grad_output * self.output * (1 - self.output)


class P_CNN:
    def __init__(self):
        self.conv1 = P_Conv2D(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.relu1 = R_ReLU()
        self.pool1 = P_MaxPool2D()

        self.conv2 = P_Conv2D(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.relu2 = R_ReLU()
        self.pool2 = P_MaxPool2D()

        self.flatten = P_Flatten()
        self.fc1 = P_Dense(in_features=16*16*16, out_features=1)  # 64x64 → 32x32 → 16x16
        self.sigmoid = P_Sigmoid()

    def forward(self, x):
        out = self.conv1.forward(x)
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)

        out = self.conv2.forward(out)
        out = self.relu2.forward(out)
        out = self.pool2.forward(out)

        out = self.flatten.forward(out)
        out = self.fc1.forward(out)
        out = self.sigmoid.forward(out)
        return out

    def save_weights(self, filepath):
        np.savez_compressed(filepath,
                            conv1_kernel=self.conv1.kernel,
                            conv1_bias=self.conv1.bias,
                            conv2_kernel=self.conv2.kernel,
                            conv2_bias=self.conv2.bias,
                            dense_weights=self.fc1.weights,
                            dense_bias=self.fc1.bias)

        print(f"Model weights saved to {filepath}")

    def load_weights(self, filepath):
        data = np.load(filepath)
        self.conv1.kernel = data['conv1_kernel']
        self.conv1.bias = data['conv1_bias']
        self.conv2.kernel = data['conv2_kernel']
        self.conv2.bias = data['conv2_bias']
        self.fc1.weights = data['dense_weights']
        self.fc1.bias = data['dense_bias']
        print(f"Model weights loaded from {filepath}")
########################################################################################################################


########################################### First-Principles Functions ###########################################

def gaussian_kernel(size=5, sigma=1.0):
    """Generate a 2D Gaussian kernel."""
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    return kernel / np.sum(kernel)

def apply_gaussian_blur(image, kernel_size=5, sigma=1.0):
    """Apply Gaussian blur using vectorized convolution."""
    kernel = gaussian_kernel(kernel_size, sigma)
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode='constant')
    shape = (image.shape[0], image.shape[1], kernel_size, kernel_size)
    strides = (padded.strides[0], padded.strides[1], padded.strides[0], padded.strides[1])
    windows = as_strided(padded, shape=shape, strides=strides)
    output = np.tensordot(windows, kernel, axes=((2,3),(0,1)))
    return output.astype(np.uint8)

def absdiff(frame1, frame2):
    """Compute absolute difference between two frames."""
    diff = np.abs(frame1.astype(np.int16) - frame2.astype(np.int16))
    return diff.astype(np.uint8)

def threshold_binary(image, thresh_value=15, max_value=255):
    """Threshold binary image."""
    output = np.zeros_like(image, dtype=np.uint8)
    output[image > thresh_value] = max_value
    return output

def dilate_numpy_correct(binary_image, kernel_size=7, iterations=6):
    """Perform dilation similar to cv2.dilate."""
    output = binary_image.copy()
    pad = kernel_size // 2
    for _ in range(iterations):
        padded = np.pad(output, pad, mode='constant', constant_values=0)
        new_output = output.copy()
        for i in range(output.shape[0]):
            for j in range(output.shape[1]):
                region = padded[i:i + kernel_size, j:j + kernel_size]
                if np.any(region == 255):
                    new_output[i, j] = 255
        output = new_output
    return output

##########################################Windcreen Detector#####################################################

def refine_windscreen_on_frame(frame, bbox, blur_size=35, thresh_val=80, show_debug=False):
    x1, y1, x2, y2 = bbox
    roi = frame[y1:y2, x1:x2].copy()
    if roi.size == 0:
        return None

    h, w = roi.shape[:2]
    roi_area = h * w

    # Step 1: Enhance windscreen (threshold darker regions)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    _, enhanced = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
    enhanced = cv2.dilate(enhanced, None, iterations=2)

    # Step 2: Restrict to top half (windscreen usually higher)
    mask = enhanced.copy()
    mask[h // 2:, :] = 0

    # Step 3: Contour detection
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Relative thresholds (fractions of ROI instead of full frame)
    min_area = 0.10 * roi_area
    max_area = 0.30 * roi_area
    min_w, max_w = int(0.2 * w), int(0.9 * w)
    min_h, max_h = int(0.1 * h), int(0.4 * h)

    best_box = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            if min_w < w_box < max_w and min_h < h_box < max_h:
                best_box = (x + x1, y + y1, w_box, h_box)  # shift to full-frame coords
                if show_debug:
                    cv2.rectangle(frame, (x + x1, y + y1), (x + x1 + w_box, y + y1 + h_box), (0, 255, 0), 2)

    if show_debug:
        cv2.imshow("ROI", roi)
        cv2.imshow("Enhanced Windscreen", enhanced)

    return best_box


########################################### Motion Detection Pipeline ###########################################
def detect_motion(frame, Pmodel, bgframe, frame_count, max_right_offset=100, max_left_offset=100):
    """Detect motion and optionally detect windows inside the motion bounding box."""
    height, width = frame.shape[:2]
    roi_start = int(height * 0.4)  # Top 40% excluded, bottom 60% included
    roi = frame[roi_start:, :]  # Bottom 60% of the frame
    # Preprocessing
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)  # Or replace with apply_gaussian_blur

    if bgframe is None or frame_count % 3 == 0:
        bgframe = gray

    frame_delta = absdiff(bgframe, gray)
    thresh = threshold_binary(frame_delta, 15, 255)
    thresh = cv2.dilate(thresh, None, iterations=6)  # Or dilate_numpy_correct

    # Contour detection
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_center = (frame.shape[1] // 2, frame.shape[0] // 2)

    best_contour = None
    min_distance = float('inf')

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 1800:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2
            offset = cx - img_center[0]
            if offset > max_right_offset or offset < -max_left_offset:
                continue
            distance = np.sqrt(offset ** 2 + (cy - img_center[1]) ** 2)
            if distance < min_distance:
                min_distance = distance
                best_contour = (x, y, w, h)

    # Draw motion bounding box
    if best_contour is not None:
        x, y, w, h = best_contour
        x1, y1 = x, y + roi_start  # Shift y to full frame
        x2, y2 = x + w, y1 + h

        # Draw the motion bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
        cv2.putText(frame, 'MOTION DETECTED', (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Call your windscreen refinement function
        refined = refine_windscreen_on_frame(frame, (x1, y1, x2, y2), show_debug=True)

        if refined is not None:
            rx, ry, rw, rh = refined
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
            cv2.putText(frame, "Windscreen", (rx, ry - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Run model on detected ROI

            confidence, predicted_label = test_model_on_frame(Pmodel, frame, refined)
            if confidence is not None:
                label_str = "Phone" if predicted_label else "No Phone"
                print(f"Detected in ROI: {label_str} (confidence: {confidence:.2f})")

    return frame, bgframe, thresh


########################################### Main Video Loop ###########################################
Pmodel = P_CNN()
Pmodel.load_weights("cnn_weights.npz")
cap = cv2.VideoCapture(r'C:\Users\Ayush\Desktop\Car_Detection\K_NSNP2.mp4')
bgframe = None
frame_count = 0
start=time.time()
while True:
    success, img = cap.read()
    if not success:
        break

    img = np.rot90(img, k=-1)
    frame_count += 1

    if frame_count % 1 == 0:
        # Resize while maintaining aspect ratio
        scale_width = 640
        scale_height = int(img.shape[0] * scale_width / img.shape[1]) - 390
        img = cv2.resize(img, (scale_width, scale_height))

        img, bgframe, thresh = detect_motion(img, Pmodel, bgframe, frame_count)

        # Display results
        cv2.imshow('VIDEO', img)
        cv2.imshow('THRESHOLD', thresh)
        cv2.waitKey(40)

cap.release()
cv2.destroyAllWindows()
end=time.time()
print("Total execution time: ", end-start)
