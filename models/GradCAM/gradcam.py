import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM(nn.Module):
    
    def __init__(self, model):
        super().__init__()

        self.model = model
        self.activations = None
        self.gradients = None
        

    def forward(self, input_tensor, class_num, original_image):
        last_conv_layer = self.get_last_conv_layer()
        def forward_hook(m, i, o):
            self.activations = o
        def backward_hook(grad):
            self.gradients = grad

        # Attach forward hook to last layer to get activations
        handle = last_conv_layer.register_forward_hook(forward_hook)

        # Forward pass to get logits and desired y_c
        logits = self.model(input_tensor)
        y_c = logits[0][class_num]

        # Attach tensor hook to activations to get dy_c / dA
        self.activations.register_hook(backward_hook)

        # Perform backward pass on model to get gradients
        self.model.zero_grad()
        y_c.backward()

        # Remove forward hook
        handle.remove()

        # Compute gradcam heatmap and visualization overlay
        gradcam_heatmap = self.compute_gradcam_heatmap()
        visualization = self.create_visualization(original_image, gradcam_heatmap)

        return visualization
    

    def get_last_conv_layer(self):
        last_conv_layer = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv_layer = module

        if last_conv_layer is None:
            raise Exception("Model has no conv layers")

        return last_conv_layer


    def compute_gradcam_heatmap(self):
        if self.activations is None or self.gradients is None:
            raise Exception("actiovations or gradients is None")
        
        batch, num_filters, h, w = self.activations.shape

        alphas = torch.mean(self.gradients[0], dim=(1, 2))

        heatmap = torch.zeros((h, w), device=self.activations.device)
        for k in range(num_filters):
            heatmap += alphas[k] * self.activations[0][k]

        L_gradcam = F.relu(heatmap)

        return L_gradcam
    

    def create_visualization(self, image, gradcam_heatmap, alpha=0.6):
        # Original PIL image -> NumPy
        image_np = np.array(image.convert("RGB"))

        image_shape = image_np.shape[:2]  # (H, W)

        # Bilinear interpolation to input image dimensions
        upscaled = F.interpolate(
            gradcam_heatmap.unsqueeze(0).unsqueeze(0),
            size=image_shape,
            mode="bilinear",
            align_corners=False
        )

        # Tensor -> NumPy, normalize to [0, 255]
        heatmap = upscaled.squeeze().detach().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap = np.uint8(255 * heatmap)

        # Apply colormap (OpenCV uses BGR)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Original RGB -> BGR
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        # Blend heatmap with original image
        overlay = cv2.addWeighted(image_bgr, 1 - alpha, heatmap, alpha, 0)

        return overlay
