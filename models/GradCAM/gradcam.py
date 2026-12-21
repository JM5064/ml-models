import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM(nn.Module):
    
    def __init__(self, model):
        super().__init__()

        self.model = model
        self.activations = None
        self.gradients = None
        

    def forward(self, input_tensor, class_num):
        def forward_hook(m, i, o):
            self.activations = o
        def backward_hook(grad):
            self.gradients = grad

        # Attach forward hook to last layer to get activations
        handle = self.model.stage4[4].conv3.register_forward_hook(forward_hook)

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

        gradcam_heatmap = self.compute_gradcam_heatmap()

        self.lol(input_tensor, gradcam_heatmap)


    def compute_gradcam_heatmap(self):
        if self.activations is None or self.gradients is None:
            raise Exception("actiovations or gradients is None")
        
        batch, num_filters, h, w = self.activations.shape

        alphas = torch.mean(self.gradients[0], dim=(1, 2))

        heatmap = torch.zeros((h, w))
        for k in range(num_filters):
            heatmap += alphas[k] * self.activations[0][k]

        L_gradcam = F.relu(heatmap)

        return L_gradcam
    

    def create_visualization(self, input_tensor, gradcam_heatmap):
        input_shape = input_tensor.shape[-2:]

        # Biliner interpolation from gradcam heatmap to input size
        upscaled = F.interpolate(gradcam_heatmap.unsqueeze(0).unsqueeze(0), size=input_shape, mode="bilinear", align_corners=False)

        




        





