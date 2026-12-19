import torch
import torch.nn as nn


class GradCAM(nn.Module):
    
    def __init__(self, model):
        super().__init__()

        self.model = model
        

    def forward(self, input_tensor, class_num):

        logits = self.model(input_tensor)

        y_c = logits[0][class_num]

        # Perform backward pass on model to get gradients
        self.model.zero_grad()
        y_c.backward()

        # for name, module in self.model.named_modules():
        #     print(name, module.grad)



