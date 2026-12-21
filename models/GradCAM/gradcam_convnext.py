import os
from PIL import Image
import cv2

import torch
from torchvision.transforms import v2

from models.ConvNeXt.convnext import ConvNeXt
from .gradcam import GradCAM


def load_model(model_path, device, num_classes):
    print("Using device", device)

    model = ConvNeXt(layer_distribution=[3,3,9,3], num_classes=num_classes)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    model.load_state_dict(checkpoint['state_dict'])

    model.eval()

    return model


def run_gradcam(test_path, gradcam, transform):
    for class_name in os.listdir(test_path):
        if class_name == ".DS_Store": continue

        class_path = os.path.join(test_path, class_name)

        class_label = int(class_name[:3]) - 1

        for image_name in os.listdir(class_path):
            image_path = os.path.join(class_path, image_name)

            image = Image.open(image_path)
            input_tensor = transform(image).unsqueeze(0)
            input_tensor.requires_grad = True

            vis = gradcam(input_tensor, class_label, image)

            cv2.imshow(class_name, vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "models/ConvNeXt/runs/best.pt"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    num_classes = 257
    test_path = "datasets/Caltech-256/Caltech-256/test"

    transform = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])

    model = load_model(model_path, device, num_classes)
    gradcam = GradCAM(model)

    run_gradcam(test_path, gradcam, transform)