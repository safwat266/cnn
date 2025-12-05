import torch
import torch.nn as nn
import torch.nn.functional as F


image = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 0, 0],
    [1, 1, 1, 0, 0],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 1, 1]
], dtype=torch.float32)

#  (kernel) 3×3
kernel = torch.tensor([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
], dtype=torch.float32)


image_4d  = image.unsqueeze(0).unsqueeze(0)     # shape: 1×1×5×5
kernel_4d = kernel.unsqueeze(0).unsqueeze(0)    # shape: 1×1×3×3

# convolution operation


conv_result = F.conv2d(image_4d, kernel_4d, stride=1)

print("=== Convolution Result (Feature Map) ===")
print(conv_result.squeeze())   
print("\n---------------------------------------\n")



#  (2) Simple CNN Model


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Convolution Layer:
        # input 1 channel (gray image), output 4 filters, each 3×3
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3)

        # Fully Connected Layer
        self.fc1 = nn.Linear(4 * 26 * 26, 10)   # assuming image input 28×28

    def forward(self, x):
        # Apply Conv → ReLU activation
        x = F.relu(self.conv1(x))

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layer
        x = self.fc1(x)

        return x



#  (3) Test the CNN with fake image


model = SimpleCNN()


fake_img = torch.randn(1, 1, 28, 28)

out = model(fake_img)

print("=== Output of CNN (10 classes) ===")
print(out)
