
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt



# 1. Convert to Tensor
# We convert to grayscale ('L') and resize for consistent math
img = Image.open('fashion_mnist1.jpeg',).convert('L')
transform = transforms.Compose([
    transforms.Resize((250,250)),
    transforms.ToTensor() # Scales pixels to [0, 1]

])
input_tensor = transform(img).unsqueeze(1) # Shape: [1, 1, 225, 225]

# Define operations
# We'll use a 3x3 Sobel-like filter to find vertical edges
edge_filter = torch.tensor([[[[-1, 0, 0, 0, 0, 0, 1], 
                               [-2, 0, 0, 0, 0, 0, 2], 
                               [-1, 0, 0, 0, 0, 0, 1],
                               [-3, 0, 0, 0, 0, 0, 3],
                               [-2, 0, 0, 0, 0, 0, 2],
                               [-1, 0, 0, 0, 0, 0, 1],
                               [-4, 0, 0, 0, 0, 0, 4]
                            ]]], dtype=torch.float32)

# 2. Convolution
conv_out = F.conv2d(input_tensor, edge_filter, padding=0)

# 3. ReLU (Rectified Linear Unit)
relu_out = F.relu(conv_out)

# 4. Max Pooling (2x2 kernel, stride of 2)
pool_out = F.max_pool2d(relu_out, kernel_size=2, stride=2)

# 5. Flatten
flattened = torch.flatten(pool_out, start_dim=0)

# 6. Define the Fully Connected Layer
# We take the 12,321 features and "connect" them to, say, 10 categories
# (Standard Fashion-MNIST has 10 classes: T-shirt, Trouser, Pullover, etc.)
num_features = flattened.shape[0] 
fc_layer = nn.Linear(in_features=num_features, out_features=10)

label = torch.tensor([3])  # example class (you can change this)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(fc_layer.parameters(), lr=0.0001)

for epoch in range(20):

    # forward
    conv_out = F.conv2d(input_tensor, edge_filter, padding=0)
    relu_out = F.relu(conv_out)
    pool_out = F.max_pool2d(relu_out, 2, 2)
    flattened = torch.flatten(pool_out, start_dim=1)

    output_logits = fc_layer(flattened)

    # loss
    loss = criterion(output_logits, label)

    # backprop
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# 7. The "Brain" makes a prediction
# We pass the flattened data through the Linear layer
probabilities = F.softmax(output_logits, dim=1)
print(f"Probabilities: {probabilities.detach().numpy()}")

# Display Shapes
print(f"Original Tensor Shape:   {input_tensor.shape}")
print(f"After Convolution (3x3): {conv_out.shape}")
print(f"After ReLU:              {relu_out.shape}")
print(f"After Max Pooling (2x2): {pool_out.shape}")
print(f"Final Flattened Shape:   {flattened.shape}")
print(f"Number of input features: {num_features}")
print(f"Final Output Shape (Class Scores): {output_logits.shape}")
print(f"Raw Scores for 10 Categories:\n{output_logits.detach().numpy()}")


# Show first feature map after first conv layer
plt.imshow(conv_out[0, 0].detach(), cmap='magma')
plt.title("First Feature Map")
plt.show()

