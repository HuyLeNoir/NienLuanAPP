import torch
import torch.nn as nn
from torchvision import transforms
import matplotlib.pyplot as plt
class InferencePipeline(nn.Module):
  def __init__(self, classifier_weights_path, num_classes=15):
    super().__init__()
    # 1. Load backbone DINOv2 từ torch.hub và đóng băng
    self.backbone = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14"
    )
    for param in self.backbone.parameters():
      param.requires_grad = False
    self.backbone.eval()

    # 2. Định nghĩa Classifier là một nn.Linear
    self.classifier = nn.Linear(384, num_classes)
    
    # Load trọng số đã train
    state_dict = torch.load(classifier_weights_path, map_location="cpu")
    
    # Chuẩn hóa keys: Loại bỏ tiền tố 'classifier.' để nạp khớp hoàn toàn vào self.classifier
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("classifier.", "")
        cleaned_state_dict[new_key] = v
        
    self.classifier.load_state_dict(cleaned_state_dict)
    self.classifier.eval()

    # 3. Định nghĩa hàm transform chuẩn của DINOv2
    self.transform = transforms.Compose([
        transforms.Resize(
            (224,224)
        ),  # Hoặc kích thước chia hết cho 14 (ví dụ 224, 256)
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ])

  @torch.inference_mode()
  def predict(self, image, threshold):
    
    """Nhận vào ảnh PIL Image, trả về kết quả dự đoán"""
    # Xử lý ảnh đầu vào
    plt.figure(figsize=(5,4))
    plt.imshow(image)
    plt.axis("off")
    plt.show()
    img_tensor = self.transform(image).unsqueeze(0)  # Thêm batch dimension [1, 3, H, W]
    
    # Forward qua Backbone để lấy CLS token
    features = self.backbone(img_tensor)  # Shape: [1, 384]
    
    # Forward qua Classifier
    logits = self.classifier(features)    # Shape: [1, num_classes]
    probabilities = torch.sigmoid(logits).numpy()
    y_pred = (probabilities >= threshold).astype(int)[0]
    #decode y_pred thanh mang vocab
    predictions = []
    for i in range(len(self.vocab)):
        if y_pred[i] == 1:
            label = self.vocab[i]
            prob = float(probabilities[0][i])
            predictions.append((label, prob))
    return predictions