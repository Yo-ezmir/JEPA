# -*- coding: utf-8 -*-
"""
## Environment Setup
"""

!pip install timm torch torchvision scikit-learn matplotlib seaborn

import torch
import torchvision
import torchvision.transforms as transforms
import timm
import numpy as np
import random
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch import nn, optim
from tqdm.auto import tqdm

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

try:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE_DIR = '/content/drive/MyDrive/JEPA_Eval/cache'
    print(f"Mounted Google Drive. Saving artifacts to {CACHE_DIR}")
except ImportError:
    CACHE_DIR = 'cache'
    print(f"Not running in Colab. Saving artifacts to local {CACHE_DIR}")

os.makedirs(CACHE_DIR, exist_ok=True)

"""## Model Loading & Freezing


"""

MODEL_NAME = 'vit_base_patch16_224'
model = timm.create_model(MODEL_NAME, pretrained=True)

def freeze_encoder(model):
    for param in model.parameters():
        param.requires_grad = False
    return model

model = freeze_encoder(model)
model.eval()
model.to(DEVICE)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return total, trainable

count_parameters(model)

"""## Efficient Feature Extraction (with caching)


"""

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=False, num_workers=2)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)

def extract_features(model, dataloader, layer_name='pre_logits', cache_path=None):
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        data = torch.load(cache_path)
        return data['embeddings'], data['labels']

    model.eval()
    features, labels = [], []

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc=f"Extracting {layer_name}"):
            x = x.to(DEVICE)
            if layer_name == 'pre_logits':
                out = model.forward_features(x)
                emb = out if isinstance(out, torch.Tensor) else out[0]
                if emb.ndim == 3:
                    emb = emb.mean(dim=1)
            elif layer_name == 'middle':
                n_blocks = len(model.blocks)
                x = model.patch_embed(x)
                x = model._pos_embed(x)
                for i, blk in enumerate(model.blocks):
                    x = blk(x)
                    if i == n_blocks // 2:
                        break
                emb = x.mean(dim=1)
            else:
                raise ValueError('Unknown layer')
            features.append(emb.cpu())
            labels.append(y)

    features = torch.cat(features)
    labels = torch.cat(labels)

    if cache_path:
        torch.save({'embeddings': features, 'labels': labels}, cache_path)
        print(f"Saved features to {cache_path}")

    return features, labels

train_emb_path = f'{CACHE_DIR}/cifar10_train_final.pt'
test_emb_path = f'{CACHE_DIR}/cifar10_test_final.pt'

train_embeddings, train_labels = extract_features(model, trainloader, 'pre_logits', train_emb_path)
test_embeddings, test_labels = extract_features(model, testloader, 'pre_logits', test_emb_path)

print(f"Train embeddings shape: {train_embeddings.shape}")
print(f"Test embeddings shape: {test_embeddings.shape}")

"""## Show a grid of sample images with class names"""

import matplotlib.pyplot as plt
import numpy as np

classes = trainset.classes

def show_sample_images(dataset, n=10):
    idxs = np.random.choice(len(dataset), n, replace=False)
    images = [dataset[i][0] for i in idxs]
    labels = [dataset[i][1] for i in idxs]
    plt.figure(figsize=(15, 2))
    for i, (img, label) in enumerate(zip(images, labels)):
        plt.subplot(1, n, i+1)
        img = img * 0.5 + 0.5  # unnormalize
        plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
        plt.title(classes[label], fontsize=8)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

show_sample_images(testset, n=10)

"""##  Linear Probing (Optimization Ablation: Adam vs SGD)


"""

class LinearProbe(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
    def forward(self, x):
        return self.fc(x)

def train_linear_probe(emb_train, y_train, emb_val, y_val, optimizer_name='adam', epochs=20, lr=1e-3):
    model = LinearProbe(emb_train.shape[1], 10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    train_losses, val_accs = [], []
    batch_size = 256

    dataset = torch.utils.data.TensorDataset(emb_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            out = model(batch_x.to(DEVICE))
            loss = criterion(out, batch_y.to(DEVICE))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        train_losses.append(epoch_loss / len(loader))

        model.eval()
        with torch.no_grad():
            val_logits = model(emb_val.to(DEVICE))
            preds = val_logits.argmax(1).cpu()
            acc = (preds == y_val).float().mean().item()
            val_accs.append(acc)

    return model, train_losses, val_accs

X_tr, X_val, y_tr, y_val = train_test_split(train_embeddings, train_labels, test_size=0.2, stratify=train_labels, random_state=42)

print("Training with Adam...")
adam_model, adam_losses, adam_accs = train_linear_probe(X_tr, y_tr, X_val, y_val, 'adam', epochs=20, lr=1e-3)

print("Training with SGD...")
sgd_model, sgd_losses, sgd_accs = train_linear_probe(X_tr, y_tr, X_val, y_val, 'sgd', epochs=20, lr=0.01)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(adam_losses, label='Adam')
plt.plot(sgd_losses, label='SGD')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(adam_accs, label='Adam')
plt.plot(sgd_accs, label='SGD')
plt.title('Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plot_path = f"{CACHE_DIR}/opt_ablation_plot.png"
plt.savefig(plot_path)
print(f"Saved plot to {plot_path}")
plt.show()

torch.save(adam_model.state_dict(), f"{CACHE_DIR}/adam_probe.pth")
torch.save(sgd_model.state_dict(), f"{CACHE_DIR}/sgd_probe.pth")

print(f"Adam final val acc: {adam_accs[-1]*100:.2f}%")
print(f"SGD final val acc: {sgd_accs[-1]*100:.2f}%")

"""## k-NN Evaluation

"""

def knn_eval(train_emb, train_labels, test_emb, test_labels, k=5):
    train_emb_norm = torch.nn.functional.normalize(train_emb, p=2, dim=1)
    test_emb_norm = torch.nn.functional.normalize(test_emb, p=2, dim=1)

    knn = KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)
    knn.fit(train_emb_norm.numpy(), train_labels.numpy())
    preds = knn.predict(test_emb_norm.numpy())
    acc = accuracy_score(test_labels.numpy(), preds)
    return acc

print("Running k-NN evaluation...")
acc_knn5 = knn_eval(train_embeddings, train_labels, test_embeddings, test_labels, k=5)
acc_knn10 = knn_eval(train_embeddings, train_labels, test_embeddings, test_labels, k=10)

print(f"k-NN (k=5) test accuracy: {acc_knn5*100:.2f}%")
print(f"k-NN (k=10) test accuracy: {acc_knn10*100:.2f}%")

"""## Embedding Visualization (PCA + t-SNE)


"""

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns

num_samples = 2000
idx = np.random.choice(len(test_embeddings), num_samples, replace=False)
X_sample = test_embeddings[idx].numpy()
y_sample = test_labels[idx].numpy()

pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_sample)
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
tsne_result = tsne.fit_transform(X_sample)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
palette = sns.color_palette('tab10', 10)
for i in range(10):
    mask = (y_sample == i)
    ax1.scatter(pca_result[mask,0], pca_result[mask,1], s=10, color=palette[i], label=classes[i], alpha=0.7)
    ax2.scatter(tsne_result[mask,0], tsne_result[mask,1], s=10, color=palette[i], label=classes[i], alpha=0.7)
ax1.set_title('PCA Visualization (labeled)')
ax2.set_title('t-SNE Visualization (labeled)')
ax1.legend(markerscale=2, bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.legend(markerscale=2, bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

"""## Feature Similarity Search: Retrieve top-N similar images"""

from sklearn.metrics.pairwise import cosine_similarity

def show_similar_images(query_idx, embeddings, imageset, labels, top_n=5):
    query_emb = embeddings[query_idx].reshape(1, -1)
    sims = cosine_similarity(query_emb, embeddings)[0]
    top_idxs = np.argsort(-sims)[1:top_n+1]
    plt.figure(figsize=(2*top_n, 3))

    plt.subplot(1, top_n+1, 1)
    img = imageset[query_idx][0] * 0.5 + 0.5
    plt.imshow(np.transpose(img.numpy(), (1,2,0)))
    plt.title(f'Query\n{classes[labels[query_idx]]}', fontsize=10)
    plt.axis('off')
    # Show top-N similar
    for i, idx in enumerate(top_idxs):
        plt.subplot(1, top_n+1, i+2)
        img = imageset[idx][0] * 0.5 + 0.5
        plt.imshow(np.transpose(img.numpy(), (1,2,0)))
        plt.title(f'{classes[labels[idx]]}', fontsize=10)
        plt.axis('off')
    plt.suptitle('Feature Similarity Search', fontsize=14)
    plt.tight_layout()
    plt.show()

# Example: show similar images for a random test image
query_idx = np.random.randint(0, len(test_embeddings))
show_similar_images(query_idx, test_embeddings.numpy(), testset, test_labels.numpy(), top_n=5)

"""## Architectural Ablation Study: Intermediate vs Final Layer


"""

train_emb_mid_path = f'{CACHE_DIR}/cifar10_train_mid.pt'
test_emb_mid_path = f'{CACHE_DIR}/cifar10_test_mid.pt'

train_emb_mid, _ = extract_features(model, trainloader, 'middle', train_emb_mid_path)
test_emb_mid, _ = extract_features(model, testloader, 'middle', test_emb_mid_path)

X_tr_mid, X_val_mid, y_tr_mid, y_val_mid = train_test_split(train_emb_mid, train_labels, test_size=0.2, stratify=train_labels, random_state=42)

print("Training probe on MIDDLE layer embeddings (Adam)...")
_, _, mid_accs = train_linear_probe(X_tr_mid, y_tr_mid, X_val_mid, y_val_mid, 'adam', epochs=20, lr=1e-3)

print(f"Final Layer Probe Acc: {adam_accs[-1]*100:.2f}%")
print(f"Middle Layer Probe Acc: {mid_accs[-1]*100:.2f}%")
