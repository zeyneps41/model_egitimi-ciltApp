# ============================================================
# BÖLÜM 1: VERİ YOLLARI VE SINIF SEÇİMİ
# ============================================================
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from glob import glob

# --- AYARLAR ---
# İndirdiğin DermNet klasörünün yolunu buraya yaz (Örn: 'C:/Users/KUBRA/Downloads/DermNet')
BASE_DATA_DIR = r'C:\Users\zeynep\Desktop\egitim_grafigi'

# Seçtiğimiz uzmanlık sınıfları (Klasör isimleriyle birebir aynı olmalı)
SELECTED_CLASSES = [
    'Akne ve Rozasea',
    'Egzama',
    'Sedef Hastalığı, Liken Planus ve İlgili Hastalıklar',
    'Siğiller, Molluscum ve Diğer Viral Enfeksiyonlar',
    'Tırnak Mantarı ve Diğer Tırnak Hastalıkları',
    'Atopik Dermatit'
]

# 1. Veri Listesini Oluşturma
data = []
for idx, cls_name in enumerate(SELECTED_CLASSES):
    # Hem train hem test klasörlerindeki resimleri topluyoruz (Kendi bölünmemizi yapacağız)
    path_pattern = os.path.join(BASE_DATA_DIR, '*', '*', cls_name, '*.jpg')
    files = glob(path_pattern)
    for f in files:
        data.append({'path': f, 'label': idx, 'hastalik': cls_name})

df = pd.DataFrame(data)
print(f"Toplam seçilen resim sayısı: {len(df)}")
print(df['hastalik'].value_counts())

# ============================================================
# BÖLÜM 2: DATASET VE ÖNİŞLEME (Agresif Artırma)
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Kullanılan cihaz: {device}")

# %90+ başarı için gelişmiş veri artırma [cite: 162, 245]
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.3, contrast=0.3), # [cite: 166]
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # [cite: 165]
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class DermDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        img = Image.open(self.df.iloc[idx]['path']).convert('RGB')
        label = self.df.iloc[idx]['label']
        if self.transform:
            img = self.transform(img)
        return img, label

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

train_loader = DataLoader(DermDataset(train_df, train_transform), batch_size=32, shuffle=True)
test_loader = DataLoader(DermDataset(test_df, test_transform), batch_size=32)

# ============================================================
# BÖLÜM 3: MODEL (EfficientNet B0) [cite: 184, 194]
# ============================================================
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

# Çıkış katmanını 6 sınıfa göre güncelle [cite: 248]
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Linear(256, len(SELECTED_CLASSES))
)
model = model.to(device)

# Sınıf ağırlıkları (Dengesizliği önlemek için) [cite: 205]
weights_arr = class_weight.compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
class_weights = torch.tensor(weights_arr, dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)


history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

# ============================================================
# BÖLÜM 4: EĞİTİM (İki Aşamalı Fine-Tuning) 
# ============================================================
# AŞAMA 1: Sadece yeni katmanları eğit
for param in model.features.parameters():
    param.requires_grad = False

optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

print("\n🔵 Aşama 1: Üst katmanlar uzmanlaşıyor...")
for epoch in range(5):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}/5 tamamlandı.")

# AŞAMA 2: Tüm modeli hassas ayarla (Fine-Tuning)
for param in model.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.parameters(), lr=0.0001) # Daha düşük LR [cite: 209]

best_acc = 0


# --- BU KISMI DÖNGÜNÜN ÜSTÜNE EKLE ---
def train_epoch(model, loader, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device).long()
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total

def eval_epoch(model, loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device).long()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total
# ------------------------------------

print("\n🟢 Aşama 2: Tüm model öğreniyor (Hedef %90+)...")
# ============================================================
# BÖLÜM 6: AŞAMA 2 - Fine-tuning (Eğitimi Gerçekten Başlatma)
# ============================================================
for epoch in range(20):
    # Eğitim turu
    tr_loss, tr_acc = train_epoch(model, train_loader, optimizer)
    # Test/Doğrulama turu
    vl_loss, vl_acc = eval_epoch(model, test_loader)
    
    # Sonuçları kaydet (Grafik için şart!)
    history['train_acc'].append(tr_acc)
    history['val_acc'].append(vl_acc)
    history['train_loss'].append(tr_loss)
    history['val_loss'].append(vl_loss)
    
    print(f"Epoch {epoch+1:2d}/15 | Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f} | Val Acc: {vl_acc:.4f}")

    # En iyi modeli kaydetme mantığı
    if vl_acc > best_acc:
        best_acc = vl_acc
        torch.save(model.state_dict(), 'dermnet_uzman_model.pth')


# ============================================================
# BÖLÜM 7: SONUÇ GRAFİKLERİ
# ============================================================
import matplotlib.pyplot as plt

# 1. Doğruluk (Accuracy) Grafiği
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history['train_acc'], label='Eğitim Başarısı')
plt.plot(history['val_acc'], label='Test Başarısı')
plt.title('Model Doğruluk Oranı')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()

# 2. Kayıp (Loss) Grafiği
plt.subplot(1, 2, 2)
plt.plot(history['train_loss'], label='Eğitim Kaybı')
plt.plot(history['val_loss'], label='Test Kaybı')
plt.title('Model Kayıp (Loss) Oranı')
plt.xlabel('Epoch')
plt.ylabel('Kayıp')
plt.legend()

plt.tight_layout()
plt.savefig('egitim_grafigi.png', dpi=150)
print("✅ egitim_grafigi.png başarıyla kaydedildi!")
plt.show()