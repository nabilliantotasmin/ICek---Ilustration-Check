import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from datetime import datetime
from model import AnimeCNN
import warnings

# Suppress PyTorch 2.6+ warnings
warnings.filterwarnings('ignore', category=FutureWarning)

class AnimeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['AI', 'Human']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.samples = []
        
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if os.path.exists(cls_dir):
                for img_name in os.listdir(cls_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append((
                            os.path.join(cls_dir, img_name), 
                            self.class_to_idx[cls]
                        ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

class FileOnlyTrainer:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.best_model_path = os.path.join(model_dir, 'best_balanced.pth')
        self.backup_model_path = os.path.join(model_dir, 'best_balanced_backup.pth')
        self.temp_model_path = os.path.join(model_dir, 'temp_training.pth')
        
        os.makedirs(model_dir, exist_ok=True)
        
    def load_model_safe(self, model, model_path):
        """Load model dengan handle PyTorch 2.6+ weights_only"""
        try:
            # PyTorch 2.6+ default weights_only=True, kita force False untuk compatibility
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                return checkpoint.get('metadata', {})
            else:
                # Legacy format
                model.load_state_dict(checkpoint)
                return {'format': 'legacy'}
                
        except Exception as e:
            print(f"⚠️  Load error: {e}")
            return None
    
    def validate_existing_model(self):
        """Validasi model yang sudah ada"""
        if not os.path.exists(self.best_model_path):
            return None, False
        
        print(f"\n{'='*60}")
        print("🔍 VALIDASI MODEL EXISTING")
        print(f"{'='*60}")
        print(f"File: {self.best_model_path}")
        print(f"Size: {os.path.getsize(self.best_model_path) / 1024:.1f} KB")
        print(f"Modified: {datetime.fromtimestamp(os.path.getmtime(self.best_model_path))}")
        
        test_model = AnimeCNN().to(self.device)
        metadata = self.load_model_safe(test_model, self.best_model_path)
        
        if metadata is None:
            print(f"❌ Model tidak valid")
            print(f"{'='*60}\n")
            return None, False
        
        print(f"✅ Model valid")
        
        # Test inference
        try:
            test_model.eval()
            with torch.no_grad():
                dummy = torch.randn(1, 3, 128, 128).to(self.device)
                _ = test_model(dummy)
            print(f"✅ Test inference OK")
        except Exception as e:
            print(f"⚠️  Inference test gagal: {e}")
        
        if metadata and metadata.get('best_f1'):
            print(f"\n📊 Info: F1={metadata.get('best_f1'):.4f}, Epoch={metadata.get('best_epoch')}")
        
        print(f"{'='*60}\n")
        return metadata, True
    
    def save_model_with_metadata(self, model, filepath, metadata):
        """Simpan model dengan metadata - HINDARI numpy array"""
        # Convert numpy types ke Python native types untuk compatibility
        clean_metadata = {}
        for key, value in metadata.items():
            if isinstance(value, np.integer):
                clean_metadata[key] = int(value)
            elif isinstance(value, np.floating):
                clean_metadata[key] = float(value)
            elif isinstance(value, np.ndarray):
                clean_metadata[key] = value.tolist()
            else:
                clean_metadata[key] = value
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'metadata': clean_metadata
        }
        torch.save(save_dict, filepath)
    
    def load_or_init_model(self, model):
        """Load existing atau init baru"""
        metadata, is_valid = self.validate_existing_model()
        
        if is_valid:
            print(f"\n{'='*60}")
            print("🔄 INCREMENTAL LEARNING MODE")
            print(f"{'='*60}")
            
            self.load_model_safe(model, self.best_model_path)
            
            # Backup
            import shutil
            shutil.copy(self.best_model_path, self.backup_model_path)
            print(f"✅ Backup: {self.backup_model_path}")
            
            if metadata and metadata.get('best_f1'):
                print(f"\n📊 Previous: F1={metadata['best_f1']:.4f}, Epoch={metadata['best_epoch']}")
            
            print(f"{'='*60}\n")
            return True, metadata.get('best_f1', 0.0) if metadata else 0.0
        
        print(f"\n{'='*60}")
        print("🆕 FRESH TRAINING MODE")
        print("No valid model found. Training from scratch.")
        print(f"{'='*60}\n")
        return False, 0.0
    
    def train(self, epochs=30, batch_size=16, lr=0.0001, patience=5):
        """Training dengan file-only tracking"""
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"{'='*60}")
        print(f"🚀 TRAINING SESSION: {session_id}")
        print(f"{'='*60}")
        
        if self.device.type == 'cpu':
            torch.set_num_threads(4)
            print(f"Device: CPU (threads: {torch.get_num_threads()})")
        else:
            print(f"Device: {self.device}")
        
        # Transforms
        train_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Datasets
        full_train = AnimeDataset('dataset', transform=train_transform)
        full_val = AnimeDataset('dataset', transform=val_transform)
        
        if len(full_train) == 0:
            print("❌ Dataset kosong!")
            return None
        
        ai_count = sum(1 for _, l in full_train.samples if l == 0)
        human_count = sum(1 for _, l in full_train.samples if l == 1)
        
        print(f"\n📁 Dataset: {len(full_train)} images")
        print(f"   AI: {ai_count} | Human: {human_count} | Ratio: 1:{human_count/ai_count:.1f}")
        
        ratio = human_count / ai_count
        weight_ai = min(np.sqrt(ratio), 2.5)
        weight_human = 1.0
        print(f"⚖️  Weights: AI={weight_ai:.2f}, Human={weight_human:.2f}")
        
        # Split
        dataset_size = len(full_train)
        indices = list(range(dataset_size))
        np.random.seed(42)
        np.random.shuffle(indices)
        
        train_size = int(0.8 * dataset_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        train_dataset = Subset(full_train, train_indices)
        val_dataset = Subset(full_val, val_indices)
        
        print(f"📊 Split: {len(train_dataset)} train, {len(val_dataset)} val")
        
        # DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Model
        model = AnimeCNN().to(self.device)
        
        # Load existing atau fresh
        is_incremental, prev_best_f1 = self.load_or_init_model(model)
        
        # Loss & Optimizer
        class_weights = torch.tensor([weight_ai, weight_human], dtype=torch.float32).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        effective_lr = lr * 0.5 if is_incremental else lr
        print(f"🔧 AdamW (lr={effective_lr})")
        
        optimizer = optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
        
        # Training tracking
        best_f1 = 0.0
        best_epoch = 0
        patience_counter = 0
        
        print(f"\n{'='*60}")
        print("🏃 STARTING TRAINING")
        print(f"Previous Best: {prev_best_f1:.4f}" if prev_best_f1 > 0 else "No previous benchmark")
        print(f"{'='*60}\n")
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Validation
            model.eval()
            all_preds, all_labels = [], []
            val_loss = 0.0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    _, predicted = outputs.max(1)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            # Metrics
            val_loss /= len(val_loader)
            f1_per_class = f1_score(all_labels, all_preds, average=None)
            f1_ai, f1_human = f1_per_class[0], f1_per_class[1]
            macro_f1 = f1_score(all_labels, all_preds, average='macro')
            
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs} | LR: {current_lr:.6f}")
            print(f"Train: {train_loss/len(train_loader):.4f} | Val: {val_loss:.4f}")
            print(f"F1 AI: {f1_ai:.4f} | Human: {f1_human:.4f} | Macro: {macro_f1:.4f}")
            print(f"\n{classification_report(all_labels, all_preds, target_names=['AI', 'Human'], digits=4)}")
            
            # Track best
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_epoch = epoch + 1
                patience_counter = 0
                
                torch.save(model.state_dict(), self.temp_model_path)
                print(f"✅ NEW BEST: F1={best_f1:.4f} @ Epoch {best_epoch}")
            else:
                patience_counter += 1
                print(f"⏳ No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    print(f"🛑 EARLY STOPPING")
                    break
            
            scheduler.step(macro_f1)
            print(f"{'='*60}")
        
        # Final comparison dan save
        print(f"\n{'='*60}")
        print("🏁 TRAINING COMPLETE")
        print(f"Session Best: {best_f1:.4f} @ Epoch {best_epoch}")
        print(f"Previous Best: {prev_best_f1:.4f}" if prev_best_f1 > 0 else "No previous model")
        
        is_better = best_f1 > prev_best_f1
        
        if is_better:
            print(f"\n🎉 NEW OVERALL BEST! Saving...")
            
            if os.path.exists(self.temp_model_path):
                model.load_state_dict(torch.load(self.temp_model_path, map_location=self.device, weights_only=False))
            
            # Metadata dengan Python native types (bukan numpy)
            metadata = {
                'session_id': session_id,
                'timestamp': datetime.now().isoformat(),
                'best_f1': float(best_f1),  # Convert ke float native
                'best_epoch': int(best_epoch),  # Convert ke int native
                'ai_count': int(ai_count),
                'human_count': int(human_count),
                'total_images': int(len(full_train)),
                'is_incremental': bool(is_incremental),
                'learning_rate': float(effective_lr),
                'final_f1_ai': float(f1_ai),
                'final_f1_human': float(f1_human),
                'has_metadata': True
            }
            
            self.save_model_with_metadata(model, self.best_model_path, metadata)
            print(f"✅ Saved: {self.best_model_path}")
        else:
            print(f"\n⚠️  Not better ({prev_best_f1:.4f}). Keeping existing.")
        
        # Cleanup
        if os.path.exists(self.temp_model_path):
            os.remove(self.temp_model_path)
        
        print(f"\n{'='*60}")
        print("📈 SUMMARY")
        print(f"Result: {'✅ NEW BEST' if is_better else '❌ Kept Previous'}")
        print(f"Best F1: {max(best_f1, prev_best_f1):.4f}")
        print(f"{'='*60}\n")
        
        return {
            'session_id': session_id,
            'best_f1': best_f1,
            'is_better': is_better,
            'is_incremental': is_incremental
        }

def main():
    trainer = FileOnlyTrainer()
    result = trainer.train(epochs=30, batch_size=16, lr=0.0001, patience=5)
    
    if result:
        print(f"✨ Done! Session: {result['session_id']}")

if __name__ == '__main__':
    main()