import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

class ASDModel(nn.Module):
    def __init__(self, input_dim):
        super(ASDModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, 32)
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.drop1(x)
        x = self.relu(self.fc2(x))
        x = self.drop2(x)
        return self.sigmoid(self.out(x))

def train():
    df = pd.read_csv("autism_dataset.csv")
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    df = df.rename(columns={
        "jauundice": "jaundice",
        "family_asd": "family_history",
    })
    
    target_candidates = ["class/asd", "class", "asd", "label", "target"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    
    le = LabelEncoder()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = le.fit_transform(df[col].astype(str))
        
    drop_cols = {"result", "used_app_before", target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y.values, test_size=0.2, stratify=y.values, random_state=42)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).view(-1, 1)
    
    # Calculate pos weight for imbalance
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    
    model = ASDModel(X_train.shape[1])
    # Use BCEWithLogitsLoss if no sigmoid on out, but we have Sigmoid so BCELoss (weight applied manually if desired, but let's keep it simple)
    criterion = nn.BCELoss(weight=torch.where(y_train_t == 1, torch.tensor([pos_weight], dtype=torch.float32), torch.tensor([1.0], dtype=torch.float32)))
    
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4) # weight_decay adds L2 regularization scaling

    print("Training PyTorch Neural Net with Dropout for Uncertainty bounds...")
    for epoch in range(150):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test).view(-1, 1)
    with torch.no_grad():
        preds = model(X_test_t)
        acc = ((preds > 0.5) == y_test_t).float().mean()
        print(f"Test Accuracy: {acc.item():.4f}")

    # Save things
    torch.save(model.state_dict(), "asd_model_nn.pth")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(feature_cols, "feature_order.pkl")
    
    # Save a small background tensor for SHAP explainer
    # DeepExplainer needs background sample, select 100 random samples
    if len(X_train_t) > 100:
        indices = torch.randperm(len(X_train_t))[:100]
        bg_tensor = X_train_t[indices]
    else:
        bg_tensor = X_train_t
    torch.save(bg_tensor, "shap_background.pt")
    
    print("Training complete! PyTorch Model, Scaler, and background tensor saved.")

if __name__ == "__main__":
    train()
