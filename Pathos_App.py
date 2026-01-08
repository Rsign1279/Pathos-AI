import streamlit as st
import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from torch.utils.data import Dataset, DataLoader

# Page configuration
st.set_page_config(
    page_title="Pathos - Stress Level Predictor",
    page_icon="🧠",
    layout="wide"
)

# Title
st.title("🧠 Pathos - Stress Level Predictor")
st.markdown("Predict stress levels based on Humidity, Temperature, and Step Count")

# Neural Network Model Definition
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(3, 64),   # Input: humidity, temperature, step_count
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)    # Output: continuous stress index
        )
    
    def forward(self, x):
        return self.linear_relu_stack(x)

# Dataset class
class StressDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32).reshape(-1, 1)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Training function with caching
@st.cache_data
def load_and_prepare_data():
    """Load and prepare the dataset"""
    df = pd.read_csv("Stress-Lysis.csv")
    X = df[['Humidity', 'Temperature', 'Step_count']]
    y = df['Stress_Level']
    
    # Standardize inputs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)
    
    return X, y, scaler, df

@st.cache_resource
def train_model(X_train, y_train):
    """Train the neural network model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = NeuralNetwork().to(device)
    
    # Create dataset and dataloader
    train_dataset = StressDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Define loss and optimizer
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    epochs = 100
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Update progress
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        if (epoch + 1) % 10 == 0:
            avg_loss = train_loss / len(train_loader)
            status_text.text(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_loss:.4f}")
    
    progress_bar.empty()
    status_text.empty()
    
    return model, device

# Load data
try:
    X, y, scaler, df = load_and_prepare_data()
    
    # Get data ranges for sliders
    humidity_min = float(df['Humidity'].min())
    humidity_max = float(df['Humidity'].max())
    temp_min = float(df['Temperature'].min())
    temp_max = float(df['Temperature'].max())
    step_min = int(df['Step_count'].min())
    step_max = int(df['Step_count'].max())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Sidebar for model training
    with st.sidebar:
        st.header("Model Training")
        if st.button("Train Model", type="primary"):
            with st.spinner("Training model... This may take a minute."):
                model, device = train_model(X_train, y_train)
                st.session_state['model'] = model
                st.session_state['device'] = device
                st.session_state['scaler'] = scaler
                st.success("Model trained successfully!")
        
        if 'model' in st.session_state:
            st.success("✅ Model is ready!")
            
            # Evaluate model
            if st.button("Evaluate Model"):
                model = st.session_state['model']
                device = st.session_state['device']
                
                model.eval()
                with torch.no_grad():
                    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32).to(device)
                    y_pred = model(X_test_tensor).cpu().numpy().flatten()
                
                r2 = r2_score(y_test.values, y_pred)
                st.metric("R² Score", f"{r2:.4f}")
    
    # Main app interface
    if 'model' not in st.session_state:
        st.info("👈 Please train the model first using the sidebar button.")
    else:
        st.header("Input Parameters")
        
        # Create three columns for sliders
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🌡️ Humidity")
            humidity = st.slider(
                "Humidity (%)",
                min_value=humidity_min,
                max_value=humidity_max,
                value=(humidity_min + humidity_max) / 2,
                step=0.1,
                key="humidity"
            )
            st.metric("Value", f"{humidity:.2f}")
        
        with col2:
            st.subheader("🌡️ Temperature")
            temperature = st.slider(
                "Temperature (°F)",
                min_value=temp_min,
                max_value=temp_max,
                value=(temp_min + temp_max) / 2,
                step=0.1,
                key="temperature"
            )
            st.metric("Value", f"{temperature:.2f}")
        
        with col3:
            st.subheader("👣 Step Count")
            step_count = st.slider(
                "Step Count",
                min_value=step_min,
                max_value=step_max,
                value=(step_min + step_max) // 2,
                step=1,
                key="step_count"
            )
            st.metric("Value", f"{step_count}")
        
        # Prediction section
        st.header("Prediction")
        
        if st.button("Predict Stress Level", type="primary"):
            model = st.session_state['model']
            device = st.session_state['device']
            scaler = st.session_state['scaler']
            
            # Prepare input
            input_data = pd.DataFrame({
                'Humidity': [humidity],
                'Temperature': [temperature],
                'Step_count': [step_count]
            })
            
            # Scale the input
            input_scaled = scaler.transform(input_data)
            input_tensor = torch.tensor(input_scaled, dtype=torch.float32).to(device)
            
            # Make prediction
            model.eval()
            with torch.no_grad():
                prediction = model(input_tensor).cpu().numpy()[0][0]
            
            # Round to nearest stress level (0, 1, or 2)
            stress_level = int(round(prediction))
            stress_level = max(0, min(2, stress_level))  # Clamp between 0 and 2
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Raw Prediction", f"{prediction:.4f}")
            
            with col2:
                # Color-coded stress level
                if stress_level == 0:
                    st.metric("Stress Level", "🟢 Low (0)", delta="Low Stress")
                elif stress_level == 1:
                    st.metric("Stress Level", "🟡 Medium (1)", delta="Moderate Stress")
                else:
                    st.metric("Stress Level", "🔴 High (2)", delta="High Stress")
            
            with col3:
                st.metric("Confidence", f"{100 - abs(prediction - stress_level) * 50:.1f}%")
            
            # Additional info
            st.info(f"""
            **Interpretation:**
            - **Low Stress (0)**: You're doing well! Keep up the good habits.
            - **Medium Stress (1)**: Moderate stress levels detected. Consider taking breaks.
            - **High Stress (2)**: High stress levels. Prioritize rest and relaxation.
            """)
        
        # Data visualization
        with st.expander("📊 View Dataset Statistics"):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Samples", len(df))
            with col2:
                st.metric("Humidity Range", f"{humidity_min:.1f} - {humidity_max:.1f}")
            with col3:
                st.metric("Temperature Range", f"{temp_min:.1f} - {temp_max:.1f}")
            with col4:
                st.metric("Step Count Range", f"{step_min} - {step_max}")
            
            st.dataframe(df.describe(), use_container_width=True)

except FileNotFoundError:
    st.error("❌ Error: Stress-Lysis.csv file not found. Please ensure the file is in the same directory.")
except Exception as e:
    st.error(f"❌ An error occurred: {str(e)}")
    st.exception(e)

