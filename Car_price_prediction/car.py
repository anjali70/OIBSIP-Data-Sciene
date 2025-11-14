
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import tkinter as tk
from tkinter import ttk, messagebox

# ----------- Load and Prepare Data -----------
data = pd.read_csv("car_data.csv")

# Create encoders for all categorical columns
encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    enc = LabelEncoder()
    data[col] = enc.fit_transform(data[col])
    encoders[col] = enc

# Define X, y
X = data.drop(columns=['Selling_Price', 'Price'], errors='ignore')
y = data['Selling_Price'] if 'Selling_Price' in data.columns else data.iloc[:, -1]

# Train model
model = LinearRegression()
model.fit(X, y)

# ----------- GUI SETUP -----------
root = tk.Tk()
root.title("🚗 Car Price Prediction")
root.geometry("480x580")
root.config(bg="#1e1e1e")

title = tk.Label(root, text="🚗 Car Price Prediction", font=("Arial", 18, "bold"), bg="#1e1e1e", fg="#00FFCC")
title.pack(pady=15)

entries = {}

def create_input_field(parent, name, options=None):
    frame = tk.Frame(parent, bg="#1e1e1e")
    frame.pack(pady=5)
    lbl = tk.Label(frame, text=name, width=15, anchor="w", fg="white", bg="#1e1e1e", font=("Arial", 11))
    lbl.pack(side="left", padx=10)
    
    if options:
        cb = ttk.Combobox(frame, values=options, width=18, state="readonly", font=("Arial", 10))
        cb.current(0)
        cb.pack(side="left")
        entries[name] = cb
    else:
        entry = tk.Entry(frame, width=20, font=("Arial", 11))
        entry.pack(side="left")
        entries[name] = entry

# Create input fields (dropdowns for categorical)
for col in X.columns:
    if col in encoders.keys():
        create_input_field(root, col, options=list(encoders[col].classes_))
    else:
        create_input_field(root, col)

# ----------- Prediction Function -----------
def predict_price():
    try:
        user_input = {}
        for col in X.columns:
            val = entries[col].get()
            if col in encoders.keys():
                user_input[col] = encoders[col].transform([val])[0]
            else:
                user_input[col] = float(val)
        
        new_df = pd.DataFrame([user_input])
        predicted = model.predict(new_df)[0]
        messagebox.showinfo("Predicted Price", f"Estimated Car Price: ₹{predicted:.2f}")
    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {e}")

# ----------- Button -----------
btn = tk.Button(root, text="Predict Price", command=predict_price,
                bg="#00FFCC", fg="black", font=("Arial", 12, "bold"), width=15)
btn.pack(pady=25)

root.mainloop()
