import tkinter as tk
from tkinter import messagebox
import joblib
import os

# Load trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "spam_classifier.joblib")
if not os.path.exists(MODEL_PATH):
    messagebox.showerror("Error", "Model not found. Train it first using train.py")
    exit()

model = joblib.load(MODEL_PATH)

# Prediction function
def predict_spam():
    text = text_input.get("1.0", tk.END).strip()
    if not text:
        messagebox.showwarning("Warning", "Enter a message first!")
        return

    pred = model.predict([text])[0]
    result = "SPAM 🚨" if pred == 1 else "HAM ✅ (Not Spam)"

    result_label.config(text=result, fg="red" if pred == 1 else "green")

# Create main window
root = tk.Tk()
root.title("Email Spam Detector")
root.geometry("500x350")
root.resizable(False, False)
root.configure(bg="#f0f0f0")

# UI elements
tk.Label(root, text="Enter message:", font=("Arial", 12, "bold"), bg="#f0f0f0").pack(pady=10)

text_input = tk.Text(root, height=8, width=55, wrap="word", font=("Arial", 11))
text_input.pack(padx=10, pady=5)

tk.Button(root, text="Detect Spam", font=("Arial", 12, "bold"),
          bg="#0078D7", fg="white", relief="raised", command=predict_spam).pack(pady=15)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"), bg="#f0f0f0")
result_label.pack(pady=10)

tk.Label(root, text="Model: spam_classifier.joblib", font=("Arial", 9), bg="#f0f0f0", fg="gray").pack(side="bottom", pady=5)

root.mainloop()
