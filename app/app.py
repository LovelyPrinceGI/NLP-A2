# app/app.py
# "C:\Users\Legion 5 Pro\AppData\Local\Programs\Python\Python311\python.exe" app.py --- run this command
import os
import math
from flask import Flask, render_template, request

import torch
import torch.nn as nn
from torchtext.data.utils import get_tokenizer

# ===== 1. โหลด vocab + model =====

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

vocab_path = os.path.join(MODEL_DIR, "vocab.pth")
model_path = os.path.join(MODEL_DIR, "grimms_lm_state_dict.pt")

vocab = torch.load(vocab_path)

from lstm_model import LSTMLanguageModel  # ดูหัวข้อ 2.3 ด้านล่าง

vocab_size = len(vocab)
emb_dim = 512
hid_dim = 512
num_layers = 2
dropout_rate = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMLanguageModel(vocab_size, emb_dim, hid_dim, num_layers, dropout_rate).to(device)
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.eval()

tokenizer = get_tokenizer("basic_english")


# ===== 2. ฟังก์ชันช่วย encode / decode / generate =====

def encode_tokens(tokens):
    return [vocab[token] for token in tokens]

def decode_ids(ids):
    itos = vocab.get_itos()
    return [itos[i] for i in ids]

@torch.no_grad()
def generate_text(prompt, max_new_tokens=30, temperature=1.0):
    model.eval()
    tokens = tokenizer(prompt)
    if not tokens:
        return ""

    input_ids = encode_tokens(tokens)
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)

    hidden = model.init_hidden(batch_size=1, device=device)

    # วิ่ง LSTM ผ่าน prompt ก่อน
    _, hidden = model(input_tensor, hidden)

    generated_ids = []

    last_input = input_tensor[:, -1:]

    for _ in range(max_new_tokens):
        logits, hidden = model(last_input, hidden)
        logits = logits[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        next_token_id = next_id.item()

        if next_token_id == vocab["<eos>"]:
            break

        generated_ids.append(next_token_id)
        last_input = next_id

    generated_tokens = decode_ids(generated_ids)
    return " ".join(generated_tokens)


# ===== 3. Flask routes =====

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    generated = ""
    prompt = ""

    if request.method == "POST":
        prompt = request.form.get("prompt", "")
        if prompt.strip():
            generated = generate_text(prompt, max_new_tokens=30, temperature=0.8)

    return render_template("index.html", prompt=prompt, generated=generated)


if __name__ == "__main__":
    app.run(debug=True)
