## A2: Language Model – Grimm’s Fairy Tales
**By st124876**

This project implements a word‑level LSTM language model trained on the public‑domain book *Grimms’ Fairy Tales* from Project Gutenberg, and exposes the model via a simple Flask web application for interactive text generation. 

***

## 1. Project Structure

```bash
NLP_A2/
├── app/
│   ├── app.py                # Flask web application
│   ├── lstm_model.py         # LSTM language model definition (for inference)
│   └── templates/
│       └── index.html        # Simple UI with input box + output area
├── code_along/               # Provided lab notebooks
├── dataset/
│   └── grimms_fairy_tales.txt
├── guide/
│   └── A2_walkthrough.md     # Step‑by‑step explanation (notes)
├── instruction/
│   └── A2_Language_Model.pdf # Assignment description
├── lecture_/                 # Lecture slides (RNN, LSTM)
├── model/
│   ├── grimms_lm_state_dict.pt  # Trained model weights (state_dict)
│   └── vocab.pth                # Saved vocabulary object
└── notebook/
    └── code_1.ipynb          # Main training & experimentation notebook
```

***

## 2. Dataset

### 2.1 Source and description

For this assignment I use the **“Grimms’ Fairy Tales”** corpus from Project Gutenberg (EBook No. 2591). The file contains around 540k characters of English narrative text consisting of many classic fairy tales (e.g., “Hansel and Gretel”, “Cinderella”, “Little Red‑Cap”). The text is rich in vocabulary and sentence structures and is therefore suitable for training a neural language model to generate story‑style text. The ebook is in the public domain and is distributed under the Project Gutenberg License. [gutenberg](http://www.gutenberg.org/ebooks/2591)

**Dataset credit**

> “Grimms’ Fairy Tales” by Jacob Grimm and Wilhelm Grimm, Project Gutenberg EBook #2591, Plain Text UTF‑8 (https://www.gutenberg.org/ebooks/2591). [gutenberg](https://www.gutenberg.org/policy/license.html)

The raw text file is downloaded as `grimms_fairy_tales.txt` and stored in the `dataset/` folder.

***

## 3. Preprocessing Pipeline

All preprocessing is implemented in `notebook/code_1.ipynb`. 

### 3.1 Cleaning Project Gutenberg boilerplate

The raw text includes license information and metadata before and after the actual book content. I remove this boilerplate using the standard “START/END OF THE PROJECT GUTENBERG EBOOK” markers:

```python
def strip_gutenberg_header_footer(raw_text: str) -> str:
    lines = raw_text.splitlines()
    start_idx = 0
    end_idx = len(lines)

    for i, line in enumerate(lines):
        if "START OF THE PROJECT GUTENBERG EBOOK" in line.upper():
            start_idx = i + 1
            break

    for i in range(len(lines) - 1, -1, -1):
        if "END OF THE PROJECT GUTENBERG EBOOK" in lines[i].upper():
            end_idx = i
            break

    core_lines = lines[start_idx:end_idx]
    return "\n".join(core_lines).strip()
```

The resulting `clean_text` starts at the book title and ends before the license footer. [stackoverflow](https://stackoverflow.com/questions/1269146/how-to-strip-headers-footers-from-project-gutenberg-texts)

### 3.2 Train / validation / test split

I split the cleaned corpus into three contiguous segments using a simple character‑level split with ratios 80% train, 10% validation, and 10% test:

```python
def split_corpus(text: str, train_ratio=0.8, valid_ratio=0.1):
    n = len(text)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))

    train_text = text[:train_end]
    valid_text = text[train_end:valid_end]
    test_text  = text[valid_end:]
    return train_text, valid_text, test_text
```

This preserves local context within each split while allowing held‑out evaluation on unseen parts of the book. [stackoverflow](https://stackoverflow.com/questions/38250710/how-to-split-data-into-3-sets-train-validation-and-test)

### 3.3 From text to tokenized sentences

Each split string is converted into a list of non‑empty lines, which roughly correspond to sentences or short paragraphs:

```python
def text_to_examples(text: str):
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return [{"text": l} for l in lines]
```

I then tokenize each line into word‑level tokens. In the notebook I use `torchtext`’s `basic_english` tokenizer; in the Flask app I use a simple regex‑based tokenizer with similar behavior (lowercasing and splitting on words and punctuation). [docs.pytorch](https://docs.pytorch.org/text/stable/data_utils.html)

### 3.4 Vocabulary and numericalization

The vocabulary is built **only from the tokenized training set** using `build_vocab_from_iterator` with `min_freq=3` to drop extremely rare words. Two special tokens are added:

- `<unk>` at index 0 (unknown words)  
- `<eos>` at index 1 (end‑of‑sentence marker)

Unknown tokens are mapped to `<unk>` via `set_default_index`:

```python
from torchtext.vocab import build_vocab_from_iterator

def yield_tokens(dataset):
    for ex in dataset:
        if ex["tokens"]:
            yield ex["tokens"]

vocab = build_vocab_from_iterator(yield_tokens(train_tokenized), min_freq=3)
vocab.insert_token("<unk>", 0)
vocab.insert_token("<eos>", 1)
vocab.set_default_index(vocab["<unk>"])
```

Each tokenized line is then converted into a sequence of ids with `<eos>` appended at the end. [docs.pytorch](https://docs.pytorch.org/text/stable/vocab.html)

### 3.5 Batching for language modeling

Following the provided LSTM‑LM lab, I concatenate all token ids from a split into a single long sequence, then reshape into a tensor of shape `[batch_size, seq_len_total]`:

```python
def get_data(dataset, vocab, batch_size):
    data = []
    for example in dataset:
        tokens = example["tokens"]
        if not tokens:
            continue
        tokens = tokens + ["<eos>"]
        ids = [vocab[token] for token in tokens]
        data.extend(ids)

    data = torch.LongTensor(data)
    num_batches = data.shape[0] // batch_size
    data = data[:num_batches * batch_size]
    data = data.view(batch_size, num_batches)
    return data
```

This layout allows efficient training with truncated backpropagation through time using fixed sequence length windows. 

***

## 4. Model Architecture and Training

### 4.1 LSTM language model

The model is adapted from the course’s `LSTM-LM.ipynb`. It is a multi‑layer LSTM language model with:

- Word embedding layer  
- 2‑layer LSTM with hidden size 512  
- Dropout layer  
- Linear output layer projecting to vocabulary size  

```python
class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout_rate):
        super().__init__()
        self.num_layers = num_layers
        self.hid_dim = hid_dim

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(
            emb_dim, hid_dim,
            num_layers=num_layers,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hid_dim, vocab_size)
        self.init_weights()
    ...
```

The model predicts the next word given the previous words in the sequence by applying a softmax over the vocabulary at each time step. 

### 4.2 Training objective and procedure

- **Objective:** next‑word prediction with cross‑entropy loss between predicted distribution and actual next token ids.  
- **Optimizer:** Adam with learning rate `1e‑3`.  
- **Regularization:** dropout and gradient clipping with max‑norm 0.25.  
- **Scheduler:** `ReduceLROnPlateau` halves the learning rate when validation loss stops improving. 

I iterate over the batched data with a fixed decoding length `seq_len = 50`. For each window, `get_batch` returns `(src, target)` where `target` is shifted by one token. The LSTM hidden state is initialized at the start of each epoch and detached between batches to avoid backpropagating through the entire corpus. 

### 4.3 Training results

After approximately 20 epochs, the model achieves:

- Training perplexity decreasing from about 499 to ~78  
- Validation perplexity decreasing from about 205 to ~76  

This indicates that the model has learned a reasonable language model over the Grimm fairy‑tale text, although the generated sentences can still be noisy due to the small corpus and relatively simple architecture. 

The trained weights are saved as:

```python
torch.save(model.state_dict(), "../model/grimms_lm_state_dict.pt")
torch.save(vocab, "../model/vocab.pth")
```

***

## 5. Web Application (Task 3)

The Flask app in `app/app.py` loads the trained LSTM language model and exposes a simple web interface for text generation. 

### 5.1 Running the app

From the `app/` directory, using the Python 3.11 environment:

```bash
"C:\Users\Legion 5 Pro\AppData\Local\Programs\Python\Python311\python.exe" -m pip install flask torch
"C:\Users\Legion 5 Pro\AppData\Local\Programs\Python\Python311\python.exe" app.py
```

Then open `http://127.0.0.1:5000/` in a browser.

### 5.2 How the web app interfaces with the model

At startup, `app.py`:

1. Resolves the `model/` directory relative to `app/`.  
2. Loads the saved vocabulary and model weights:

   ```python
   MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
   vocab = torch.load(os.path.join(MODEL_DIR, "vocab.pth"))

   from lstm_model import LSTMLanguageModel

   model = LSTMLanguageModel(vocab_size, emb_dim, hid_dim, num_layers, dropout_rate).to(device)
   state_dict = torch.load(os.path.join(MODEL_DIR, "grimms_lm_state_dict.pt"), map_location=device)
   model.load_state_dict(state_dict)
   model.eval()
   ```

3. Defines a lightweight tokenizer (`simple_tokenize`) compatible with the training tokenizer, plus helper functions to encode tokens into ids and decode ids back into tokens.

When the user submits a prompt via the HTML form:

1. The `/` route receives the text from `request.form["prompt"]`.  
2. The `generate_text` function:
   - Tokenizes the prompt.  
   - Encodes tokens to ids using the loaded `vocab` (unknown words map to `<unk>`).  
   - Feeds the prompt through the LSTM to obtain the final hidden state.  
   - Iteratively samples the next token from the model’s output distribution (with temperature scaling) up to a fixed `max_new_tokens` or until an `<eos>` token is produced.  
   - Decodes the generated token ids back into words and joins them into a continuation string. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

3. The view function renders `index.html`, displaying both the original prompt and the generated continuation:

```html
<p><b>{{ prompt }}</b> {{ generated }}</p>
```

This satisfies the assignment requirements: the application includes an input box, generates and displays a continuation of the input text, and the README explains how the web application interfaces with the language model. 

---

**Example screenshots of web application**

Query: "the princess was"

![alt text](figure/the_princess_was.png)

Query: "once upon a time"

![alt text](figure/once_upon_a_time.png)