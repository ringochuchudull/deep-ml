import re

def tokenize(vocab: dict[str, int], text, mode: str):
    if mode == "encode":
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [item.strip() for item in preprocessed if item.strip()]
        unk_id = vocab["<|unk|>"]
        return [vocab.get(token, unk_id) for token in tokens]

    elif mode == "decode":
        id_to_token = {idx: token for token, idx in vocab.items()}
        decoded = " ".join(id_to_token.get(idx, "<|unk|>") for idx in text)
        return re.sub(r'\s+([,.:;?!"()\'])', r'\1', decoded)

    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'encode' or 'decode'.")