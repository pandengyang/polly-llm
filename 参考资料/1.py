from torch.utils.data import Dataset, DataLoader
import torch






class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.max_length = max_length
        self.stride = stride
        self.input_ids = []
        self.target_ids = []

        # Modification
        # token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        token_ids = [int(i) for i in txt.strip().split()]

        # Use a sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

    def __repr__(self):
        lines = [
            f"GPTDatasetV1(samples={len(self)}, max_length={self.max_length}, stride={self.stride})"
        ]
        for i, (inp, tgt) in enumerate(zip(self.input_ids, self.target_ids)):
            lines.append(f"  [{i}] input:  {inp.tolist()}  ->  target: {tgt.tolist()}")
        return "\n".join(lines)

with open("number-data.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
dataset = GPTDatasetV1(raw_text, None, max_length=4, stride=1)

print(dataset)