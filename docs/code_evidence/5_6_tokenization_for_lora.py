class _SFTData(torch.utils.data.Dataset):
    def __init__(self, tok, pairs, max_len=640):
        self.items = []
        for prompt, completion in pairs:
            p = tok(prompt, add_special_tokens=True)["input_ids"]
            c = tok(" " + completion.strip(), add_special_tokens=False)["input_ids"]
            c = c + [tok.eos_token_id]
            if len(c) >= max_len:
                raise ValueError("Completion exceeds max_len; increase the training context length")
            p = p[-(max_len - len(c)):]
            ids = p + c
            labels = [-100] * len(p) + c    # loss only on completion
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]
