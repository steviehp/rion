"""
tokenizer.py  --  A simple Byte Pair Encoding (BPE) subword tokenizer implemented from scratch.
"""

class BPETokenizer:
    def __init__(self):
        self.stoi = {}
        self.itos = {}
        self.merges = {}
        self.vocab = []

    def fit(self, text, target_vocab_size):
        # 1. Initialize vocabulary with unique characters in the training corpus
        chars = sorted(list(set(text)))
        self.vocab = list(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        
        # Convert text to initial list of character token IDs
        ids = [self.stoi[c] for c in text]
        
        self.merges = {}
        current_vocab_size = len(self.vocab)
        
        # 2. Iteratively merge the most frequent consecutive pairs
        while current_vocab_size < target_vocab_size:
            pair_counts = {}
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i+1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
                
            if not pair_counts:
                break
                
            # Find the pair with the maximum frequency
            best_pair = max(pair_counts, key=pair_counts.get)
            count = pair_counts[best_pair]
            if count < 2:
                break # Stop if no pair occurs more than once
                
            new_id = current_vocab_size
            new_token_str = self.itos[best_pair[0]] + self.itos[best_pair[1]]
            
            self.vocab.append(new_token_str)
            self.stoi[new_token_str] = new_id
            self.itos[new_id] = new_token_str
            self.merges[best_pair] = new_id
            
            # Apply merge to the list of IDs
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i+1]) == best_pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
            current_vocab_size += 1

    def encode(self, text):
        # Fallback to space or index 0 if character is OOD
        default_char = ' ' if ' ' in self.stoi else self.vocab[0]
        ids = [self.stoi.get(c, self.stoi.get(default_char, 0)) for c in text]
        
        # Iteratively apply merges in insertion order (since python 3.7+ dicts preserve order)
        for pair, new_id in self.merges.items():
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        return "".join([self.itos.get(int(i), '') for i in ids])
