import os
import re
from pathlib import Path

class KeywordFilteringMouth:
    def __init__(self, vault_dir: str):
        self.vault_dir = Path(vault_dir)
        # Common English stop words to exclude from matching
        self.stop_words = {
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", 
            "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", 
            "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", 
            "theirs", "themselves", "what", "which", "who", "whom", "this", "that", 
            "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", 
            "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
            "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", 
            "at", "by", "for", "with", "about", "against", "between", "into", "through", 
            "during", "before", "after", "above", "below", "to", "from", "up", "down", 
            "in", "out", "on", "off", "over", "under", "again", "further", "then", 
            "once", "here", "there", "when", "where", "why", "how", "all", "any", 
            "both", "each", "few", "more", "most", "other", "some", "such", "no", 
            "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", 
            "t", "can", "will", "just", "don", "should", "now", "tell", "write", "know", 
            "dont", "heard", "owns", "specs", "choose", "explain", "works", "lost", "did"
        }
        self.vocabulary = self._build_vocabulary()

    def _build_vocabulary(self) -> list:
        """Scans the vault directory and extracts all note names as known entities."""
        vocab = set()
        if not self.vault_dir.exists():
            return []
            
        # Scan all .md files in the vault
        for path in self.vault_dir.glob("**/*.md"):
            # Exclude folder notes and templates
            if path.name.startswith("0") or "Templates" in path.parts:
                continue
            
            # Get the base name (e.g. "Ferrari-LaFerrari-Base-2015" -> "Ferrari LaFerrari Base 2015")
            name = path.stem.replace("-", " ")
            vocab.add(name)
            
            # Also add individual parts of names for partial matching
            parts = name.split()
            for part in parts:
                if len(part) >= 2:
                    vocab.add(part)
                    
        # Exclude stop words
        filtered_vocab = {v for v in vocab if v.lower() not in self.stop_words}
        return sorted(list(filtered_vocab))

    def extract_keywords(self, query: str) -> tuple:
        """Parses the query, filters out filler words, and returns matching vault entities."""
        # Clean and tokenize the query into words (lowercase)
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Build a lowercase lookup map for our vocabulary
        vocab_lower = {v.lower(): v for v in self.vocabulary}
        
        kept_entities = []
        dropped_words = []
        
        # Check n-grams from 3 down to 1
        matched_indices = set()
        
        # 1. Check 3-grams (e.g. "kv cache serialization", "rion architecture")
        for i in range(len(words) - 2):
            ngram = " ".join(words[i:i+3])
            if ngram in vocab_lower:
                kept_entities.append(vocab_lower[ngram])
                matched_indices.update(range(i, i+3))
                
        # 2. Check 2-grams (e.g. "kv cache", "ferrari f40")
        for i in range(len(words) - 1):
            if i in matched_indices or (i+1) in matched_indices:
                continue
            ngram = " ".join(words[i:i+2])
            if ngram in vocab_lower:
                kept_entities.append(vocab_lower[ngram])
                matched_indices.update(range(i, i+2))
                
        # 3. Check 1-grams (individual words)
        for i, word in enumerate(words):
            if i in matched_indices:
                continue
            if word in vocab_lower:
                kept_entities.append(vocab_lower[word])
                matched_indices.add(i)
            else:
                # Discard stop words and non-vocabulary words
                dropped_words.append(word)
                
        # Deduplicate kept entities while preserving order
        seen = set()
        unique_kept = []
        for ent in kept_entities:
            if ent not in seen:
                seen.add(ent)
                unique_kept.append(ent)
                
        return unique_kept, dropped_words
