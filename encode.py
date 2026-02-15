from charset import char_to_idx, idx_to_char, blank_idx


def encode_text(text):
    return [char_to_idx[c] for c in text if c in char_to_idx]

def decode_output(indices):
    result = ""
    prev = None
    for idx in indices:
        if idx != blank_idx and idx != prev:
            result += idx_to_char[idx]
        prev = idx
    return result
