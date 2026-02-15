import string

characters = (
    string.ascii_letters +
    string.digits +
    " +-*/=<>():;,.[]{}"
)

# ajouter BLANK pour CTC
characters = characters + "§"   # dernier index = blank

char_to_idx = {char: idx for idx, char in enumerate(characters)}
idx_to_char = {idx: char for char, idx in char_to_idx.items()}

num_classes = len(characters)
blank_idx = char_to_idx["§"]

print("Nombre de classes :", num_classes)
