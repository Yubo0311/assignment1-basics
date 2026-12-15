from regex import compile
# pre-tokenization pattern definition
PAT = compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# special tokens definition
SPECIAL_TOKENS = [b"<|endoftext|>"]