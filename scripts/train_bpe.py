from cs336_basics.tokenizer import train_bpe
import argparse
from pathlib import Path
import logging


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BPE tokenizer parameters parser")
    parser.add_argument("filename", type=str, default="data/small_piece.txt",  help = "Corpus file")
    parser.add_argument("-c", "--count", type=int, default=300, help="vocabulary size")
    parser.add_argument("-l", "--logging", action='store_true', help='Enable DEBUG output')
    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    print(train_bpe(Path(args.filename), args.count ))

