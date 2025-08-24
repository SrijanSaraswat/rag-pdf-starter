from .chunker import split_text

def main():
    txt = "This is a small test to verify chunker splits a sequence of words into chunks with overlap." * 20
    chunks = split_text(txt, max_tokens=30, overlap=5)
    print(f"Chunks: {len(chunks)}")
    for i, c in enumerate(chunks[:3], 1):
        print(i, len(c.split()), "tokens")  # approx

if __name__ == "__main__":
    main()
