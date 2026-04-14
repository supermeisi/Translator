from datasets import load_dataset, concatenate_datasets

books = load_dataset("Helsinki-NLP/opus_books", "de-en", split="train")
opus100 = load_dataset("Helsinki-NLP/opus-100", "de-en", split="train")

# Kleine Teilmenge aus Books + größere aus OPUS-100
books = books.select(range(min(50_000, len(books))))
opus100 = opus100.select(range(min(300_000, len(opus100))))

mixed = concatenate_datasets([books, opus100])

with open("data_mixed.txt", "w", encoding="utf-8") as f:
    for item in mixed:
        t = item["translation"]
        de = t["de"].replace("\t", " ").replace("\n", " ").strip()
        en = t["en"].replace("\t", " ").replace("\n", " ").strip()
        if de and en:
            f.write(f"{de}\t{en}\n")
