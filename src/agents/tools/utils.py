
from typing import List
import pickle

from pypdf import PdfReader



def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()

def recursive_character_splitter(text: str,chunk_size: int = 800,chunk_overlap: int = 100,separators=None) -> List[str]:

    if separators is None:
        separators = ["\n\n", "\n", ".", "?", "!", ";", ",", " "]

    text = text.strip()

    if len(text) <= chunk_size:
        return [text]

    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            chunks = []
            current = ""

            for part in parts:
                piece = part if current == "" else (sep + part)
                if len(current) + len(piece) <= chunk_size:
                    current += piece
                else:
                    chunks.append(current)
                    current = part

            if current:
                chunks.append(current)

            
            final_chunks = []
            for ch in chunks:
                if len(ch) > chunk_size:
                    final_chunks.extend(
                        recursive_character_splitter(ch, chunk_size, chunk_overlap, separators)
                    )
                else:
                    final_chunks.append(ch)

            
            with_overlap = []
            for i, chunk in enumerate(final_chunks):
                if i == 0:
                    with_overlap.append(chunk)
                else:
                    overlap = final_chunks[i - 1][-chunk_overlap:]
                    with_overlap.append(overlap + chunk)

            return with_overlap
    return [text[i: i + chunk_size] for i in range(0, len(text), chunk_size - chunk_overlap)]

def process_pdf_for_recursive_chunks(pdf_path: str) -> List[str]:
    text = extract_text_from_pdf(pdf_path)
    chunks = recursive_character_splitter(text)
    return chunks

def save_pickle(chunks, embeddings, file_path="stored_vectors.pkl"):
    with open(file_path, "wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)

def load_pickle(file_path="stored_vectors.pkl"):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["embeddings"]
