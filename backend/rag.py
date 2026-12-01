
from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


class PDFKnowledgeBase:
    def __init__(self):
        self.upload_dir = Path("data/uploaded_files")
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        Path("data/chroma_db").mkdir(parents=True, exist_ok=True)

        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path="data/chroma_db")
        self.collection = self.client.get_or_create_collection(
            name="personal_assistant_pdfs"
        )

    @staticmethod
    def extract_pdf_bytes(pdf_bytes):
        import io
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    @staticmethod
    def extract_pdf_path(path):
        reader = PdfReader(str(path))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    @staticmethod
    def split_text(text, chunk_size=900, overlap=150):
        text = " ".join(text.split())
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])

            if end == len(text):
                break

            start = end - overlap

        return chunks

    def add_pdf(self, path):
        text = self.extract_pdf_path(path)
        chunks = self.split_text(text)

        if not chunks:
            return 0

        embeddings = self.model.encode(
            chunks, normalize_embeddings=True
        ).tolist()

        ids = [f"{Path(path).stem}_{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": Path(path).name, "chunk": i}
            for i in range(len(chunks))
        ]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(chunks)

    def search(self, query, top_k=4):
        if self.collection.count() == 0:
            return ""

        embedding = self.model.encode(
            [query], normalize_embeddings=True
        )[0].tolist()

        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count())
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        return "\n\n".join(
            f'Source: {meta.get("source", "PDF")}\n{doc}'
            for doc, meta in zip(docs, metas)
        )
