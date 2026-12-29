
import chromadb


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path="./data/chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name="documind_documents"
        )

    def delete_document(self, document_id):

        existing = self.collection.get(
            where={"document_id": document_id}
        )

        if existing["ids"]:
            self.collection.delete(
                ids=existing["ids"]
            )

    def add_documents(
        self,
        chunks,
        embeddings,
        document_id="test_document",
        filename="unknown"
    ):

        ids = []
        documents = []
        metadatas = []
        embedding_list = []

        for index, chunk in enumerate(chunks):

            ids.append(f"{document_id}_chunk_{index}")

            documents.append(chunk["text"])

            metadatas.append({
    "page": chunk["page"],
    "chunk": chunk["chunk"],
    "section": chunk.get("section", "GENERAL"),
    "document_id": document_id,
    "filename": filename
})

            embedding_list.append(
                embeddings[index].tolist()
            )

        if ids:
            self.collection.upsert(
                ids=ids,
                embeddings=embedding_list,
                documents=documents,
                metadatas=metadatas
            )

    def search(self, query_embedding, top_k=3):

        results = self.collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=top_k
        )

        return results
