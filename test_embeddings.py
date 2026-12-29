
from src.embeddings import EmbeddingGenerator

generator = EmbeddingGenerator()

texts = [
    "What is the company leave policy?",
    "How many holidays are employees allowed?"
]

vectors = generator.generate_embeddings(texts)

print("Number of vectors:", len(vectors))
print("Vector dimensions:", vectors.shape)
print("First vector:", vectors[0][:5])

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)

print("Similarity Matrix:")
print(similarity)
