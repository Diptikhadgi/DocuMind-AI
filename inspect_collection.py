from src.vector_store import VectorStore

store = VectorStore()

data = store.collection.get(
    include=["metadatas"]
)

metadatas = data.get("metadatas") or []

print("\nTOTAL STORED CHUNKS:", len(metadatas))

print("\nMETADATA KEYS:")

keys = set()

for metadata in metadatas:
    if metadata:
        keys.update(metadata.keys())

print(sorted(keys))

print("\nUNIQUE METADATA VALUES:")

for key in sorted(keys):

    values = {
        str(metadata.get(key))
        for metadata in metadatas
        if metadata and metadata.get(key) is not None
    }

    print(f"\n{key}:")

    for value in sorted(values):
        print(" -", value)