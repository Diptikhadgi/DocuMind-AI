
import re
from rank_bm25 import BM25Okapi


class Retriever:

    def __init__(self, embedding_generator, vector_store):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store

    def tokenize(self, text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def expand_query(self, question):

        q = question.lower()
        extra_terms = []

        expansion_rules = {
            "internship": [
                "intern", "experience", "company",
                "employer", "organization", "location",
                "worked"
            ],
            "intern": [
                "internship", "experience", "company",
                "employer", "organization"
            ],
            "work experience": [
                "internship", "intern", "company",
                "role", "responsibilities", "employment"
            ],
            "certification": [
                "certifications", "certificate",
                "course", "AWS", "Cisco", "IBM"
            ],
            "educational": [
                "education", "degree", "B.Tech",
                "CGPA", "Bajaj Institute", "Wardha",
                "qualification", "college", "university"
            ],
            "education": [
                "degree", "B.Tech", "CGPA",
                "Bajaj Institute", "Wardha",
                "qualification", "college", "university"
            ],
            "project": [
                "projects", "developed", "built",
                "application", "dashboard"
            ],
            "programming languages": [
                "Python", "Java", "JavaScript",
                "Kotlin", "SQL"
            ]
        }

        for keyword, terms in expansion_rules.items():
            if keyword in q:
                extra_terms.extend(terms)

        return question + " " + " ".join(extra_terms)

    def get_section_boost(self, question, section):

        q = question.lower()
        section = section.upper()

        section_rules = {
            "EXPERIENCE": [
                "internship", "intern", "employer",
                "work experience", "worked",
                "company", "organization"
            ],
            "TECHNICAL SKILLS": [
                "programming languages", "technical skills",
                "technologies", "frameworks"
            ],
            "CERTIFICATIONS": [
                "certification", "certificate", "certifications"
            ],
            "EDUCATION": [
                "educational", "education",
                "qualification", "degree"
            ],
            "PROJECTS": [
                "project", "dashboard", "application"
            ]
        }

        for target_section, keywords in section_rules.items():
            if section == target_section:
                if any(keyword in q for keyword in keywords):
                    return 1.20

        return 1.0

    def retrieve(
        self,
        question,
        top_k=3,
        document_id=None
    ):

        if not question or not question.strip():
            return []

        if top_k <= 0:
            return []

        # Step 1: Generate query embedding
        query_embedding = (
            self.embedding_generator.generate_embeddings(
                [question]
            )[0]
        )

        question_lower = question.lower()

        contact_query = any(
            word in question_lower
            for word in [
                "email", "phone", "mobile",
                "contact", "linkedin", "github",
                "portfolio"
            ]
        )

        # Step 2: Load existing documents
        stored = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )

        ids = stored["ids"]
        documents = stored["documents"] or []
        metadatas = stored["metadatas"] or []

        if not ids:
            return []

        records = {}

        for doc_id, document, metadata in zip(
            ids, documents, metadatas
        ):

            if not document:
                continue

            metadata = metadata or {}

            # Optional document filtering
            if (
                document_id is not None
                and metadata.get("document_id") != document_id
            ):
                continue

            # Exclude test-only documents
            if metadata.get("document_id") == "metadata_test":
                continue

            # Exclude contact-only GENERAL chunks
            if (
                metadata.get("section") == "GENERAL"
                and not contact_query
                and (
                    "@" in document
                    or "+91" in document
                    or "linkedin" in document.lower()
                )
            ):
                continue

            records[doc_id] = {
                "text": document,
                "metadata": metadata
            }

        if not records:
            return []

        # Step 3: Semantic search
        semantic_results = self.vector_store.search(
            query_embedding,
            top_k=len(ids)
        )

        semantic_ids = (
            semantic_results.get("ids", [[]])[0] or []
        )

        distances = (
            semantic_results.get("distances", [[]])[0] or []
        )

        semantic_distance = dict(zip(
            semantic_ids,
            map(float, distances)
        ))

        # Preserve original semantic ranks
        semantic_ranks = {}

        for rank, doc_id in enumerate(
            semantic_ids, start=1
        ):

            if doc_id in records:
                semantic_ranks[doc_id] = rank

        # Step 4: BM25 keyword search
        expanded_query = self.expand_query(question)

        query_tokens = list(dict.fromkeys(
            self.tokenize(expanded_query)
        ))

        corpus_ids = list(records.keys())

        tokenized_corpus = [
            self.tokenize(records[doc_id]["text"])
            for doc_id in corpus_ids
        ]

        bm25_ranks = {}

        if query_tokens and any(tokenized_corpus):

            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(query_tokens)

            matched = []

            for doc_id, tokens, score in zip(
                corpus_ids,
                tokenized_corpus,
                scores
            ):

                if set(query_tokens).intersection(tokens):
                    matched.append((doc_id, score))

            matched.sort(
                key=lambda item: item[1],
                reverse=True
            )

            for rank, (doc_id, score) in enumerate(
                matched, start=1
            ):
                bm25_ranks[doc_id] = rank

        # Step 5: Reciprocal Rank Fusion
        rrf_scores = {}
        rrf_constant = 60

        for doc_id, rank in semantic_ranks.items():

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (rrf_constant + rank)
            )

        for doc_id, rank in bm25_ranks.items():

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (rrf_constant + rank)
            )

        # Step 6: Section-aware ranking
        final_scores = {}

        for doc_id, score in rrf_scores.items():

            section = records[doc_id][
                "metadata"
            ].get("section", "GENERAL")

            boost = self.get_section_boost(
                question,
                section
            )

            final_scores[doc_id] = score * boost

        # Step 7: Sort results
        ranked_ids = sorted(
            final_scores,
            key=lambda doc_id: final_scores[doc_id],
            reverse=True
        )

        retrieved_documents = []

        for doc_id in ranked_ids[:top_k]:

            record = records[doc_id]
            metadata = record["metadata"]

            retrieved_documents.append({
                "id": doc_id,
                "text": record["text"],
                "page": metadata.get("page", "Unknown"),
                "chunk": metadata.get("chunk", "Unknown"),
                "section": metadata.get("section", "GENERAL"),
                "filename": metadata.get("filename", "Unknown"),
                "distance": semantic_distance.get(
                    doc_id, float("inf")
                ),
                "rrf_score": rrf_scores[doc_id],
                "final_score": final_scores[doc_id]
            })

        return retrieved_documents
