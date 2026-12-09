
import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


class RelevanceChecker:
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        threshold=0.30
    ):
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    def check(self, claim, evidence):
        embeddings = self.model.encode(
            [claim, evidence],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        similarity = float(np.dot(embeddings[0], embeddings[1]))

        return {
            "similarity": similarity,
            "is_relevant": similarity >= self.threshold
        }

    def check_batch(self, pairs):
        """Score a list of (claim, evidence) pairs in a single batched encode call."""
        pair_list = [(str(c), str(e)) for c, e in (pairs or [])]
        if not pair_list:
            return []
        unique_texts = list(dict.fromkeys(t for pair in pair_list for t in pair))
        vectors = self.model.encode(
            unique_texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vec_map = {text: vectors[idx] for idx, text in enumerate(unique_texts)}
        results = []
        for claim_text, ev_text in pair_list:
            similarity = float(np.dot(vec_map[claim_text], vec_map[ev_text]))
            results.append({
                "similarity": similarity,
                "is_relevant": similarity >= self.threshold,
            })
        return results

    def check_multiple(self, claim, evidence_passages):
        passages = list(evidence_passages or [])
        results = self.check_batch([(claim, p) for p in passages])

        max_similarity = max(
            (r["similarity"] for r in results),
            default=0.0
        )

        return {
            "similarity": max_similarity,
            "is_relevant": max_similarity >= self.threshold,
            "passage_results": results
        }
