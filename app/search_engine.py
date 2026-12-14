"""LitSearch corpus loading and ranking shared by the demo and the notebook."""

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).with_name("litsearch.json.gz")
METHODS = ("BM25", "LSA", "Гибрид")
EXAMPLE_QUERY = "retrieval augmented generation for language models"
DEFAULT_ALPHA = 0.10  # Selected by the validation split in semantic_search.ipynb.
STOP = set("""a an the and or of at in on up from by with without for to is are was were
be been being as it its their they this that those these there which what when where how
who has have had can may could should would will do does did we under over into than
then such some any also both each all between during using used use results paper study
investigation investigated shown shows given made determine obtained presented""".split())

THEMES = {
    "Языковые модели": "language linguistic text token tokens prompting prompt prompts llm llms transformer transformers bert gpt translation summarization dialogue",
    "Компьютерное зрение": "image images visual vision detection segmentation pixel pixels video object classification augmentation recognition",
    "Поиск и рекомендации": "retrieval search ranking reranking query queries relevance indexing recommender recommendation documents",
    "Генеративные модели": "generative generation synthesis diffusion denoising latent gan gans variational decoder",
    "Обучение с подкреплением": "reinforcement reward rewards agent agents policy policies actor critic environment exploration control",
    "Оптимизация и эффективность": "optimization optimizer gradient gradients convergence pruning quantization distillation compression efficient acceleration",
    "Графы и представления": "graph graphs nodes edges relational gnn embedding embeddings contrastive representation representations",
    "Надёжность и интерпретация": "robust robustness adversarial privacy fairness bias safety alignment interpretability explainability calibration uncertainty",
}


def load_litsearch(archive=ARCHIVE):
    with gzip.open(archive, "rt", encoding="utf-8") as source:
        data = json.load(source)
    return data["docs"], data["queries"], data["positive_pairs"]


def tokens(text):
    return [word for word in re.findall(r"[a-z]{2,}", text.lower()) if word not in STOP]


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def combine(vector, thematic, covered, alpha):
    return np.where(covered, (1 - alpha) * vector + alpha * thematic, vector)


def order(scores):
    return np.argsort(-scores, axis=-1, kind="stable")


class SearchIndex:
    def __init__(self, docs, rank=96):
        self.docs = [doc.copy() for doc in docs]
        texts = [doc["title"] + " " + doc["abstract"] for doc in docs]
        df = Counter(word for text in texts for word in set(tokens(text)))
        words = sorted(word for word in df if df[word] >= 2)
        self.vocabulary = {word: j for j, word in enumerate(words)}
        docfreq = np.array([df[word] for word in words])
        freq = self._counts(texts)
        self.matrix_shape = freq.shape
        self.idf = (1 + np.log((len(docs) + 1) / (1 + docfreq))).astype("f")
        tfidf = self._tfidf(freq)
        for doc, row in zip(self.docs, tfidf):
            doc["keywords"] = [words[j] for j in np.argsort(-row, kind="stable")[:5] if row[j] > 0]

        # Randomized SVD with two power iterations and 16 oversampling vectors.
        rng = np.random.default_rng(42)
        basis = tfidf @ rng.standard_normal((tfidf.shape[1], rank + 16)).astype("f")
        for _ in range(2):
            q = np.linalg.qr(basis, mode="reduced")[0]
            basis = tfidf @ (tfidf.T @ q)
        q = np.linalg.qr(basis, mode="reduced")[0]
        _, _, vt = np.linalg.svd(q.T @ tfidf, full_matrices=False)
        self.projection = vt[:rank].T
        self.semantic = unit(tfidf @ self.projection)

        self.anchors = self._counts(list(THEMES.values())).T
        self.topic = self._profile(freq)
        categories = list(THEMES)
        for doc, row in zip(self.docs, self.topic):
            doc["category"] = categories[row.argmax()] if row.any() else "Без категории"

        lengths = freq.sum(axis=1, keepdims=True)
        bm_idf = np.log1p((len(docs) - docfreq + 0.5) / (docfreq + 0.5))
        normalizer = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        self.bm_index = (bm_idf * 2.2 * freq / (freq + normalizer)).astype("f")

    def _counts(self, texts):
        matrix = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float32)
        for i, text in enumerate(texts):
            for word, count in Counter(tokens(text)).items():
                if word in self.vocabulary:
                    matrix[i, self.vocabulary[word]] = count
        return matrix

    def _tfidf(self, freq):
        return unit(np.log1p(freq) * self.idf)

    def _profile(self, freq):
        return unit(np.log1p(freq) @ self.anchors)

    def channels(self, texts):
        freq = self._counts(texts)
        qtopic = self._profile(freq)
        return ((freq > 0).astype("f") @ self.bm_index.T,
                unit(self._tfidf(freq) @ self.projection) @ self.semantic.T,
                qtopic @ self.topic.T, qtopic.any(axis=1, keepdims=True))

    def search(self, query, k=5, method="Гибрид", *, alpha=DEFAULT_ALPHA):
        if type(k) is not int or k < 1:
            raise ValueError("k должно быть положительным целым")
        if method not in METHODS:
            raise ValueError("Допустимы BM25, LSA и Гибрид")
        if not 0 <= alpha <= 1:
            raise ValueError("Вес тематики должен быть от 0 до 1")
        if not any(word in self.vocabulary for word in tokens(query)):
            return []
        bm, vector, thematic, covered = self.channels([query])
        scores = {"BM25": bm, "LSA": vector,
                  "Гибрид": combine(vector, thematic, covered, alpha)}[method][0]
        return [dict(**self.docs[i], score=float(scores[i]),
                     semantic=float(vector[0, i]), topic=float(thematic[0, i]))
                for i in order(scores)[:k] if method != "BM25" or scores[i] > 0]
