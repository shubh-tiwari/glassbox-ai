const STOPWORDS = new Set("a an and are as at be by for from has have i in is it its of on or that the this to was were what when where which who will with you your my me we do does did how".split(" "));

/** Lower-cased words, without stopwords. No stemming: "tests" and "test" are different terms. */
export const terms = (text: string): string[] => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((word) => !STOPWORDS.has(word));

export interface RetrievalIndex {
  readonly idf: ReadonlyMap<string, number>;
  /** One unit-length TF-IDF vector per document. */
  readonly vectors: readonly ReadonlyMap<string, number>[];
}

function unit(counts: Map<string, number>, idf: ReadonlyMap<string, number>): Map<string, number> {
  const weighted = new Map<string, number>();
  let norm = 0;
  for (const [term, count] of counts) {
    const weight = count * (idf.get(term) ?? 0);
    if (weight === 0) continue;
    weighted.set(term, weight);
    norm += weight * weight;
  }
  norm = Math.sqrt(norm);
  for (const [term, weight] of weighted) weighted.set(term, weight / norm);
  return weighted;
}

const countTerms = (text: string) => {
  const counts = new Map<string, number>();
  for (const term of terms(text)) counts.set(term, (counts.get(term) ?? 0) + 1);
  return counts;
};

/** TF-IDF index with smoothed idf = ln((N + 1) ÷ (df + 1)) + 1. */
export function buildIndex(documents: readonly string[]): RetrievalIndex {
  const counts = documents.map(countTerms);
  const df = new Map<string, number>();
  for (const doc of counts) for (const term of doc.keys()) df.set(term, (df.get(term) ?? 0) + 1);
  const idf = new Map([...df].map(([term, n]) => [term, Math.log((documents.length + 1) / (n + 1)) + 1]));
  return { idf, vectors: counts.map((doc) => unit(doc, idf)) };
}

export interface Hit {
  readonly doc: number;
  /** Cosine similarity between the query and the document, 0 to 1. */
  readonly score: number;
  readonly matched: readonly string[];
}

/** Every document scored against the query, best first. Ties keep document order. */
export function rank(index: RetrievalIndex, query: string): Hit[] {
  const q = unit(countTerms(query), index.idf);
  return index.vectors
    .map((vector, doc) => {
      let score = 0;
      const matched: string[] = [];
      for (const [term, weight] of q) {
        const other = vector.get(term);
        if (other) {
          score += weight * other;
          matched.push(term);
        }
      }
      return { doc, score, matched };
    })
    .sort((a, b) => b.score - a.score || a.doc - b.doc);
}

/** The documents to put in the prompt: at most k, each scoring above 0 and at least minScore. */
export function retrieve(index: RetrievalIndex, query: string, k = 3, minScore = 0): Hit[] {
  return rank(index, query)
    .filter((hit) => hit.score > 0 && hit.score >= minScore)
    .slice(0, k);
}
