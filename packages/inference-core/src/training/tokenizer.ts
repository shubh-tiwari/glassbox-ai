/** Byte-pair encoding: start from bytes, and keep joining the pair that appears most often. */
export type TextId = "english" | "german" | "hindi" | "code";
/** How text is cut up before any pair is counted. Pairs never reach across a cut. */
export type SplitRule = "none" | "letters" | "scripts";

/** Small training texts, written for this page. The first three say the same things. */
export const TOKENIZER_TEXTS: Readonly<Record<TextId, string>> = {
  english: `The water is cold in the morning. The children go to school at eight. My mother reads the newspaper every day. We drink tea in the evening. The train to the city leaves at nine. He works in a small shop near the station. She writes a letter to her brother. The new house is near the river. Today the weather is very good. In the summer the days are long. The teacher asks a question and the children answer. My friend lives in a big city. We buy bread and milk in the shop. The old man sits under the tree. The book is on the table. The train is late today. My sister works in a hospital. The children play in the garden. The water in the river is very cold. He reads a book every evening. We go to the market in the morning. The road to the village is long. The teacher writes the answer on the board. She drinks a glass of water. In 2024 the city had 125000 people. In 2025 the city had 128000 people. The ticket costs 25 today and 20 in the evening. The shop was built in 2024.`,
  german: `Das Wasser ist am Morgen kalt. Die Kinder gehen um acht zur Schule. Meine Mutter liest jeden Tag die Zeitung. Wir trinken am Abend Tee. Der Zug in die Stadt fährt um neun ab. Er arbeitet in einem kleinen Laden am Bahnhof. Sie schreibt ihrem Bruder einen Brief. Das neue Haus ist am Fluss. Heute ist das Wetter sehr gut. Im Sommer sind die Tage lang. Der Lehrer stellt eine Frage und die Kinder antworten. Mein Freund wohnt in einer großen Stadt. Wir kaufen Brot und Milch im Laden. Der alte Mann sitzt unter dem Baum. Das Buch liegt auf dem Tisch. Der Zug ist heute spät. Meine Schwester arbeitet in einem Krankenhaus. Die Kinder spielen im Garten. Das Wasser im Fluss ist sehr kalt. Er liest jeden Abend ein Buch. Wir gehen am Morgen auf den Markt. Der Weg ins Dorf ist lang. Der Lehrer schreibt die Antwort an die Tafel. Sie trinkt ein Glas Wasser. Im Jahr 2024 hatte die Stadt 125000 Einwohner. Im Jahr 2025 hatte die Stadt 128000 Einwohner. Die Karte kostet heute 25 und am Abend 20. Der Laden wurde 2024 gebaut.`,
  hindi: `सुबह पानी ठंडा है। बच्चे आठ बजे स्कूल जाते हैं। मेरी माँ हर दिन अख़बार पढ़ती है। हम शाम को चाय पीते हैं। शहर की ट्रेन नौ बजे जाती है। वह स्टेशन के पास एक छोटी दुकान में काम करता है। वह अपने भाई को पत्र लिखती है। नया घर नदी के पास है। आज मौसम बहुत अच्छा है। गर्मी में दिन लंबे होते हैं। शिक्षक सवाल पूछता है और बच्चे जवाब देते हैं। मेरा दोस्त एक बड़े शहर में रहता है। हम दुकान से रोटी और दूध लेते हैं। बूढ़ा आदमी पेड़ के नीचे बैठता है। किताब मेज़ पर है। ट्रेन आज देर से है। मेरी बहन एक अस्पताल में काम करती है। बच्चे बगीचे में खेलते हैं। नदी का पानी बहुत ठंडा है। वह हर शाम एक किताब पढ़ता है। हम सुबह बाज़ार जाते हैं। गाँव की सड़क लंबी है। शिक्षक जवाब लिखता है। वह एक गिलास पानी पीती है। 2024 में शहर में 125000 लोग थे। 2025 में शहर में 128000 लोग थे। टिकट आज 25 का है और शाम को 20 का। दुकान 2024 में बनी थी।`,
  code: `def add(a, b):
    return a + b

def read(path):
    with open(path) as file:
        return file.read()

def count(words):
    result = {}
    for word in words:
        if word not in result:
            result[word] = 0
        result[word] += 1
    return result

def largest(values):
    best = values[0]
    for value in values:
        if value > best:
            best = value
    return best

def mean(values):
    total = 0
    for value in values:
        total += value
    return total / len(values)

class Shop:
    def __init__(self, name):
        self.name = name
        self.items = []

    def add(self, item):
        self.items.append(item)

    def total(self):
        result = 0
        for item in self.items:
            result += item.price
        return result
`,
};

/** Text the tokenizer never saw. The first three again say the same things. */
export const TOKENIZER_TESTS: Readonly<Record<TextId, string>> = {
  english: "The old teacher drinks tea in the garden. My brother goes to the city every morning. The house near the station is very small. The children read a new book.",
  german: "Der alte Lehrer trinkt im Garten Tee. Mein Bruder geht jeden Morgen in die Stadt. Das Haus am Bahnhof ist sehr klein. Die Kinder lesen ein neues Buch.",
  hindi: "बूढ़ा शिक्षक बगीचे में चाय पीता है। मेरा भाई हर सुबह शहर जाता है। स्टेशन के पास का घर बहुत छोटा है। बच्चे एक नई किताब पढ़ते हैं।",
  code: `def smallest(items):
    best = items[0]
    for item in items:
        if item < best:
            best = item
    return best
`,
};

/**
 * "letters": a word is a run of letters, as in GPT-2. Vowel signs of Hindi are marks, not letters, so they cut words apart.
 * "scripts": marks belong to the word. A space goes with the word after it.
 */
const RULES: Readonly<Record<Exclude<SplitRule, "none">, readonly [RegExp, RegExp]>> = {
  letters: [/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu, / ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu],
  scripts: [/ ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+/gu, / ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+/gu],
};

/** Cut text into pieces that add up to the text again. With `digits`, every digit stands alone. */
export function splitText(text: string, rule: SplitRule, digits: boolean): string[] {
  if (rule !== "none") return text.match(RULES[rule][digits ? 1 : 0]) ?? [];
  return (digits ? text.match(/\p{N}|\P{N}+/gu) : text ? [text] : null) ?? [];
}

/** UTF-8: one byte for English letters, two for ä, three for Hindi, four for emoji. */
export const textBytes = (text: string): number[] =>
  [...text].flatMap((letter) => {
    const raw = letter.codePointAt(0)!;
    const c = raw >= 0xd800 && raw < 0xe000 ? 0xfffd : raw; // half of a pair is not a letter
    const rest = (shift: number) => 0x80 | ((c >> shift) & 0x3f);
    if (c < 0x80) return [c];
    if (c < 0x800) return [0xc0 | (c >> 6), rest(0)];
    if (c < 0x10000) return [0xe0 | (c >> 12), rest(6), rest(0)];
    return [0xf0 | (c >> 18), rest(12), rest(6), rest(0)];
  });

/** The text of these bytes, or null if a letter is cut in half. */
export function bytesText(bytes: readonly number[]): string | null {
  try {
    return decodeURIComponent(bytes.map((b) => `%${b.toString(16).padStart(2, "0")}`).join(""));
  } catch {
    return null;
  }
}

export interface PairCount {
  readonly left: number;
  readonly right: number;
  readonly count: number;
}

export interface TokenMerge extends PairCount {
  /** The new token. Bytes are 0 to 255, so the first is 256. */
  readonly id: number;
  /** The pairs that were most frequent at this moment, the winner first. */
  readonly top: readonly PairCount[];
}

const join = (ids: readonly number[], left: number, right: number, id: number): number[] => {
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === left && ids[i + 1] === right) {
      out.push(id);
      i++;
    } else out.push(ids[i]!);
  }
  return out;
};

/** Learn up to `merges` merges. Ties go to the pair with the smaller numbers. It stops when no pair appears twice. */
export function trainTokenizer(pieces: readonly string[], merges: number, keep = 6): TokenMerge[] {
  const seen = new Map<string, number>();
  for (const piece of pieces) seen.set(piece, (seen.get(piece) ?? 0) + 1);
  const words = [...seen].map(([piece, times]) => ({ ids: textBytes(piece), times }));
  // Pair counts are kept up to date: a merge only touches the words that contain the pair.
  const SHIFT = 65536;
  const counts = new Map<number, number>();
  const count = ({ ids, times }: { ids: readonly number[]; times: number }, sign: number) => {
    for (let i = 0; i + 1 < ids.length; i++) {
      const key = ids[i]! * SHIFT + ids[i + 1]!;
      const next = (counts.get(key) ?? 0) + sign * times;
      if (next) counts.set(key, next);
      else counts.delete(key);
    }
  };
  words.forEach((w) => count(w, 1));
  const learned: TokenMerge[] = [];
  while (learned.length < merges) {
    const top: (readonly [number, number])[] = [];
    for (const pair of counts) {
      const place = top.findIndex(([key, n]) => pair[1] > n || (pair[1] === n && pair[0] < key));
      if (place >= 0) top.splice(place, 0, pair);
      else if (top.length < keep) top.push(pair);
      if (top.length > keep) top.pop();
    }
    if (!top.length || top[0]![1] < 2) break;
    const list = top.map(([key, n]) => ({ left: Math.floor(key / SHIFT), right: key % SHIFT, count: n }));
    const { left, right } = list[0]!;
    const id = 256 + learned.length;
    learned.push({ ...list[0]!, id, top: list });
    for (const word of words) {
      if (!word.ids.some((v, i) => v === left && word.ids[i + 1] === right)) continue;
      count(word, -1);
      word.ids = join(word.ids, left, right, id);
      count(word, 1);
    }
  }
  return learned;
}

/** Tokens of one piece: replay the first `size` merges, in the order they were learned. */
export function encodePiece(piece: string, merges: readonly TokenMerge[], size = merges.length): number[] {
  let ids = textBytes(piece);
  const present = new Set(ids);
  for (let i = 0; i < size && ids.length > 1; i++) {
    const { left, right, id } = merges[i]!;
    if (!present.has(left) || !present.has(right)) continue;
    const next = join(ids, left, right, id);
    if (next.length !== ids.length) present.add(id);
    ids = next;
  }
  return ids;
}

export interface TokenizerDesign {
  readonly texts: readonly TextId[];
  readonly rule: SplitRule;
  readonly digits: boolean;
  readonly merges: number;
}

export const learnTokenizer = ({ texts, rule, digits, merges }: TokenizerDesign): TokenMerge[] => trainTokenizer(texts.flatMap((id) => splitText(TOKENIZER_TEXTS[id], rule, digits)), merges);
export const encodeText = (text: string, merges: readonly TokenMerge[], { rule, digits }: Pick<TokenizerDesign, "rule" | "digits">, size = merges.length): number[] => splitText(text, rule, digits).flatMap((piece) => encodePiece(piece, merges, size));

/** The bytes a token stands for. */
export function tokenBytes(id: number, merges: readonly TokenMerge[]): number[] {
  if (id < 256) return [id];
  const { left, right } = merges[id - 256]!;
  return [...tokenBytes(left, merges), ...tokenBytes(right, merges)];
}
