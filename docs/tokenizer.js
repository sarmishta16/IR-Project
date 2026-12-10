// BERT uncased WordPiece tokenizer (same rules as the Hugging Face BertNormalizer + BertPreTokenizer + WordPiece used by all-MiniLM-L6-v2)

export class WordPiece {
  constructor(vocabText) {                                                 // vocab.txt content, one token per line
    this.vocab = new Map();                                                // token -> id
    vocabText.split("\n").forEach((tok, i) => { if (tok !== "") this.vocab.set(tok.replace(/\r$/, ""), i); }); // Line number is the id
    this.unk = this.vocab.get("[UNK]");                                    // Unknown token id
    this.cls = this.vocab.get("[CLS]");                                    // Start token id
    this.sep = this.vocab.get("[SEP]");                                    // End token id
  }

  static isControl(ch) {                                                   // Control characters are removed (tab, newline, CR count as whitespace)
    if (ch === "\t" || ch === "\n" || ch === "\r") return false;           // Treated as whitespace instead
    return /\p{Cc}|\p{Cf}/u.test(ch);                                      // Unicode control or format category
  }

  static isWhitespace(ch) {                                                // Whitespace in the BERT sense
    return ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || /\p{Zs}/u.test(ch); // Space separators
  }

  static isPunct(ch) {                                                     // Punctuation in the BERT sense
    const c = ch.codePointAt(0);                                           // Code point
    if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return true; // ASCII symbols
    return /\p{P}/u.test(ch);                                              // Unicode punctuation
  }

  static isCJK(c) {                                                        // CJK ideographs get spaces around them
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
      (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
      (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
  }

  normalize(text) {                                                        // clean_text, CJK spacing, lowercase, strip accents
    let out = "";                                                          // Output string
    for (const ch of text) {                                               // Each code point
      const c = ch.codePointAt(0);                                         // Its value
      if (c === 0 || c === 0xFFFD || WordPiece.isControl(ch)) continue;    // Drop nulls, replacement chars and controls
      if (WordPiece.isWhitespace(ch)) { out += " "; continue; }            // Any whitespace becomes a space
      if (WordPiece.isCJK(c)) { out += ` ${ch} `; continue; }              // Isolate CJK characters
      out += ch;                                                           // Keep everything else
    }
    return out.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");     // Lowercase, then remove combining accents
  }

  preTokenize(text) {                                                      // Split on whitespace and around punctuation
    const words = [];                                                      // Output pieces
    for (const chunk of text.split(" ")) {                                 // Whitespace split
      let cur = "";                                                        // Current run of non punctuation
      for (const ch of chunk) {                                            // Each character
        if (WordPiece.isPunct(ch)) { if (cur) words.push(cur); words.push(ch); cur = ""; } // Punctuation is its own piece
        else cur += ch;                                                    // Extend the run
      }
      if (cur) words.push(cur);                                            // Flush
    }
    return words;                                                          // Words
  }

  wordpiece(word) {                                                        // Greedy longest match first
    if ([...word].length > 100) return [this.unk];                         // Over long words are unknown
    const ids = [];                                                        // Output ids
    let start = 0;                                                         // Current position
    const chars = [...word];                                               // Code points
    while (start < chars.length) {                                         // Until the word is consumed
      let end = chars.length, found = null;                                // Try the longest piece first
      while (start < end) {                                                // Shrink until a vocab hit
        let piece = chars.slice(start, end).join("");                      // Candidate
        if (start > 0) piece = "##" + piece;                               // Continuation prefix
        if (this.vocab.has(piece)) { found = this.vocab.get(piece); break; } // Hit
        end--;                                                             // Shorter
      }
      if (found === null) return [this.unk];                               // Whole word becomes unknown
      ids.push(found);                                                     // Keep the piece
      start = end;                                                         // Move on
    }
    return ids;                                                            // Piece ids
  }

  encode(text, maxLen = 256) {                                             // [CLS] tokens [SEP], truncated to maxLen
    const ids = [];                                                        // Token ids
    for (const w of this.preTokenize(this.normalize(text))) {              // Each word
      for (const id of this.wordpiece(w)) { ids.push(id); if (ids.length >= maxLen - 2) break; } // Pieces
      if (ids.length >= maxLen - 2) break;                                 // Room for the special tokens
    }
    return [this.cls, ...ids.slice(0, maxLen - 2), this.sep];              // Final sequence
  }
}
