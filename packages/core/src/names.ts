/**
 * Lesson names (CONTRACTS.md section 12, "Node names"): a preset gives nodes a TeX symbol and a
 * plain title, and KaTeX macros. Pure: the parsing, the display choice and the plain-text reduction.
 * Every view that names a node asks these helpers.
 */
import type { NodeId } from './graph.js';

export type NodeName = { symbol?: string; title?: string };
export type Names = Record<NodeId, NodeName>;
/** KaTeX macros: `{ "\\ph": "{\\color{#699C52}\\hat p}" }`. */
export type Macros = Record<string, string>;

export const SYMBOL_MAX_LENGTH = 80;
export const TITLE_MAX_LENGTH = 40;
export const MACRO_MAX_LENGTH = 200;
export const MACROS_MAX = 32;

const RESERVED = new Set(['__proto__', 'constructor', 'prototype']);
/** TeX commands that define macros: they would get round the no-recursion rule. */
const DEFINES =
  /\\(def|gdef|edef|xdef|let|futurelet|newcommand|renewcommand|providecommand|global|long)(?![A-Za-z])/;
const MACRO_NAME = /^\\[A-Za-z]+$/;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

/** One sentence about a TeX or title string, or null when it is fine. */
function textError(what: string, v: unknown, max: number, tex: boolean): string | null {
  if (typeof v !== 'string') return `${what} must be text.`;
  if (v.trim() === '') return `${what} is empty.`;
  if (v.length > max) return `${what} is longer than ${max} characters.`;
  if (!tex && /[$\\]/.test(v)) return `${what} is plain text, so it cannot contain "$" or "\\".`;
  if (tex && v.includes('$')) return `${what} is TeX without dollar signs.`;
  if (tex && DEFINES.test(v)) return `${what} cannot define macros.`;
  return null;
}

/** The preset's `names` field, or one plain sentence when it is malformed. */
export function parseNames(v: unknown, ids: ReadonlySet<NodeId>): Names | string | undefined {
  if (v === undefined) return undefined;
  if (!isRecord(v)) return 'The preset "names" must be an object from piece ids to names.';
  const out: Names = {};
  for (const [id, entry] of Object.entries(v)) {
    if (RESERVED.has(id)) return `The preset "names" cannot use "${id}".`;
    if (!ids.has(id))
      return `The preset "names" names "${id}", which is not a piece in this graph.`;
    const keys = isRecord(entry) ? Object.keys(entry) : [];
    if (
      !isRecord(entry) ||
      keys.length === 0 ||
      keys.some((k) => k !== 'symbol' && k !== 'title')
    ) {
      return `The name of "${id}" must be an object with a "symbol", a "title" or both.`;
    }
    const name: NodeName = {};
    for (const [key, max] of [
      ['symbol', SYMBOL_MAX_LENGTH],
      ['title', TITLE_MAX_LENGTH],
    ] as const) {
      if (!Object.hasOwn(entry, key)) continue;
      const err = textError(`The ${key} of "${id}"`, entry[key], max, key === 'symbol');
      if (err) return err;
      name[key] = entry[key] as string;
    }
    out[id] = name;
  }
  return out;
}

/** The preset's `macros` field, or one plain sentence when it is malformed. */
export function parseMacros(v: unknown): Macros | string | undefined {
  if (v === undefined) return undefined;
  if (!isRecord(v)) return 'The preset "macros" must be an object from TeX commands to TeX.';
  const entries = Object.entries(v);
  if (entries.length > MACROS_MAX) return `The preset has more than ${MACROS_MAX} macros.`;
  const out: Macros = {};
  for (const [name, body] of entries) {
    if (!MACRO_NAME.test(name)) {
      return `The macro name "${name}" must be a backslash followed by letters.`;
    }
    const err = textError(`The macro "${name}"`, body, MACRO_MAX_LENGTH, true);
    if (err) return err;
    out[name] = body as string;
  }
  // A macro that reaches itself can grow without end, whatever KaTeX's expansion limit says.
  const done = new Set<string>();
  const open = new Set<string>();
  const loops = (name: string): boolean => {
    if (done.has(name)) return false;
    if (open.has(name)) return true;
    open.add(name);
    for (const used of (out[name] as string).match(/\\[A-Za-z]+/g) ?? []) {
      if (Object.hasOwn(out, used) && loops(used)) return true;
    }
    open.delete(name);
    done.add(name);
    return false;
  };
  const bad = Object.keys(out).find(loops);
  if (bad !== undefined) return `The macro "${bad}" refers back to itself.`;
  return out;
}

/** The names of node `id`, or undefined. Safe for ids such as `toString`. */
export function nameOfNode(names: Names | undefined, id: NodeId): NodeName | undefined {
  return names && Object.hasOwn(names, id) ? names[id] : undefined;
}

/** For places that name the piece (block, heading): the title, else the symbol as `$...$`. */
export function titleLabel(n: NodeName | undefined): string | undefined {
  return n?.title ?? (n?.symbol === undefined ? undefined : `$${n.symbol}$`);
}

/** For places that name a quantity (axis, column header): the symbol as `$...$`, else the title. */
export function symbolLabel(n: NodeName | undefined): string | undefined {
  return n?.symbol === undefined ? n?.title : `$${n.symbol}$`;
}

/** For places that cannot draw TeX (SVG and canvas text, `aria-label`): the title, else the reduced symbol. */
export function plainLabel(n: NodeName | undefined, macros?: Macros): string | undefined {
  return n?.title ?? (n?.symbol === undefined ? undefined : texToPlain(n.symbol, macros));
}

const GREEK: Record<string, string> = {
  alpha: 'α',
  beta: 'β',
  gamma: 'γ',
  delta: 'δ',
  epsilon: 'ε',
  eta: 'η',
  theta: 'θ',
  lambda: 'λ',
  mu: 'μ',
  pi: 'π',
  rho: 'ρ',
  sigma: 'σ',
  tau: 'τ',
  phi: 'φ',
  omega: 'ω',
  Delta: 'Δ',
  Sigma: 'Σ',
  cdot: '·',
  times: '×',
  sum: 'Σ',
};
const ACCENTS: Record<string, string> = {
  hat: '\u0302',
  widehat: '\u0302',
  bar: '\u0304',
  overline: '\u0304',
  tilde: '\u0303',
  vec: '\u20D7',
};

/** The `{...}` group or single token at `at` (after spaces): its contents and where it ends. */
function argumentAt(s: string, at: number): [string, number] {
  let i = at;
  while (s[i] === ' ') i++;
  if (s[i] !== '{') {
    const token = /^(\\[A-Za-z]+|\\.|.)?/s.exec(s.slice(i))?.[0] ?? '';
    return [token, i + token.length];
  }
  let depth = 0;
  for (let j = i; j < s.length; j++) {
    if (s[j] === '\\') j++;
    else if (s[j] === '{') depth++;
    else if (s[j] === '}' && --depth === 0) return [s.slice(i + 1, j), j + 1];
  }
  return [s.slice(i + 1), s.length];
}

/** Replaces the lesson's macros by their bodies, arguments in place; depth and length are bounded. */
function expandMacros(s: string, macros: Macros, depth = 0): string {
  const command = /\\[A-Za-z]+/g;
  let out = '';
  let from = 0;
  for (let m = command.exec(s); m && out.length < 2000; m = command.exec(s)) {
    if (depth > 8 || !Object.hasOwn(macros, m[0])) continue;
    const body = macros[m[0]] as string;
    // As KaTeX counts them: `#1`, `#2`, ... in turn, so a colour such as `#699C52` is not one.
    const plain = body.replace(/##/g, '');
    let count = 0;
    while (count < 9 && plain.includes(`#${count + 1}`)) count++;
    let end = command.lastIndex;
    const args: string[] = [];
    for (let k = 0; k < count; k++) {
      const [arg, next] = argumentAt(s, end);
      args.push(arg);
      end = next;
    }
    const filled = body
      .replace(/##|#([1-9])/g, (hole, k: string | undefined) =>
        k === undefined ? '#' : +k > count ? hole : (args[+k - 1] ?? ''),
      )
      .slice(0, 2000);
    out += `${s.slice(from, m.index)}{${expandMacros(filled, macros, depth + 1)}}`;
    from = command.lastIndex = end;
  }
  return (out + s.slice(from)).slice(0, 2000);
}

/** Commands that only style their argument. */
const STYLES =
  /\\(?:text[a-z]*|math(?:rm|bf|it|sf|tt|cal|bb|frak|scr)|boldsymbol|bm|operatorname)\s*\{([^{}]*)\}/g;
const FRACTION = /\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g;

/** Applies `replace` until nothing changes (nested braces are reduced from the inside), at most 8 times. */
function repeatedly(s: string, pattern: RegExp, to: string): string {
  for (let i = 0; i < 8; i++) {
    const next = s.replace(pattern, to);
    if (next === s) break;
    s = next;
  }
  return s;
}

/** A best-effort plain-text reading of TeX (`\ph(\text{late})` becomes `p̂(late)`). Never leaves a backslash. */
export function texToPlain(tex: string, macros: Macros = {}): string {
  let s = expandMacros(tex.slice(0, 2000), macros).replace(/\\(?:text)?color\s*\{[^{}]*\}/g, '');
  s = repeatedly(s, STYLES, '$1');
  s = repeatedly(s, FRACTION, '$1/$2');
  return s
    .replace(
      /\\(hat|widehat|bar|overline|tilde|vec)(?![A-Za-z])\s*(?:\{\s*([^{}])([^{}]*)\}|([^\s\\{}]))/g,
      (_, a: string, first: string | undefined, rest: string | undefined, bare: string) =>
        `${first ?? bare}${ACCENTS[a] as string}${rest ?? ''}`,
    )
    .replace(/\\([A-Za-z]+)/g, (_, c: string) =>
      Object.hasOwn(GREEK, c)
        ? (GREEK[c] as string)
        : /^(left|right|displaystyle)$/.test(c)
          ? ''
          : ` ${c} `,
    )
    .replace(/\\[,;:! ]/g, ' ')
    .replace(/[{}\\]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}
