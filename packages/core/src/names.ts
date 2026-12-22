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

/** A best-effort plain-text reading of TeX (`\ph(\text{late})` becomes `p̂(late)`). Never leaves a backslash. */
export function texToPlain(tex: string, macros: Macros = {}): string {
  let s = tex;
  // Macros first, a bounded number of rounds, arguments as plain `{...}` groups.
  for (let round = 0; round < 8 && s.length < 2000; round++) {
    let changed = false;
    s = s.replace(/\\[A-Za-z]+/g, (cmd) => {
      if (!Object.hasOwn(macros, cmd)) return cmd;
      changed = true;
      return `{${macros[cmd] as string}}`;
    });
    if (!changed) break;
  }
  return s
    .slice(0, 2000)
    .replace(/\\(?:text)?color\s*\{[^{}]*\}/g, '')
    .replace(/##?[1-9]/g, '')
    .replace(
      /\\(hat|widehat|bar|overline|tilde|vec)(?![A-Za-z])\s*(?:\{\s*([^{}])([^{}]*)\}|([^\s\\{}]))/g,
      (_, a: string, first: string | undefined, rest: string | undefined, bare: string) =>
        `${first ?? bare}${ACCENTS[a] as string}${rest ?? ''}`,
    )
    .replace(/\\([A-Za-z]+)/g, (_, c: string) =>
      Object.hasOwn(GREEK, c)
        ? (GREEK[c] as string)
        : /^(text|mathrm|mathbf|mathit|mathsf|operatorname|boldsymbol|left|right|displaystyle)/.test(
              c,
            )
          ? ''
          : ` ${c} `,
    )
    .replace(/\\[,;:! ]/g, ' ')
    .replace(/[{}\\]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}
