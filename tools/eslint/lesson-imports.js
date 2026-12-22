/**
 * The lesson boundary (CONTRACTS.md section 12, "Lessons"): a file under
 * packages/web/src/lessons/<slug>/ imports only `react`, its own folder and the kit's index.
 * Paths are resolved, so `../<slug>/x` and `../kit/../../state` are judged by where they lead.
 * Covers import, `import type`, re-exports, `import()`, `import('x').T` types, `import.meta.glob`
 * and `new URL(x, import.meta.url)`.
 */
import { dirname, resolve, sep } from 'node:path';

const LESSON = /^(.*[\\/]packages[\\/]web[\\/]src[\\/]lessons)[\\/]([^\\/]+)[\\/]/;

export default {
  meta: {
    type: 'problem',
    schema: [],
    messages: {
      outside:
        "A lesson may import only react, its own folder and the kit ('../kit'), not '{{name}}'.",
      test: "A lesson may not import a test file ('{{name}}'): test files may import anything.",
      computed: 'A lesson may only name a module or file with a plain string.',
      glob: "A lesson may only call import.meta.glob on './' patterns inside its own folder.",
    },
  },
  create(context) {
    const m = LESSON.exec(context.filename);
    if (!m || m[2] === 'kit') return {};
    const [, lessons, slug] = m;
    const own = resolve(lessons, slug) + sep;
    const kit = resolve(lessons, 'kit');
    const kitEntries = [kit, ...['index', 'index.js', 'index.ts'].map((f) => resolve(kit, f))];

    function check(source) {
      if (!source) return;
      if (source.type !== 'Literal' || typeof source.value !== 'string') {
        context.report({ node: source, messageId: 'computed' });
        return;
      }
      const name = source.value;
      if (name === 'react') return;
      // Test files are exempt from this rule, so importing one would open the boundary.
      if (/\.test(\.[cm]?[jt]sx?)?$/.test(name.split('?')[0])) {
        context.report({ node: source, messageId: 'test', data: { name } });
        return;
      }
      if (name.startsWith('.')) {
        const to = resolve(dirname(context.filename), name.split('?')[0]);
        if (to.startsWith(own) || kitEntries.includes(to)) return;
      }
      context.report({ node: source, messageId: 'outside', data: { name } });
    }
    const isMeta = (node) => node?.type === 'MetaProperty' && node.meta.name === 'import';
    const key = (node) => (node.computed ? node.property.value : node.property.name);
    const inOwn = (path) => resolve(dirname(context.filename), path).startsWith(own);

    /** A glob pattern: './...' with no '..' once a wildcard has started; '!' ones only exclude. */
    function globOk(node) {
      if (node?.type !== 'Literal' || typeof node.value !== 'string') return false;
      const p = node.value;
      if (p.startsWith('!')) return true;
      const wild = p.search(/[*?{[(]/);
      if (!p.startsWith('./') || (wild >= 0 && p.slice(wild).includes('..'))) return false;
      return inOwn(wild < 0 ? p : `${p.slice(0, wild)}x`);
    }
    function glob(node) {
      if (!isMeta(node.object) || !String(key(node)).startsWith('glob')) return;
      const call = node.parent;
      const [patterns, options] =
        call.type === 'CallExpression' && call.callee === node ? call.arguments : [];
      const list = patterns?.type === 'ArrayExpression' ? patterns.elements : [patterns];
      // `base` moves where the patterns start; a spread or variable could hold it.
      const plain =
        !options ||
        (options.type === 'ObjectExpression' &&
          options.properties.every((o) => o.type === 'Property' && !o.computed) &&
          options.properties.every((o) => (o.key.name ?? o.key.value) !== 'base'));
      if (!list.every(globOk) || !plain) context.report({ node, messageId: 'glob' });
    }
    function assetUrl(node) {
      const [path, base] = node.arguments;
      if (node.callee.name !== 'URL' || base?.type !== 'MemberExpression') return;
      if (!isMeta(base.object) || key(base) !== 'url') return;
      if (path.type !== 'Literal' || typeof path.value !== 'string') {
        context.report({ node: path, messageId: 'computed' });
      } else if (/[:%\\]/.test(path.value) || !inOwn(path.value)) {
        context.report({ node: path, messageId: 'outside', data: { name: path.value } });
      }
    }
    const fromSource = (node) => check(node.source);
    return {
      ImportDeclaration: fromSource,
      ExportNamedDeclaration: fromSource,
      ExportAllDeclaration: fromSource,
      ImportExpression: fromSource,
      MemberExpression: glob,
      NewExpression: assetUrl,
      TSImportType: (node) => check(node.source ?? node.argument?.literal ?? node.argument),
    };
  },
};
