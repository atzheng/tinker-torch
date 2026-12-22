/**
 * The lesson boundary (CONTRACTS.md section 12, "Lessons"): a file under
 * packages/web/src/lessons/<slug>/ imports only `react`, its own folder and the kit's index.
 * Paths are resolved, so `../<slug>/x` and `../kit/../../state` are judged by where they lead.
 * Covers import, `import type`, re-exports, `import()` and `import('x').T` types.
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
      computed: 'A lesson may only import() a plain string.',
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
      if (name.startsWith('.')) {
        const to = resolve(dirname(context.filename), name.split('?')[0]);
        if (to.startsWith(own) || kitEntries.includes(to)) return;
      }
      context.report({ node: source, messageId: 'outside', data: { name } });
    }
    const fromSource = (node) => check(node.source);
    return {
      ImportDeclaration: fromSource,
      ExportNamedDeclaration: fromSource,
      ExportAllDeclaration: fromSource,
      ImportExpression: fromSource,
      TSImportType: (node) => check(node.source ?? node.argument?.literal ?? node.argument),
    };
  },
};
